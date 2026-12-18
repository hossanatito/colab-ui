"""The real backend: a GPU runtime on Google Colab, driven through the Colab API.

How it works is settled by the Phase 0 spike (docs/SPIKE_RESULTS.md):

1. ``provision`` asks Colab for a runtime (4-7 s), uploads ``config.json`` and a first
   ``heartbeat.json``, and launches :data:`colab_agent.AGENT` as one detached job. The agent installs
   Ollama (~33 s), starts it and stays running: it restarts Ollama if it exits, writes
   ``metrics.json`` and runs the dead-man's switch. We follow its log over plain HTTP, which is safe
   to retry, so a dropped connection (runs 2 and 3) can't break the install.
2. An :class:`SshTunnel` forwards a local port to Ollama on the VM. That port is what the proxy and
   the chat talk to; it streams token by token (run 4).
3. ``heartbeat`` (every 15 s) rewrites ``heartbeat.json`` with a colaboratory-only token, reads
   ``metrics.json`` and reopens the tunnel if it dropped. When the desktop goes quiet for
   ``deadman_minutes``, the VM deletes itself.

Nothing here prints or logs a token or the account's e-mail address.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from typing import Any

import httpx

from ..auth.credentials import ColabCredentials
from ..runtime.state import RuntimeState
from . import colab_cache
from .base import (
    AcceleratorOption,
    AuthExpired,
    BackendError,
    Balance,
    CapacityUnavailable,
    GpuMetrics,
    ProgressCallback,
    ReservedCallback,
    RuntimeGone,
    RuntimeHandle,
    call_progress,
)
from .colab_agent import AGENT, REMOTE_DIR
from .colab_transport import SshTunnel, connect_colab, is_transient, retrying

log = logging.getLogger(__name__)

REL_DIR = REMOTE_DIR.lstrip("/")  # the Jupyter contents API wants paths relative to its root, "/"
AGENT_LOG, AGENT_EXIT = f"{REL_DIR}/agent.log", f"{REL_DIR}/agent.exit"
PROVISION_TIMEOUT_S = 600  # Colab's own operation; usually 4-7 s, longer when a tier is busy
AGENT_READY_TIMEOUT_S = 900  # install + first start; ~40 s measured, generous for slow mirrors
PROXY_TOKEN_MARGIN_S = 10 * 60  # refresh the runtime's proxy token when it has less than this left
GB_PER_MIB = (1 << 20) / 1e9  # nvidia-smi reports MiB; the app shows decimal GB everywhere
INSTALL_HEARTBEAT_S = 60  # keep the dead-man's switch fed while a slow install runs
DRIVE_TOKEN_FILE = f"{REMOTE_DIR}/drive_token.json"
DRIVE_TOKEN_EVERY_S = 20 * 60  # rewrite the machine's Drive token this often while the cache is on
CACHE_STALL_S = 10 * 60  # give up on a cache job whose log hasn't moved for this long

Sleep = Callable[[float], Awaitable[Any]]


class ColabBackend:
    name = "colab"

    def __init__(self, settings: Any, *, credentials: ColabCredentials | None = None,
                 colab_factory: Callable[[Any], Awaitable[Any]] = connect_colab,
                 tunnel_factory: Callable[..., Any] = SshTunnel, sleep: Sleep = asyncio.sleep,
                 poll_s: float = 2.0):
        # Nothing here touches Google: the app must start (and show the Setup tab) while signed out.
        self.settings = settings
        self.creds = credentials or ColabCredentials()
        self._colab_factory = colab_factory
        self._tunnel_factory = tunnel_factory
        self._sleep = sleep
        self._poll_s = poll_s
        self._colab: Any = None
        self._colab_lock = asyncio.Lock()
        self._tunnels: list[Any] = []
        self._shapes: dict[str, set[str]] = {}  # accelerator -> machine shapes this account may use

    # ------------------------------------------------------------------ client
    async def colab(self) -> Any:
        """The fastcolab client, built on first use (needs the Google sign-in)."""
        async with self._colab_lock:
            if self._colab is None:
                try:
                    self._colab = await self._colab_factory(await self.creds.get())
                except Exception as exc:  # offline, signed out, ...: always one of the backend's errors
                    raise _classify(exc, "Connecting to Colab") from exc
            return self._colab

    def forget_sign_in(self) -> None:
        """After signing in again from the Setup tab: rebuild the client with the new credential."""
        self.creds.forget()
        self._colab = None

    async def _api(self, what: str, fn: Callable[[Any], Awaitable[Any]], *, retry: bool = True) -> Any:
        colab = await self.colab()
        try:
            if retry:
                return await retrying(lambda: fn(colab), what, sleep=self._sleep)
            return await fn(colab)
        except BackendError:
            raise
        except Exception as exc:
            raise _classify(exc, what) from exc

    # ------------------------------------------------------------------ catalogue
    async def accelerators(self) -> list[AcceleratorOption]:
        specs = await self._api("Listing GPUs", lambda c: c.specs(eligible_only=False))
        by_accel: dict[str, AcceleratorOption] = {}
        for s in specs:
            accel, variant = s.get("accelerator"), s.get("variant")
            if not accel or variant != "VARIANT_GPU":  # CPU and TPUs can't run Ollama usefully
                continue
            eligible = bool(s.get("eligible"))
            if eligible:
                self._shapes.setdefault(accel, set()).add(s.get("shape") or "SHAPE_STANDARD")
            known = by_accel.get(accel)
            if known is None or (eligible and not known.eligible):
                by_accel[accel] = AcceleratorOption(accel, variant=variant,
                                                    shape=s.get("shape") or "SHAPE_STANDARD", eligible=eligible)
        return list(by_accel.values())

    async def balance(self) -> Balance:
        usage = await self._api("Reading the compute-unit balance", lambda c: c.usage())
        return Balance(units=_num(getattr(usage, "balance", None)),
                       burn_per_hour=_num(getattr(usage, "rate_hourly", None)), estimated=False)

    # ------------------------------------------------------------------ start
    async def provision(self, accelerator: str, ollama_env: dict[str, str],
                        on_progress: ProgressCallback, on_reserved: ReservedCallback | None = None) -> RuntimeHandle:
        await call_progress(on_progress, RuntimeState.PROVISIONING, f"Requesting {accelerator} from Colab")
        colab = await self.colab()
        # Name the runtime ourselves, and record the name before asking, so a timeout, a cancel or
        # a crash during the create still leaves something to delete (Colab may finish the create).
        runtime_id = new_runtime_id()
        if on_reserved is not None:
            on_reserved(runtime_id)
        try:
            rt = await colab.start(accelerator.lower(), high_mem=self._high_mem(accelerator), runtime_id=runtime_id,
                                   timeout=PROVISION_TIMEOUT_S)
        except BaseException as exc:
            await self._delete_quietly(runtime_id)
            if not isinstance(exc, Exception):
                raise
            raise _classify(exc, f"Requesting {accelerator}", capacity=True) from exc
        log.info("Colab runtime %s (%s) assigned", rt.id, accelerator)
        try:
            return await self._set_up(rt, accelerator, ollama_env, on_progress)
        except BaseException as exc:
            # Never leave a paid runtime behind: whatever went wrong (or a cancel), delete it.
            log.warning("Setting up runtime %s failed (%s); deleting it", rt.id, type(exc).__name__)
            await self._delete_quietly(rt.name)
            if isinstance(exc, (BackendError, asyncio.CancelledError)) or not isinstance(exc, Exception):
                raise
            raise _classify(exc, "Setting up the runtime") from exc

    def _high_mem(self, accelerator: str) -> bool:
        """The high-RAM machine if the setting asks for it, unless the plan offers only one of the two."""
        shapes = self._shapes.get(accelerator, set())
        if shapes == {"SHAPE_HIGHMEM"}:
            return True
        if shapes == {"SHAPE_STANDARD"}:
            return False
        return bool(getattr(self.settings, "high_ram", False))

    async def _set_up(self, rt: Any, accelerator: str, env: dict[str, str],
                      on_progress: ProgressCallback) -> RuntimeHandle:
        created = time.time()
        await call_progress(on_progress, RuntimeState.INSTALLING, "Preparing the GPU machine")
        await self._upload(rt, json.dumps({"env": env}), f"{REL_DIR}/config.json")
        await self._write_heartbeat(rt)  # the dead-man's switch is armed before anything slow starts

        await call_progress(on_progress, RuntimeState.INSTALLING, "Installing Ollama")
        await self._launch_agent(rt)
        version = await self._follow_agent(rt, on_progress)

        metrics = await self._first_metrics(rt)
        gpu_name = metrics.get("gpu_name") or accelerator
        vram_total = (_num(metrics.get("vram_total_mib")) or 0.0) * GB_PER_MIB

        await call_progress(on_progress, RuntimeState.INSTALLING, "Opening a secure tunnel")
        tunnel = self._tunnel_factory(lambda: self._url_and_token(rt))
        await tunnel.open()
        self._tunnels.append(tunnel)
        handle = RuntimeHandle(runtime_id=rt.id, accelerator=accelerator, gpu_name=gpu_name,
                               vram_total_gb=round(vram_total, 1), created_at=created,
                               extra={"rt": rt, "tunnel": tunnel, "name": rt.name, "env": dict(env),
                                      "ollama_version": version})
        try:
            async with self.ollama_client(handle, timeout=30) as client:
                r = await client.get("/api/version")
                r.raise_for_status()
        except BaseException:
            await self._close_tunnel(tunnel)
            raise
        log.info("Ollama %s is reachable through the tunnel on port %s", version, tunnel.port)
        return handle

    async def _launch_agent(self, rt: Any) -> None:
        """Start the agent as a detached job, once: a retry only if its log doesn't exist yet."""
        for i in range(3):
            try:
                await rt.launch(AGENT, log=AGENT_LOG, exit_file=AGENT_EXIT)
                return
            except Exception as exc:
                if not is_transient(exc):
                    raise
                await self._sleep(3)
                if await self._read(rt, AGENT_LOG) is not None:
                    return  # it started before the connection dropped: don't start it twice
                if i == 2:
                    raise

    async def _follow_agent(self, rt: Any, on_progress: ProgressCallback) -> str:
        """Wait for the agent's READY line; returns the Ollama version."""
        deadline = time.monotonic() + AGENT_READY_TIMEOUT_S
        shown, fed = "", time.monotonic()
        while time.monotonic() < deadline:
            if time.monotonic() - fed >= INSTALL_HEARTBEAT_S:  # a slow mirror mustn't trip the switch
                fed = time.monotonic()
                try:
                    await self._write_heartbeat(rt)
                except Exception as exc:
                    log.warning("Heartbeat during install failed: %s", exc)
            text = await self._read(rt, AGENT_LOG) or ""
            if m := re.search(r"^AGENT READY version=(\S+)", text, re.M):
                return m.group(1)
            if m := re.search(r"^AGENT FAILED (.*)$", text, re.M):
                tail = "\n".join(text.strip().splitlines()[-5:])
                raise BackendError(f"Couldn't start Ollama on the GPU machine ({m.group(1).strip()}).\n{tail}")
            if exit_code := await self._read(rt, AGENT_EXIT):
                raise BackendError(f"The GPU machine's agent stopped (exit {exit_code.strip()}) before Ollama "
                                   "was ready")
            detail = "Installing Ollama" if "AGENT installing" in text else "Starting Ollama"
            if "AGENT installed" in text:
                detail = "Starting Ollama"
            if detail != shown:
                shown = detail
                await call_progress(on_progress, RuntimeState.INSTALLING, detail)
            await self._sleep(self._poll_s)
        raise BackendError(f"Ollama wasn't ready on the GPU machine after {AGENT_READY_TIMEOUT_S // 60} minutes")

    async def _first_metrics(self, rt: Any) -> dict[str, Any]:
        """The agent writes metrics.json ~5 s after READY; wait briefly for the GPU's name and memory."""
        for _ in range(10):
            m = await self._metrics(rt)
            if m:
                return m
            await self._sleep(self._poll_s)
        return {}

    # ------------------------------------------------------------------ running
    def ollama_client(self, handle: RuntimeHandle, timeout: float | None = None) -> httpx.AsyncClient:
        tunnel = handle.extra.get("tunnel")
        if tunnel is None or tunnel.port is None:
            raise RuntimeGone("The tunnel to the GPU machine is closed")
        return httpx.AsyncClient(base_url=f"http://127.0.0.1:{tunnel.port}",
                                 timeout=httpx.Timeout(timeout) if timeout else httpx.Timeout(None))

    async def heartbeat(self, handle: RuntimeHandle) -> GpuMetrics:
        rt, tunnel = handle.extra["rt"], handle.extra["tunnel"]
        try:
            await self._refresh_proxy_token(rt)
            await self._write_heartbeat(rt)
            m = await self._metrics(rt)
            await tunnel.ensure()
            if handle.extra.get("drive_token_at") and time.time() - handle.extra["drive_token_at"] > DRIVE_TOKEN_EVERY_S:
                try:  # a cache copy may still be running on the machine: keep its token fresh
                    await self._write_drive_token(rt, handle)
                except Exception as exc:
                    log.warning("Couldn't renew the machine's Drive token: %s", exc)
        except (RuntimeGone, AuthExpired):
            raise
        except Exception as exc:
            if await self._is_gone(handle):
                raise RuntimeGone(f"Colab reclaimed the runtime ({handle.accelerator})") from exc
            raise _classify(exc, "Heartbeat") from exc
        return GpuMetrics(
            gpu_name=m.get("gpu_name") or handle.gpu_name,
            vram_used_gb=round((_num(m.get("vram_used_mib")) or 0.0) * GB_PER_MIB, 1),
            vram_total_gb=round((_num(m.get("vram_total_mib")) or 0.0) * GB_PER_MIB, 1) or handle.vram_total_gb,
            gpu_util_pct=_num(m.get("gpu_util_pct")),
            ram_used_gb=_num(m.get("ram_used_gb")),
            ram_total_gb=_num(m.get("ram_total_gb")),
            loaded_models=tuple(m.get("loaded") or ()),
        )

    # ------------------------------------------------------------------ model cache on Drive
    @property
    def cache_on(self) -> bool:
        return bool(getattr(self.settings, "drive_cache", False))

    async def restore_model(self, handle: RuntimeHandle, model: str) -> AsyncIterator[dict[str, Any]]:
        """Copy ``model`` from the Drive cache onto the machine, yielding pull-style progress.

        Ends with ``{"status": "success"}`` if the model was restored; otherwise it just ends (not cached,
        cache off, no Drive access) and the caller downloads the model as usual.
        """
        if not self.cache_on:
            return
        rt = handle.extra["rt"]
        try:
            await self._write_drive_token(rt, handle)
        except (AuthExpired, BackendError) as exc:
            log.warning("Drive cache skipped: %s", exc)
            yield {"status": f"Drive cache skipped: {exc}"}
            return
        async for line in self._cache_job(rt, "restore", model):
            if line.startswith("progress "):
                done, total = (int(x) for x in line.split()[1:3])
                yield {"status": "restoring from Drive", "completed": done, "total": total}
            elif line.startswith("DONE"):
                log.info("Restored %s from the Drive cache (%s)", model, line)
                yield {"status": "success", "from_cache": True}
                return
            else:
                log.info("Drive cache, %s: %s", model, line)
                return

    async def save_model(self, handle: RuntimeHandle, model: str) -> str | None:
        """Copy ``model`` from the machine into the Drive cache; returns what happened, None if the cache is
        off. Runs on the machine; this only follows it, so it can be left running in the background."""
        if not self.cache_on:
            return None
        rt = handle.extra["rt"]
        await self._write_drive_token(rt, handle)
        result = "the copy stopped without a result"
        async for line in self._cache_job(rt, "save", model):
            if not line.startswith("progress "):
                result = line
        return result

    async def _cache_job(self, rt: Any, cmd: str, model: str) -> AsyncIterator[str]:
        """Run the cache job on the machine and yield its CACHE lines as they appear."""
        tag = uuid.uuid4().hex[:8]
        log_path, exit_path = f"{REL_DIR}/cache-{cmd}-{tag}.log", f"{REL_DIR}/cache-{cmd}-{tag}.exit"
        await rt.launch(colab_cache.job(cmd, model, DRIVE_TOKEN_FILE), log=log_path, exit_file=exit_path)
        seen, moved = 0, time.monotonic()
        while True:
            text = await self._read(rt, log_path) or ""
            lines = [x[6:].strip() for x in text.splitlines() if x.startswith("CACHE ")]
            for line in lines[seen:]:
                yield line
                if not line.startswith("progress "):
                    return
            if len(lines) > seen:
                seen, moved = len(lines), time.monotonic()
            elif await self._read(rt, exit_path):
                yield "FAILED the cache job stopped: " + "\n".join(text.strip().splitlines()[-3:])
                return
            elif time.monotonic() - moved > CACHE_STALL_S:
                yield f"FAILED no progress for {CACHE_STALL_S // 60} minutes"
                return
            await self._sleep(max(self._poll_s, 3.0))

    async def _write_drive_token(self, rt: Any, handle: RuntimeHandle) -> None:
        token = await self.creds.drive_token()
        body = {"token": token.token, "expires_at": token.expires_at, "quota_project": self.creds.quota_project}
        await self._upload(rt, json.dumps(body), f"{REL_DIR}/drive_token.json")
        handle.extra["drive_token_at"] = time.time()

    async def _is_gone(self, handle: RuntimeHandle) -> bool:
        try:  # one quick look, no retries: the next heartbeat comes in 15 s anyway
            runtimes = await self._api("Listing runtimes", lambda c: c.runtimes(), retry=False)
            return handle.runtime_id not in [r.id for r in runtimes]
        except Exception:  # can't tell (offline?): treat it as a failed heartbeat, not a loss
            return False

    async def _write_heartbeat(self, rt: Any) -> None:
        narrow = await self.creds.narrow_token()
        # The token's life is sent as seconds from now as well: the VM's clock and this PC's may disagree,
        # and the switch must act while the token still works.
        body = {"deadman_seconds": int(self.settings.deadman_minutes) * 60, "token": narrow.token,
                "token_expires_at": narrow.expires_at, "token_expires_in": int(narrow.expires_at - time.time()),
                "quota_project": self.creds.quota_project, "runtime_name": rt.name}
        await self._upload(rt, json.dumps(body), f"{REL_DIR}/heartbeat.json")

    async def _refresh_proxy_token(self, rt: Any) -> None:
        if _seconds_left(getattr(rt, "expire_time", "")) < PROXY_TOKEN_MARGIN_S:
            await retrying(rt.refresh, "Refreshing the runtime's proxy token", sleep=self._sleep)

    async def _url_and_token(self, rt: Any) -> tuple[str, str]:
        await self._refresh_proxy_token(rt)
        return rt.url, rt.token

    async def _metrics(self, rt: Any) -> dict[str, Any]:
        text = await self._read(rt, f"{REL_DIR}/metrics.json")
        if not text:
            return {}
        try:
            return json.loads(text)
        except ValueError:
            return {}

    # ------------------------------------------------------------------ files
    async def _upload(self, rt: Any, data: str, path: str) -> None:
        await retrying(lambda: rt.upload(data, path), f"Uploading {path.rsplit('/', 1)[-1]}", sleep=self._sleep)

    async def _read(self, rt: Any, path: str) -> str | None:
        """A file's text on the runtime, or None if it doesn't exist (yet)."""
        async def get() -> str | None:
            try:
                return (await rt.download(path)).decode("utf-8", errors="replace")
            except FileNotFoundError:
                return None
        return await retrying(get, f"Reading {path.rsplit('/', 1)[-1]}", sleep=self._sleep)

    # ------------------------------------------------------------------ stop
    async def release(self, handle: RuntimeHandle) -> None:
        tunnel = handle.extra.get("tunnel")
        if tunnel is not None:
            await self._close_tunnel(tunnel)
        await self.release_by_id(handle.extra.get("name") or handle.runtime_id)

    async def list_runtimes(self) -> list[str]:
        runtimes = await self._api("Listing runtimes", lambda c: c.runtimes())
        return [r.id for r in runtimes]

    async def release_by_id(self, runtime_id: str) -> None:
        await self._api(f"Deleting runtime {runtime_id}", lambda c: c.delete(runtime_id, allow_missing=True))
        log.info("Colab runtime %s deleted", runtime_id)

    async def _delete_quietly(self, name: str) -> None:
        """Delete, even if the caller is being cancelled: the delete runs on and logs its own failure."""
        async def delete() -> None:
            try:
                await self.release_by_id(name)
            except Exception as exc:
                log.error("Couldn't delete runtime %s: %s. Check colab.research.google.com.", name, exc)
        await asyncio.shield(asyncio.ensure_future(delete()))

    async def _close_tunnel(self, tunnel: Any) -> None:
        try:
            await tunnel.close()
        except Exception as exc:
            log.debug("closing tunnel: %s", exc)
        if tunnel in self._tunnels:
            self._tunnels.remove(tunnel)

    async def aclose(self) -> None:
        """Close tunnels. Runtimes are left to the manager (stop) or the dead-man's switch."""
        for t in list(self._tunnels):
            await self._close_tunnel(t)


# ---------------------------------------------------------------------- helpers
CAPACITY_HINTS = ("RESOURCE_EXHAUSTED", "FAILED_PRECONDITION", "capacity", "unavailable", "quota",
                  "no backend", "not available", "insufficient")
AUTH_HINTS = ("UNAUTHENTICATED", "invalid_grant", "Reauthentication", "invalid_token")


def new_runtime_id() -> str:
    """An RFC-1034 label (lowercase, starts with a letter, at most 63 chars) that marks it as ours."""
    return f"gc-labs-{uuid.uuid4().hex[:16]}"


def _classify(exc: BaseException, what: str, *, capacity: bool = False) -> BackendError:
    """Turn a fastcolab/HTTP error into the backend's error types."""
    if isinstance(exc, BackendError):
        return exc
    status = getattr(exc, "status_code", None)
    text = f"{type(exc).__name__}: {exc}"
    if status == 401 or isinstance(exc, PermissionError) or any(h.lower() in text.lower() for h in AUTH_HINTS):
        return AuthExpired(f"{what}: Google refused the sign-in. Open the Setup tab to sign in again.")
    if "SERVICE_DISABLED" in text:
        return AuthExpired(f"{what}: the Colab API isn't enabled for the billing project. Finish the Setup tab.")
    if capacity and (status == 429 or any(h.lower() in text.lower() for h in CAPACITY_HINTS)):
        return CapacityUnavailable(f"{what}: Colab has no machine free right now ({_short(exc)})")
    if isinstance(exc, TimeoutError) and capacity:
        return CapacityUnavailable(f"{what}: Colab didn't assign a machine in time")
    err = BackendError(f"{what} failed: {_short(exc)}")
    err.retryable = is_transient(exc)  # type: ignore[attr-defined]
    return err


def _short(exc: BaseException) -> str:
    msg = getattr(exc, "message", None) or str(exc) or type(exc).__name__
    return msg.strip().splitlines()[0][:300]


def _num(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _seconds_left(expire_time: str) -> float:
    """Seconds until an RFC 3339 time like ``2026-12-16T10:00:00.123456789Z``; 0 if unknown."""
    if not expire_time:
        return 0.0
    s = re.sub(r"\.\d+", "", expire_time).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s).timestamp() - time.time()
    except ValueError:
        return 0.0

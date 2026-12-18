"""Owns the one active runtime: start (with Auto GPU fallback), model pulls, stop, orphan recovery.

Backend-agnostic: the same code drives the real Colab backend, the local Ollama
backend and the fake one used in tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..backends.base import (
    AuthExpired,
    Backend,
    BackendError,
    CapacityUnavailable,
    RuntimeGone,
    RuntimeHandle,
)
from ..config import runtime_state_path
from ..events import EventBus
from .state import RuntimeState, StateMachine

# Ollama sends pull progress every second or so; this long a silence means the tunnel is dead.
PULL_SILENCE_S = 300
# A cold load and first prompt took 2.5 minutes on a T4 (spike run 4); big models on slow disks, longer.
WARM_UP_LIMIT_S = 900

log = logging.getLogger(__name__)
S = RuntimeState

# Applied to every Ollama we start (PRD FR-4.3, plus one model at a time so a
# model switch on a 24 GB card doesn't leave the old one occupying VRAM).
OLLAMA_ENV = {
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_KEEP_ALIVE": "-1",
    "OLLAMA_MAX_LOADED_MODELS": "1",
    # One request at a time per model: each extra slot reserves another full context of VRAM, which the
    # fit estimates don't count (a 4-slot default can push a model that "fits" onto the CPU).
    "OLLAMA_NUM_PARALLEL": "1",
    "OLLAMA_HOST": "127.0.0.1:11434",
}


class StartCancelled(BackendError):
    """The user cancelled a start while it was waiting for a free GPU."""


@dataclass
class RetryPolicy:
    """How long to keep asking while every candidate GPU tier is full.

    The first waits come from ``delays``; after them each wait is ``then`` seconds, or the start gives up
    when ``then`` is None. ``max_wait_s`` caps the total time spent waiting (None: until cancelled).
    Waiting costs nothing: no machine is held until one is assigned.
    """

    delays: Sequence[float] = (8, 15, 25, 30)
    then: float | None = 60.0
    max_wait_s: float | None = 180.0

    @classmethod
    def for_minutes(cls, minutes: int) -> RetryPolicy:
        """The policy for the "Keep trying for" setting (0: until the user stops it)."""
        return cls(max_wait_s=minutes * 60.0 if minutes else None)

    def delay(self, round_no: int) -> float | None:
        """The wait after round ``round_no`` (0-based) failed, or None to give up."""
        if round_no < len(self.delays):
            return float(self.delays[round_no])
        return self.then


class RuntimeManager:
    def __init__(self, backend: Backend, bus: EventBus, *, state_file: Path | None = None,
                 retry: RetryPolicy | None = None):
        self.backend = backend
        self.bus = bus
        self.sm = StateMachine()
        self.sm.subscribe(lambda ch: bus.publish("state", old=ch.old, new=ch.new, detail=ch.detail))
        self.handle: RuntimeHandle | None = None
        self.model: str | None = None
        self.num_ctx: int | None = None  # the context window the model was warmed up with
        self.state_file = state_file or runtime_state_path()
        self.retry = retry or RetryPolicy()
        self._lock = asyncio.Lock()
        self._cancel_start = asyncio.Event()
        self._starting: asyncio.Task[Any] | None = None
        self._stops = 0  # counts Stops: a start that was waiting for the lock when one came gives up
        # Called as soon as a GPU is ours, before the model download: the session cap counts from here.
        self.on_provisioned: Callable[[RuntimeHandle], None] | None = None
        self._background: set[asyncio.Task[Any]] = set()  # the task inside start(), so stop() can cancel it
        self._saves: set[asyncio.Task[Any]] = set()  # copies into the Drive cache, followed in the background

    # ------------------------------------------------------------ properties
    @property
    def state(self) -> RuntimeState:
        return self.sm.state

    @property
    def ready(self) -> bool:
        return self.sm.state == S.READY and self.handle is not None

    def client(self, timeout: float | None = None) -> httpx.AsyncClient:
        if self.handle is None:
            raise RuntimeGone("no active runtime")
        return self.backend.ollama_client(self.handle, timeout=timeout)

    # ------------------------------------------------------------ start
    async def start(self, accelerator: str, *, model: str | None = None, num_ctx: int | None = None,
                    preference: Sequence[str] = (), skip: Collection[str] = (),
                    skip_reason: str = "") -> RuntimeHandle:
        """Provision a runtime and (optionally) pull ``model``.

        ``accelerator="auto"`` tries the eligible tiers in ``preference`` order, leaving out those in
        ``skip`` (over the user's hourly limit), and backs off between rounds while every tier is full.
        """
        stops = self._stops
        async with self._lock:
            if self.handle is not None:
                return self.handle
            if self._stops != stops:  # Stop (or sleep) came while this start waited behind another
                self._settle(S.DISCONNECTED, "Start cancelled")
                raise StartCancelled("Stopped before the GPU was started")
            self._cancel_start.clear()
            self._starting = asyncio.current_task()
            try:  # listing GPUs is the first call to Colab, so a sign-out shows up here
                candidates = await self._candidates(accelerator, preference, skip, skip_reason)
                self.handle = await self._provision_with_retry(candidates)
            except AuthExpired as exc:
                self._settle(S.AUTH_EXPIRED, str(exc))
                raise
            except (StartCancelled, asyncio.CancelledError):
                self._settle(S.DISCONNECTED, "Start cancelled")
                raise
            except BackendError as exc:
                self._settle(S.ERROR, str(exc))
                raise
            except Exception as exc:  # a bug mustn't leave the dashboard stuck on "Provisioning"
                log.exception("Start failed")
                self._settle(S.ERROR, f"Start failed: {exc}")
                raise BackendError(f"Start failed: {exc}") from exc
            finally:
                self._starting = None
            self._persist()
            if self.on_provisioned is not None:
                try:
                    self.on_provisioned(self.handle)
                except Exception:
                    log.exception("Recording the session start failed")
            self.bus.publish("runtime.started", runtime_id=self.handle.runtime_id,
                             accelerator=self.handle.accelerator, gpu=self.handle.gpu_name)

        if model:
            async for _ in self.pull(model, num_ctx=num_ctx):
                pass
        elif self.sm.state != S.READY:
            self.sm.to(S.READY, self.handle.gpu_name)
        return self.handle

    def cancel_start(self) -> None:
        """Stop waiting in the Queued state (the user gave up on a full tier)."""
        self._cancel_start.set()

    async def _candidates(self, accelerator: str, preference: Sequence[str], skip: Collection[str] = (),
                          skip_reason: str = "") -> list[str]:
        options = await self.backend.accelerators()
        eligible = [o.accelerator for o in options if o.eligible]
        if accelerator.lower() != "auto":
            if accelerator not in eligible:
                raise BackendError(f"{accelerator} is not available to this account (eligible: "
                                   f"{', '.join(eligible) or 'none'})")
            return [accelerator]
        ordered = [a for a in preference if a in eligible] + [a for a in eligible if a not in preference]
        ordered = [a for a in ordered if a not in ("NONE", "CPU")]  # Auto never picks a CPU-only VM
        if not ordered:
            raise BackendError("This account has no eligible GPUs")
        allowed = [a for a in ordered if a not in skip]
        if not allowed:
            raise BackendError(skip_reason or "Every GPU this account can use is excluded")
        return allowed

    async def _provision_with_retry(self, candidates: list[str]) -> RuntimeHandle:
        last: CapacityUnavailable | None = None
        began = time.monotonic()
        round_no = 0
        while True:
            for accel in candidates:
                try:
                    return await self.backend.provision(accel, dict(OLLAMA_ENV), self._on_progress,
                                                        self._persist_reserved)
                except CapacityUnavailable as exc:
                    log.info("%s unavailable: %s", accel, exc)
                    last = exc
            delay = self.retry.delay(round_no)
            waited = time.monotonic() - began
            if delay is not None and self.retry.max_wait_s is not None:
                delay = min(delay, self.retry.max_wait_s - waited)
            if delay is None or delay <= 0:
                break
            round_no += 1
            limit = self.retry.max_wait_s
            so_far = (f"waited {_mmss(waited)} of {_mmss(limit)}" if limit is not None
                      else f"waiting {_mmss(waited)}; Stop waiting gives up")
            self.sm.to(S.QUEUED, f"{', '.join(candidates)} full; trying again in {delay:.0f}s ({so_far})")
            try:
                await asyncio.wait_for(self._cancel_start.wait(), delay)
            except TimeoutError:
                continue
            raise StartCancelled("Start cancelled while waiting for a GPU")
        waited = time.monotonic() - began
        after = f" after waiting {_mmss(waited)}" if waited >= 1 else ""
        raise CapacityUnavailable(f"No GPU free{after}: {last}")

    async def _on_progress(self, state: RuntimeState, detail: str) -> None:
        self.sm.to(state, detail)

    # ------------------------------------------------------------ models
    async def pull(self, model: str, *, num_ctx: int | None = None) -> AsyncIterator[dict[str, Any]]:
        """Pull (or re-verify) ``model`` on the runtime, yielding Ollama's progress objects.

        The warm-up loads it with a context window of ``num_ctx`` tokens (Ollama's default if None), so a
        chat at that length doesn't make Ollama load it all over again.

        Leaves the state READY with ``self.model`` set on success; on failure the
        state returns to READY (the runtime is still fine) and the error is raised.
        """
        if self.handle is None:
            raise RuntimeGone("no active runtime")
        self.sm.to(S.PULLING, model)
        ok = False
        try:
            installed = await self._installed(model)
            if installed is False:  # a model already on the machine isn't copied again
                restored = False
                async for msg in self._restore(model):
                    if msg.get("status"):
                        self.sm.detail = f"{model} · {msg['status']}"
                    restored = restored or msg.get("status") == "success"
                    yield msg
                if restored and await self._installed(model):
                    self.model = model
                    await self._warm_up(model, num_ctx)
                    return
            async with self.client(timeout=PULL_SILENCE_S) as client:
                async with client.stream("POST", "/api/pull", json={"model": model, "stream": True}) as r:
                    if r.status_code >= 400:
                        body = (await r.aread()).decode(errors="replace")
                        raise BackendError(f"Pull failed for {model}: {_ollama_error(body)}")
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        msg = json.loads(line)
                        if "error" in msg:
                            raise BackendError(f"Pull failed for {model}: {msg['error']}")
                        if msg.get("total"):
                            pct = 100 * msg.get("completed", 0) / msg["total"]
                            self.sm.detail = f"{model} · {pct:.0f}% of {msg['total'] / 1e9:.1f} GB"
                        elif msg.get("status"):
                            self.sm.detail = f"{model} · {msg['status']}"
                        self.bus.publish("pull.progress", model=model, **msg)
                        yield msg
                        if msg.get("status") == "success":
                            ok = True
            if not ok:
                raise BackendError(f"Pull of {model} ended without success")
            self.model = model
            if installed is False:  # newly downloaded: keep it for the next machine
                self._save_to_cache(model)
            await self._warm_up(model, num_ctx)
        except httpx.TimeoutException as exc:  # a dead tunnel mustn't keep a billed GPU "Pulling" forever
            raise BackendError(f"Pull of {model} stalled: no word from the GPU for "
                               f"{PULL_SILENCE_S // 60} minutes") from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"Pull of {model} failed: {exc}") from exc
        finally:
            if self.sm.state == S.PULLING:
                self.sm.to(S.READY, self.model or (self.handle.gpu_name if self.handle else ""))

    async def _installed(self, model: str) -> bool | None:
        """Whether Ollama on the machine has ``model`` (None if it couldn't say)."""
        try:
            async with self.client(timeout=15) as client:
                r = await client.get("/api/tags")
                r.raise_for_status()
                names = {m.get("name") for m in r.json().get("models", [])}
        except (httpx.HTTPError, BackendError, ValueError) as exc:
            log.debug("Listing models: %s", exc)
            return None
        return model in names or (":" not in model and f"{model}:latest" in names)

    async def _restore(self, model: str) -> AsyncIterator[dict[str, Any]]:
        """The model from the Drive cache, for backends that have one; any failure means "download it"."""
        restore = getattr(self.backend, "restore_model", None)
        if restore is None or self.handle is None:
            return
        shown = False
        try:
            async for msg in restore(self.handle, model):
                if msg.get("total"):
                    shown = True
                    self.sm.to(S.PULLING, f"Copying {model} from Drive: "
                                          f"{100 * msg.get('completed', 0) / msg['total']:.0f}%")
                self.bus.publish("pull.progress", model=model, **msg)
                yield msg
        except Exception as exc:  # never let the cache stop a start: the registry still works
            log.warning("Restoring %s from the Drive cache failed: %s", model, exc)
        finally:
            if shown and self.sm.state == S.PULLING:
                self.sm.to(S.PULLING, model)

    def _save_to_cache(self, model: str) -> None:
        """After a download, copy the model into the Drive cache in the background (the machine does it)."""
        save = getattr(self.backend, "save_model", None)
        handle = self.handle
        if save is None or handle is None:
            return

        async def run() -> None:
            try:
                result = await save(handle, model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("Saving %s to the Drive cache failed: %s", model, exc)
                self.bus.publish("toast", level="warning", text=f"Couldn't keep {model} on Drive: {exc}")
                return
            if result is None:
                return
            log.info("Drive cache, %s: %s", model, result)
            if result.startswith("DONE saved"):
                self.bus.publish("toast", level="info", text=f"Saved {model} to your Drive. The next GPU copies "
                                                              "it from there instead of downloading it.")
            elif not result.startswith("DONE"):
                self.bus.publish("toast", level="warning",
                                 text=f"{model} wasn't saved to Drive: {result.split(' ', 1)[-1]}")

        task = asyncio.get_running_loop().create_task(run(), name=f"cache-save:{model}")
        self._saves.add(task)
        task.add_done_callback(self._saves.discard)

    async def _warm_up(self, model: str, num_ctx: int | None = None) -> None:
        """Run the model once before saying Ready.

        On a fresh Colab GPU the first reply costs minutes (spike run 4: load 82 s, prompt 61 s on a
        T4) while later ones take a second. Paying that here, under a visible status, beats a first
        chat that hangs. A failure is logged, not raised: the model is pulled and usable.
        """
        self.sm.to(S.PULLING, f"Warming up {model}" + (f" with a {num_ctx // 1024}k context" if num_ctx else ""))
        t0 = time.monotonic()
        try:
            async with self.client(timeout=WARM_UP_LIMIT_S) as client:
                options: dict[str, Any] = {"num_predict": 1}
                if num_ctx:
                    options["num_ctx"] = num_ctx
                r = await client.post("/api/generate", json={"model": model, "prompt": "Hi", "stream": False,
                                                             "keep_alive": -1, "options": options})
                r.raise_for_status()
        except (httpx.HTTPError, BackendError) as exc:
            log.warning("Warm-up of %s failed after %.0f s: %s", model, time.monotonic() - t0, exc)
            return
        self.num_ctx = num_ctx
        log.info("Warmed up %s in %.1f s (context: %s)", model, time.monotonic() - t0, num_ctx or "Ollama's default")

    # ------------------------------------------------------------ stop
    async def stop(self, reason: str = "user") -> None:
        """Release the GPU. Always attempts the delete, even from ERROR states.

        A start still in progress is cancelled first (its runtime is deleted on the way out), so
        Stop, sleep and shutdown don't wait out a ten-minute install behind the lock.
        """
        self._stops += 1
        starting = self._starting
        if starting is not None and not starting.done() and starting is not asyncio.current_task():
            self._cancel_start.set()
            starting.cancel()
            await asyncio.wait([starting])
        async with self._lock:
            handle = self.handle
            if handle is None:
                if self.sm.state != S.DISCONNECTED:
                    self._settle(S.DISCONNECTED, reason)
                return
            self.sm.to(S.STOPPING, reason)
            # Shielded: if the caller is cancelled (a shutdown budget ran out), the delete still finishes
            # and the state still ends up true, rather than "Stopping" with a live GPU.
            await asyncio.shield(asyncio.ensure_future(self._release(handle, reason)))

    async def _release(self, handle: RuntimeHandle, reason: str) -> None:
        for task in list(self._saves):  # the machine is going: nothing left to follow
            task.cancel()
        try:
            await self.backend.release(handle)
        except Exception as exc:
            log.error("Release of %s failed: %s", handle.runtime_id, exc)
            self.sm.to(S.ERROR, f"Could not release runtime {handle.runtime_id}: {exc}")
            if isinstance(exc, BackendError):
                raise
            raise BackendError(f"Could not release runtime {handle.runtime_id}: {exc}") from exc
        self.handle, self.model, self.num_ctx = None, None, None
        self._forget_released(handle.runtime_id)
        self.sm.to(S.DISCONNECTED, f"Released ({reason})")
        self.bus.publish("runtime.stopped", runtime_id=handle.runtime_id, reason=reason)

    def _settle(self, state: RuntimeState, detail: str) -> None:
        """Move to ``state`` from wherever a failed start left us (via Stopping if need be)."""
        if not self.sm.can(state) and self.sm.can(S.STOPPING):
            self.sm.to(S.STOPPING, detail)
        if self.sm.can(state):
            self.sm.to(state, detail)

    def mark_reclaimed(self, detail: str = "Colab reclaimed the runtime") -> None:
        """Called when a heartbeat finds the VM gone. Nothing left to delete."""
        if self.handle is None:
            return
        rid, handle = self.handle.runtime_id, self.handle
        self.handle, self.model, self.num_ctx = None, None, None
        self._forget_released(rid)
        # Close the tunnel, and delete in case "gone" was wrong (allow-missing, so harmless if it was right).
        with contextlib.suppress(RuntimeError):  # no running loop (tests calling this synchronously)
            task = asyncio.get_running_loop().create_task(self._forget(handle))
            self._background.add(task)
            task.add_done_callback(self._background.discard)
        if self.sm.can(S.RECLAIMED):
            self.sm.to(S.RECLAIMED, detail)
        self.bus.publish("runtime.reclaimed", runtime_id=rid, detail=detail)

    async def _forget(self, handle: RuntimeHandle) -> None:
        try:
            await self.backend.release(handle)
        except Exception as exc:
            log.debug("Cleaning up reclaimed runtime %s: %s", handle.runtime_id, exc)

    # ------------------------------------------------------------ orphans
    def persisted(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def recorded_ids(self) -> list[str]:
        """Every runtime the record says this app may have created and not yet seen deleted."""
        record = self.persisted() or {}
        ids = [record.get("runtime_id"), *(record.get("leftover") or [])]
        return list(dict.fromkeys(i for i in ids if isinstance(i, str) and i))

    async def release_recorded(self) -> tuple[list[str], list[str]]:
        """At start-up: delete the runtimes a previous run recorded and left running.

        Returns (released, others): ``others`` are live runtimes this app didn't create, which are
        only reported. A record made with another backend is kept for when that backend is back.
        """
        record = self.persisted()
        live = await self.find_orphans()
        if record and record.get("backend") not in (None, self.backend.name):
            log.warning("The runtime record is from the %s backend; it is kept until that backend is used",
                        record.get("backend"))
            return [], live
        ours = self.recorded_ids()
        released = []
        for rid in [r for r in ours if r in live]:
            log.warning("Releasing runtime %s left running by a previous session", rid)
            await self.backend.release_by_id(rid)
            released.append(rid)
        self._clear_persisted()
        return released, [r for r in live if r not in ours]

    async def find_orphans(self) -> list[str]:
        """Runtimes the account holds that this process is not managing.

        Includes the one recorded on disk by a previous run that crashed.
        """
        live = await self.backend.list_runtimes()
        mine = {self.handle.runtime_id} if self.handle else set()
        return [rid for rid in live if rid not in mine]

    def clear_auth_expired(self, detail: str) -> None:
        """Back to Disconnected after signing in again, if "Signed out" was only a failed start."""
        if self.sm.state == S.AUTH_EXPIRED and self.handle is None:
            self.sm.to(S.DISCONNECTED, detail)

    def forget_persisted(self) -> None:
        if self.handle is None:
            self._clear_persisted()

    def _persist(self) -> None:
        assert self.handle is not None
        self._write_record(self.handle.runtime_id, accelerator=self.handle.accelerator, phase="running")

    def _persist_reserved(self, runtime_id: str) -> None:
        """Called by the backend just before it asks for ``runtime_id``."""
        self._write_record(runtime_id, phase="provisioning")

    def _write_record(self, runtime_id: str, **extra: Any) -> None:
        # Earlier IDs from this start (a timed-out create, a capacity retry) stay listed until a
        # later start-up sees them gone: a delete that failed quietly must not be forgotten.
        leftover = [r for r in self.recorded_ids() if r != runtime_id][-20:]
        data = {"runtime_id": runtime_id, "backend": self.backend.name, "started_at": time.time(),
                "leftover": leftover, **extra}
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self.state_file)

    def _clear_persisted(self) -> None:
        self.state_file.unlink(missing_ok=True)

    def _forget_released(self, runtime_id: str) -> None:
        """Drop ``runtime_id`` from the record, keeping earlier ones whose delete may have failed.

        A create that timed out, or a delete during sleep, can leave a runtime running that never got
        the dead-man's switch. It stays recorded, and is swept now in the background (and at the next
        start-up), rather than forgotten with the runtime that was just released.
        """
        self._drop_from_record({runtime_id})
        leftover = self.recorded_ids()
        if leftover:
            with contextlib.suppress(RuntimeError):  # no running loop
                task = asyncio.get_running_loop().create_task(self._sweep(leftover))
                self._background.add(task)
                task.add_done_callback(self._background.discard)

    async def _sweep(self, ids: list[str]) -> None:
        """Delete these earlier runtimes if they're still running, then drop them from the record.

        Only ``ids``: a start may have begun meanwhile, and its runtime is in the record too.
        """
        try:
            live = set(await self.backend.list_runtimes())
            for rid in ids:
                if rid in live:
                    log.warning("Releasing runtime %s left over from an earlier start", rid)
                    await self.backend.release_by_id(rid)
        except Exception as exc:  # offline: the record keeps them for the next start-up
            log.info("Couldn't sweep leftover runtimes now (%s); the next start-up will", exc)
            return
        self._drop_from_record(set(ids))

    def _drop_from_record(self, ids: set[str]) -> None:
        record = self.persisted()
        if record is None:
            return
        rid = record.get("runtime_id")
        rid = None if rid in ids else rid
        leftover = [r for r in record.get("leftover") or [] if r not in ids]
        if not rid and not leftover:
            self._clear_persisted()
            return
        record.update(runtime_id=rid, leftover=leftover)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(self.state_file)


def _mmss(seconds: float) -> str:
    m, s = divmod(int(max(0, seconds)), 60)
    return f"{m}:{s:02d}"


def _ollama_error(body: str) -> str:
    try:
        return json.loads(body).get("error", body)
    except ValueError:
        return body.strip()[:300]

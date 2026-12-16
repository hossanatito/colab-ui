"""Owns the one active runtime: start (with Auto GPU fallback), model pulls, stop, orphan recovery.

Backend-agnostic: the same code drives the real Colab backend, the local Ollama
backend and the fake one used in tests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Sequence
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

log = logging.getLogger(__name__)
S = RuntimeState

# Applied to every Ollama we start (PRD FR-4.3, plus one model at a time so a
# model switch on a 24 GB card doesn't leave the old one occupying VRAM).
OLLAMA_ENV = {
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_KEEP_ALIVE": "-1",
    "OLLAMA_MAX_LOADED_MODELS": "1",
    "OLLAMA_HOST": "127.0.0.1:11434",
}


class StartCancelled(BackendError):
    """The user cancelled a start while it was waiting for a free GPU."""


@dataclass
class RetryPolicy:
    """Backoff between rounds when every candidate GPU tier is full."""

    delays: Sequence[float] = (8, 15, 25, 30, 30, 30)  # seconds; one round per entry

    @property
    def rounds(self) -> int:
        return len(self.delays) + 1


class RuntimeManager:
    def __init__(self, backend: Backend, bus: EventBus, *, state_file: Path | None = None,
                 retry: RetryPolicy | None = None):
        self.backend = backend
        self.bus = bus
        self.sm = StateMachine()
        self.sm.subscribe(lambda ch: bus.publish("state", old=ch.old, new=ch.new, detail=ch.detail))
        self.handle: RuntimeHandle | None = None
        self.model: str | None = None
        self.state_file = state_file or runtime_state_path()
        self.retry = retry or RetryPolicy()
        self._lock = asyncio.Lock()
        self._cancel_start = asyncio.Event()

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
    async def start(self, accelerator: str, *, model: str | None = None,
                    preference: Sequence[str] = ()) -> RuntimeHandle:
        """Provision a runtime and (optionally) pull ``model``.

        ``accelerator="auto"`` tries the eligible tiers in ``preference`` order,
        backing off between rounds while every tier is full.
        """
        async with self._lock:
            if self.handle is not None:
                return self.handle
            self._cancel_start.clear()
            try:  # listing GPUs is the first call to Colab, so a sign-out shows up here
                candidates = await self._candidates(accelerator, preference)
                self.handle = await self._provision_with_retry(candidates)
            except AuthExpired as exc:
                self.sm.to(S.AUTH_EXPIRED, str(exc))
                raise
            except (StartCancelled, asyncio.CancelledError):
                if self.sm.can(S.DISCONNECTED):
                    self.sm.to(S.DISCONNECTED, "Start cancelled")
                raise
            except BackendError as exc:
                self.sm.to(S.ERROR, str(exc))
                raise
            self._persist()
            self.bus.publish("runtime.started", runtime_id=self.handle.runtime_id,
                             accelerator=self.handle.accelerator, gpu=self.handle.gpu_name)

        if model:
            async for _ in self.pull(model):
                pass
        elif self.sm.state != S.READY:
            self.sm.to(S.READY, self.handle.gpu_name)
        return self.handle

    def cancel_start(self) -> None:
        """Stop waiting in the Queued state (the user gave up on a full tier)."""
        self._cancel_start.set()

    async def _candidates(self, accelerator: str, preference: Sequence[str]) -> list[str]:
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
        return ordered

    async def _provision_with_retry(self, candidates: list[str]) -> RuntimeHandle:
        last: CapacityUnavailable | None = None
        for round_no in range(self.retry.rounds):
            for accel in candidates:
                try:
                    return await self.backend.provision(accel, dict(OLLAMA_ENV), self._on_progress)
                except CapacityUnavailable as exc:
                    log.info("%s unavailable: %s", accel, exc)
                    last = exc
            if round_no == self.retry.rounds - 1:
                break
            delay = self.retry.delays[round_no]
            self.sm.to(S.QUEUED, f"{', '.join(candidates)} full; retrying in {delay:.0f}s "
                                 f"(round {round_no + 1}/{self.retry.rounds - 1})")
            try:
                await asyncio.wait_for(self._cancel_start.wait(), delay)
            except TimeoutError:
                continue
            raise StartCancelled("Start cancelled while waiting for a GPU")
        raise CapacityUnavailable(f"No GPU available after {self.retry.rounds} rounds: {last}")

    async def _on_progress(self, state: RuntimeState, detail: str) -> None:
        self.sm.to(state, detail)

    # ------------------------------------------------------------ models
    async def pull(self, model: str) -> AsyncIterator[dict[str, Any]]:
        """Pull (or re-verify) ``model`` on the runtime, yielding Ollama's progress objects.

        Leaves the state READY with ``self.model`` set on success; on failure the
        state returns to READY (the runtime is still fine) and the error is raised.
        """
        if self.handle is None:
            raise RuntimeGone("no active runtime")
        self.sm.to(S.PULLING, model)
        ok = False
        try:
            async with self.client(timeout=None) as client:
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
                        self.bus.publish("pull.progress", model=model, **msg)
                        yield msg
                        if msg.get("status") == "success":
                            ok = True
            if not ok:
                raise BackendError(f"Pull of {model} ended without success")
            self.model = model
            await self._warm_up(model)
        finally:
            if self.sm.state == S.PULLING:
                self.sm.to(S.READY, self.model or (self.handle.gpu_name if self.handle else ""))

    async def _warm_up(self, model: str) -> None:
        """Run the model once before saying Ready.

        On a fresh Colab GPU the first reply costs minutes (spike run 4: load 82 s, prompt 61 s on a
        T4) while later ones take a second. Paying that here, under a visible status, beats a first
        chat that hangs. A failure is logged, not raised: the model is pulled and usable.
        """
        self.sm.to(S.PULLING, f"Warming up {model}")
        t0 = time.monotonic()
        try:
            async with self.client(timeout=None) as client:
                r = await client.post("/api/generate", json={"model": model, "prompt": "Hi", "stream": False,
                                                             "keep_alive": -1, "options": {"num_predict": 1}})
                r.raise_for_status()
        except (httpx.HTTPError, BackendError) as exc:
            log.warning("Warm-up of %s failed after %.0f s: %s", model, time.monotonic() - t0, exc)
            return
        log.info("Warmed up %s in %.1f s", model, time.monotonic() - t0)

    # ------------------------------------------------------------ stop
    async def stop(self, reason: str = "user") -> None:
        """Release the GPU. Always attempts the delete, even from ERROR states."""
        async with self._lock:
            handle = self.handle
            if handle is None:
                if self.sm.state not in (S.DISCONNECTED,) and self.sm.can(S.DISCONNECTED):
                    self.sm.to(S.DISCONNECTED, reason)
                return
            self.sm.to(S.STOPPING, reason)
            try:
                await self.backend.release(handle)
            except BackendError as exc:
                log.error("Release of %s failed: %s", handle.runtime_id, exc)
                self.sm.to(S.ERROR, f"Could not release runtime {handle.runtime_id}: {exc}")
                raise
            self.handle, self.model = None, None
            self._clear_persisted()
            self.sm.to(S.DISCONNECTED, f"Released ({reason})")
            self.bus.publish("runtime.stopped", runtime_id=handle.runtime_id, reason=reason)

    def mark_reclaimed(self, detail: str = "Colab reclaimed the runtime") -> None:
        """Called when a heartbeat finds the VM gone. Nothing left to delete."""
        if self.handle is None:
            return
        rid = self.handle.runtime_id
        self.handle, self.model = None, None
        self._clear_persisted()
        if self.sm.can(S.RECLAIMED):
            self.sm.to(S.RECLAIMED, detail)
        self.bus.publish("runtime.reclaimed", runtime_id=rid, detail=detail)

    # ------------------------------------------------------------ orphans
    def persisted(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    async def find_orphans(self) -> list[str]:
        """Runtimes the account holds that this process is not managing.

        Includes the one recorded on disk by a previous run that crashed.
        """
        live = await self.backend.list_runtimes()
        mine = {self.handle.runtime_id} if self.handle else set()
        return [rid for rid in live if rid not in mine]

    async def release_orphans(self, runtime_ids: Sequence[str]) -> None:
        for rid in runtime_ids:
            await self.backend.release_by_id(rid)
        record = self.persisted()
        if record and record.get("runtime_id") in runtime_ids:
            self._clear_persisted()

    def clear_auth_expired(self, detail: str) -> None:
        """Back to Disconnected after signing in again, if "Signed out" was only a failed start."""
        if self.sm.state == S.AUTH_EXPIRED and self.handle is None:
            self.sm.to(S.DISCONNECTED, detail)

    def forget_persisted(self) -> None:
        if self.handle is None:
            self._clear_persisted()

    def _persist(self) -> None:
        assert self.handle is not None
        data = {"runtime_id": self.handle.runtime_id, "accelerator": self.handle.accelerator,
                "backend": self.backend.name, "started_at": time.time()}
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self.state_file)

    def _clear_persisted(self) -> None:
        self.state_file.unlink(missing_ok=True)


def _ollama_error(body: str) -> str:
    try:
        return json.loads(body).get("error", body)
    except ValueError:
        return body.strip()[:300]

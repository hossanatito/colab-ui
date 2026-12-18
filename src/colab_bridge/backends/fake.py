"""Scripted backend: instant, free, deterministic. Used by tests and for UI work."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import httpx

from ..runtime.state import RuntimeState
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

if TYPE_CHECKING:
    from .fake_ollama import FakeOllamaServer

FAKE_GPUS = {
    "T4": ("Tesla T4", 16.1, 2.0),  # VRAM in decimal GB, as the real backend reports it
    "L4": ("NVIDIA L4", 24.2, 3.0),
    "A100": ("NVIDIA A100-SXM4-40GB", 42.9, 11.0),
    "G4": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 102.6, 7.5),
    "H100": ("NVIDIA H100 80GB HBM3", 85.5, 18.0),
}


class FakeBackend:
    name = "fake"

    def __init__(
        self,
        *,
        eligible: tuple[str, ...] = ("T4", "L4", "A100", "G4", "H100"),
        full_tiers: dict[str, int] | None = None,  # accelerator -> how many attempts report "full"
        delay: float = 0.0,
        token_delay: float = 0.0,
        start_balance: float = 200.0,
        preinstalled_models: tuple[str, ...] = (),
        auth_ok: bool = True,
        drive_cache: dict[str, int] | None = None,  # model -> size: a simulated Drive cache (None: cache off)
    ):
        self.eligible = eligible
        self.full_tiers = dict(full_tiers or {})
        self.delay = delay
        self.token_delay = token_delay
        self.start_balance = start_balance
        self.preinstalled = preinstalled_models
        self.auth_ok = auth_ok
        self._servers: dict[str, FakeOllamaServer] = {}
        self._started: dict[str, tuple[float, float]] = {}  # id -> (start time, burn/hr)
        self._spent_closed = 0.0
        self._ids = itertools.count(1)
        self.heartbeats = 0
        self.provision_attempts: list[str] = []
        self.drive_cache = drive_cache
        self.saved: list[str] = []
        self.fail_list = False  # list_runtimes fails, as when offline

    async def accelerators(self) -> list[AcceleratorOption]:
        return [AcceleratorOption(a, eligible=a in self.eligible) for a in FAKE_GPUS]

    async def provision(self, accelerator: str, ollama_env: dict[str, str],
                        on_progress: ProgressCallback, on_reserved: ReservedCallback | None = None) -> RuntimeHandle:
        if not self.auth_ok:
            raise AuthExpired("fake: signed out")
        self.provision_attempts.append(accelerator)
        await call_progress(on_progress, RuntimeState.PROVISIONING, f"Requesting {accelerator}")
        if accelerator not in self.eligible:
            raise CapacityUnavailable(f"{accelerator} is not available to this account")
        if self.full_tiers.get(accelerator, 0) > 0:
            self.full_tiers[accelerator] -= 1
            raise CapacityUnavailable(f"No {accelerator} machines available right now")
        runtime_id = f"fake-{next(self._ids)}"
        if on_reserved is not None:
            on_reserved(runtime_id)
        await asyncio.sleep(self.delay)
        await call_progress(on_progress, RuntimeState.INSTALLING, "Starting Ollama")
        from .fake_ollama import FakeOllama, FakeOllamaServer  # FastAPI: only when a fake GPU starts

        server = FakeOllamaServer(FakeOllama(self.token_delay, list(self.preinstalled)))
        await server.start()
        self._servers[runtime_id] = server
        name, vram, burn = FAKE_GPUS[accelerator]
        self._started[runtime_id] = (time.time(), burn)
        return RuntimeHandle(runtime_id, accelerator, gpu_name=name, vram_total_gb=vram,
                             created_at=time.time(), extra={"env": dict(ollama_env)})

    async def restore_model(self, handle: RuntimeHandle, model: str) -> AsyncIterator[dict[str, Any]]:
        if self.drive_cache is None or model not in self.drive_cache:
            return
        total = self.drive_cache[model]
        for done in (0, total // 2, total):
            await asyncio.sleep(self.delay / 10)
            yield {"status": "restoring from Drive", "completed": done, "total": total}
        self.server(handle).fake.models.add(model)
        yield {"status": "success", "from_cache": True}

    async def save_model(self, handle: RuntimeHandle, model: str) -> str | None:
        if self.drive_cache is None:
            return None
        await asyncio.sleep(self.delay / 10)
        if model in self.drive_cache:
            return "DONE already"
        self.drive_cache[model] = 17_000_000_000
        self.saved.append(model)
        return "DONE saved 17.0 GB"

    def server(self, handle: RuntimeHandle) -> FakeOllamaServer:
        try:
            return self._servers[handle.runtime_id]
        except KeyError:
            raise RuntimeGone(handle.runtime_id) from None

    def ollama_client(self, handle: RuntimeHandle, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.server(handle).url, timeout=timeout)

    async def heartbeat(self, handle: RuntimeHandle) -> GpuMetrics:
        server = self.server(handle)
        self.heartbeats += 1
        loaded = (server.fake.loaded,) if server.fake.loaded else ()
        return GpuMetrics(handle.gpu_name, 2.0 if loaded else 0.3, handle.vram_total_gb, 0.0, 4.0, 51.0, loaded)

    async def balance(self) -> Balance:
        now = time.time()
        live = sum((now - t0) / 3600 * burn for t0, burn in self._started.values())
        burn = sum(b for _, b in self._started.values())
        return Balance(self.start_balance - self._spent_closed - live, burn, estimated=False)

    async def release(self, handle: RuntimeHandle) -> None:
        await self.release_by_id(handle.runtime_id)

    async def list_runtimes(self) -> list[str]:
        if self.fail_list:
            raise BackendError("offline (simulated)")
        return list(self._servers)

    async def release_by_id(self, runtime_id: str) -> None:
        server = self._servers.pop(runtime_id, None)
        if runtime_id in self._started:
            t0, burn = self._started.pop(runtime_id)
            self._spent_closed += (time.time() - t0) / 3600 * burn
        if server is not None:
            await server.stop()

    def simulate_reclaim(self, handle: RuntimeHandle) -> None:
        """Make the VM vanish as if Colab took it back (next heartbeat raises RuntimeGone)."""
        server = self._servers.pop(handle.runtime_id, None)
        self._started.pop(handle.runtime_id, None)
        if server is not None:
            asyncio.get_running_loop().create_task(server.stop())

    async def aclose(self) -> None:
        for rid in list(self._servers):
            await self.release_by_id(rid)

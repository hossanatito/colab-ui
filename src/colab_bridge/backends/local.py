"""Use an Ollama already running on this PC. For development: real models, zero compute units."""

from __future__ import annotations

import time

import httpx

from ..runtime.state import RuntimeState
from .base import (
    AcceleratorOption,
    BackendError,
    Balance,
    GpuMetrics,
    ProgressCallback,
    ReservedCallback,
    RuntimeHandle,
    call_progress,
)


class LocalOllamaBackend:
    name = "local"

    def __init__(self, base_url: str = "http://127.0.0.1:11434"):
        self.base_url = base_url.rstrip("/")
        self._active: RuntimeHandle | None = None

    async def accelerators(self) -> list[AcceleratorOption]:
        return [AcceleratorOption("LOCAL", variant="LOCAL")]

    async def provision(self, accelerator: str, ollama_env: dict[str, str],
                        on_progress: ProgressCallback, on_reserved: ReservedCallback | None = None) -> RuntimeHandle:
        await call_progress(on_progress, RuntimeState.PROVISIONING, "Connecting to local Ollama")
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=5) as client:
                r = await client.get("/api/version")
                r.raise_for_status()
                version = r.json().get("version", "?")
        except (httpx.HTTPError, ValueError) as exc:
            raise BackendError(f"No Ollama answering at {self.base_url} ({exc})") from exc
        await call_progress(on_progress, RuntimeState.INSTALLING, f"Local Ollama {version}")
        self._active = RuntimeHandle("local", "LOCAL", gpu_name="Local GPU", created_at=time.time())
        return self._active

    def ollama_client(self, handle: RuntimeHandle, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    async def heartbeat(self, handle: RuntimeHandle) -> GpuMetrics:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=5) as client:
            r = await client.get("/api/ps")
            r.raise_for_status()
            models = r.json().get("models", [])
        used = sum(m.get("size_vram", 0) for m in models) / 1e9
        return GpuMetrics("Local GPU", used, 0.0, None, None, None, tuple(m.get("name", "") for m in models))

    async def balance(self) -> Balance:
        return Balance(None, 0.0, estimated=True)

    async def release(self, handle: RuntimeHandle) -> None:
        self._active = None  # we never stop the user's own Ollama

    async def list_runtimes(self) -> list[str]:
        return []

    async def release_by_id(self, runtime_id: str) -> None:
        return None

    async def aclose(self) -> None:
        return None

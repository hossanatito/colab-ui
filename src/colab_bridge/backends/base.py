"""The contract every runtime backend implements.

Three implementations:
* ``ColabBackend`` (Phase 2A): the real Google Colab GPU, via fastcolab.
* ``LocalOllamaBackend``: an Ollama already running on this PC, for development.
* ``FakeBackend``: scripted and instant, for tests and UI work. Costs nothing.

Everything above this layer (proxy, UI, watchdogs) talks to Ollama through
:meth:`Backend.ollama_client`, so it never needs to know *how* the bytes get
to the VM (proxy path, SSH tunnel or kernel relay, decided by the Phase 0 spike).
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import httpx

from ..runtime.state import RuntimeState

ProgressCallback = Callable[[RuntimeState, str], Awaitable[None] | None]
ReservedCallback = Callable[[str], None]


async def call_progress(cb: ProgressCallback, state: RuntimeState, detail: str) -> None:
    """Invoke a progress callback that may be sync or async."""
    result = cb(state, detail)
    if inspect.isawaitable(result):
        await result


class BackendError(RuntimeError):
    """A backend operation failed. ``retryable`` hints whether trying again could help."""

    retryable = False


class CapacityUnavailable(BackendError):
    """The requested GPU tier has no free machines right now (try later or another tier)."""

    retryable = True


class AuthExpired(BackendError):
    """Google credentials are missing, revoked or expired; the user must sign in again."""


class RuntimeGone(BackendError):
    """The VM no longer exists (deleted elsewhere, reclaimed by Colab, 24 h cap)."""


@dataclass(frozen=True)
class AcceleratorOption:
    """One entry from ``runtimespecs.list`` (or the local/fake equivalent)."""

    accelerator: str  # "T4", "L4", "A100", "G4", "H100", "NONE" (CPU)
    variant: str = "VARIANT_GPU"
    shape: str = "SHAPE_STANDARD"
    eligible: bool = True


@dataclass
class RuntimeHandle:
    """A live runtime. ``extra`` holds backend-private data (e.g. the fastcolab object)."""

    runtime_id: str
    accelerator: str
    gpu_name: str = ""
    vram_total_gb: float = 0.0
    created_at: float = 0.0
    extra: dict = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class GpuMetrics:
    gpu_name: str = ""
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    gpu_util_pct: float | None = None
    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    loaded_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class Balance:
    units: float | None  # None when unknown
    burn_per_hour: float | None
    estimated: bool  # True when not read live from Colab


@runtime_checkable
class Backend(Protocol):
    name: str

    async def accelerators(self) -> list[AcceleratorOption]:
        """Hardware this account can request. Only ``eligible`` entries should be offered."""
        ...

    async def provision(self, accelerator: str, ollama_env: dict[str, str],
                        on_progress: ProgressCallback, on_reserved: ReservedCallback | None = None) -> RuntimeHandle:
        """Create the VM, install and start Ollama, and return when ``/api/version`` answers.

        Reports PROVISIONING then INSTALLING through ``on_progress``. Raises
        :class:`CapacityUnavailable` if the tier is full. A backend that names the VM before
        asking for it passes that ID to ``on_reserved`` first, so a crash or cancel mid-create
        still leaves a record of what to delete.
        """
        ...

    def ollama_client(self, handle: RuntimeHandle, timeout: float | None = None) -> httpx.AsyncClient:
        """An httpx client whose base URL reaches the remote Ollama. Caller closes it."""
        ...

    async def heartbeat(self, handle: RuntimeHandle) -> GpuMetrics:
        """Tell the VM we're still here (feeds the dead-man's switch) and read metrics.

        Raises :class:`RuntimeGone` if the VM no longer exists.
        """
        ...

    async def balance(self) -> Balance:
        ...

    async def release(self, handle: RuntimeHandle) -> None:
        """Delete the VM. Must be idempotent: releasing a gone runtime is not an error."""
        ...

    async def list_runtimes(self) -> list[str]:
        """IDs of every runtime this account currently holds (for orphan recovery)."""
        ...

    async def release_by_id(self, runtime_id: str) -> None:
        ...

    async def aclose(self) -> None:
        ...

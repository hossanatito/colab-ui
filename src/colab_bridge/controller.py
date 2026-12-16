"""AppController: the one facade the UI, tray and proxy talk to.

It owns the shared pieces (settings, event bus, history store, catalog,
backend, runtime manager). Phase 2 adds the guardians and the proxy; Phase 3
builds the UI against :meth:`snapshot` and the action methods here.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .backends.base import Backend, Balance, GpuMetrics
from .backends.fake import FakeBackend
from .backends.local import LocalOllamaBackend
from .catalog.catalog import Catalog, default_catalog
from .config import BackendKind, Settings
from .events import EventBus
from .runtime.manager import RuntimeManager
from .runtime.state import RuntimeState
from .store.db import HistoryStore

log = logging.getLogger(__name__)


def make_backend(settings: Settings) -> Backend:
    if settings.backend == BackendKind.FAKE:
        return FakeBackend(preinstalled_models=(settings.default_model,), token_delay=0.02, delay=1.0)
    if settings.backend == BackendKind.LOCAL:
        return LocalOllamaBackend(settings.local_ollama_url)
    from .backends.colab import ColabBackend  # Phase 2A; imported lazily (pulls in fastcolab)

    return ColabBackend(settings)


@dataclass
class Snapshot:
    """Everything the header bar and tray need, in one read (PRD FR-2.1)."""

    state: RuntimeState
    detail: str
    accelerator: str | None = None
    gpu_name: str | None = None
    model: str | None = None
    session_started: float | None = None
    metrics: GpuMetrics | None = None
    balance: Balance | None = None
    last_tok_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def session_seconds(self) -> float:
        return time.time() - self.session_started if self.session_started else 0.0


class AppController:
    def __init__(self, settings: Settings, *, backend: Backend | None = None, store: HistoryStore | None = None,
                 catalog: Catalog | None = None, bus: EventBus | None = None):
        self.settings = settings
        self.bus = bus or EventBus()
        self.backend = backend or make_backend(settings)
        self.store = store or HistoryStore()
        self.catalog = catalog or default_catalog()
        self.runtime = RuntimeManager(self.backend, self.bus)
        self.metrics: GpuMetrics | None = None
        self.balance: Balance | None = None
        self.last_tok_s: float | None = None

    # ------------------------------------------------------------ reads
    def snapshot(self) -> Snapshot:
        h = self.runtime.handle
        return Snapshot(self.runtime.state, self.runtime.sm.detail,
                        accelerator=h.accelerator if h else None, gpu_name=h.gpu_name if h else None,
                        model=self.runtime.model, session_started=h.created_at if h else None,
                        metrics=self.metrics, balance=self.balance, last_tok_s=self.last_tok_s)

    # ------------------------------------------------------------ actions
    async def start_runtime(self, accelerator: str | None = None, model: str | None = None) -> None:
        await self.runtime.start(accelerator or self.settings.accelerator,
                                 model=model or self.settings.default_model,
                                 preference=self.settings.auto_preference)

    async def stop_runtime(self, reason: str = "user") -> None:
        await self.runtime.stop(reason)

    async def aclose(self) -> None:
        """Shutdown path: release the GPU first (it's the thing that costs money), then the rest."""
        try:
            if self.runtime.handle is not None:
                await self.runtime.stop("app exit")
        finally:
            await self.backend.aclose()
            self.store.close()

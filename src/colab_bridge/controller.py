"""AppController: the one facade the UI, tray and proxy talk to.

It owns the shared pieces (settings, event bus, history store, catalog,
backend, runtime manager), the protections (activity tracking, idle shutdown,
budget, heartbeat, balance) and wake-on-request. The proxy server and the UI
are built on top of it and only call :meth:`snapshot` and the action methods.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .auth.secrets import SecretStore
from .backends.base import Backend, BackendError, Balance, GpuMetrics
from .backends.fake import FakeBackend
from .backends.local import LocalOllamaBackend
from .catalog.catalog import Catalog, default_catalog
from .config import BackendKind, Settings
from .events import EventBus
from .guardians import Guardians
from .guardians.activity import ActivityTracker
from .guardians.budget import BudgetGuard
from .guardians.idle import IdleWatchdog
from .guardians.monitors import BalanceMonitor, HeartbeatMonitor
from .proxy.security import get_or_create_api_key, rotate_api_key
from .proxy.wake import WakeController
from .runtime.manager import RuntimeManager
from .runtime.state import RuntimeState
from .store.db import HistoryStore

log = logging.getLogger(__name__)


class BudgetRefused(BackendError):
    """Starting now would break one of the user's budget rules."""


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
                 catalog: Catalog | None = None, bus: EventBus | None = None, secrets: SecretStore | None = None,
                 activity: ActivityTracker | None = None):
        self.settings = settings
        self.bus = bus or EventBus()
        self.backend = backend or make_backend(settings)
        self.store = store or HistoryStore()
        self.catalog = catalog or default_catalog()
        self.secrets = secrets or SecretStore()
        self.runtime = RuntimeManager(self.backend, self.bus)
        self.metrics: GpuMetrics | None = None
        self.balance: Balance | None = None
        self.last_tok_s: float | None = None
        # protections
        self.activity = activity or ActivityTracker()
        self.idle = IdleWatchdog(self)
        self.budget = BudgetGuard(self)
        self.heartbeat = HeartbeatMonitor(self)
        self.balance_monitor = BalanceMonitor(self)
        self.guardians = Guardians(self)
        self.wake = WakeController(self)
        self._api_key: str | None = None

    # ------------------------------------------------------------ reads
    @property
    def api_key(self) -> str:
        if self._api_key is None:
            self._api_key = get_or_create_api_key(self.secrets)
        return self._api_key

    def rotate_api_key(self) -> str:
        self._api_key = rotate_api_key(self.secrets)
        self.bus.publish("api_key.rotated")
        return self._api_key

    def snapshot(self) -> Snapshot:
        h = self.runtime.handle
        used, estimated = self.budget.session_units()
        return Snapshot(self.runtime.state, self.runtime.sm.detail,
                        accelerator=h.accelerator if h else None, gpu_name=h.gpu_name if h else None,
                        model=self.runtime.model, session_started=h.created_at if h else None,
                        metrics=self.metrics, balance=self.balance, last_tok_s=self.last_tok_s,
                        extra={"session_units": used, "session_units_estimated": estimated,
                               "in_flight": self.activity.in_flight, "idle_seconds": self.activity.idle_seconds()})

    # ------------------------------------------------------------ actions
    async def start(self) -> None:
        """App start-up: background protections, and the first balance read."""
        self.guardians.start()

    async def start_runtime(self, accelerator: str | None = None, model: str | None = None) -> None:
        if self.runtime.handle is None:
            if reason := self.budget.start_refusal(self.balance):
                raise BudgetRefused(reason)
        self.activity.touch()  # a fresh runtime gets a full idle period
        try:
            await self.runtime.start(accelerator or self.settings.accelerator,
                                     model=model or self.settings.default_model,
                                     preference=self.settings.auto_preference)
        finally:
            h = self.runtime.handle
            if h is not None and self.budget.started_at is None:
                self.budget.on_started(h.runtime_id, h.accelerator, h.gpu_name, at=h.created_at or None)
            self.activity.touch()

    async def stop_runtime(self, reason: str = "user") -> None:
        had_runtime = self.runtime.handle is not None
        await self.runtime.stop(reason)
        if had_runtime:
            self.budget.on_ended(reason)
            self.metrics = None

    async def aclose(self) -> None:
        """Shutdown path: release the GPU first (it's the thing that costs money), then the rest."""
        try:
            await self.wake.aclose()
            await self.guardians.stop()
            if self.runtime.handle is not None:
                await self.stop_runtime("app exit")
        finally:
            await self.backend.aclose()
            self.store.close()

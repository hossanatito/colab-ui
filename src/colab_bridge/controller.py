"""AppController: the one facade the UI, tray and proxy talk to.

It owns the shared pieces (settings, event bus, history store, catalog,
backend, runtime manager), the protections (activity tracking, idle shutdown,
budget, heartbeat, balance) and wake-on-request. The proxy server and the UI
are built on top of it and only call :meth:`snapshot` and the action methods.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from .auth.gcloud_wizard import adc_path
from .auth.secrets import SecretStore
from .backends.base import AcceleratorOption, Backend, BackendError, Balance, GpuMetrics, RuntimeHandle
from .backends.fake import FakeBackend
from .backends.local import LocalOllamaBackend
from .catalog.catalog import Catalog, GpuVariant, default_catalog
from .config import BackendKind, Settings
from .events import EventBus
from .guardians import Guardians
from .guardians.activity import ActivityTracker
from .guardians.budget import BudgetGuard
from .guardians.idle import IdleWatchdog
from .guardians.monitors import BalanceMonitor, HeartbeatMonitor
from .proxy.security import get_or_create_api_key, rotate_api_key
from .proxy.wake import WakeController
from .runtime.manager import RetryPolicy, RuntimeManager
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
    try:
        from .backends.colab import ColabBackend  # imported lazily: it pulls in fastcolab and asyncssh
    except ImportError:
        # A missing dependency (fastcolab, asyncssh) in a broken install: run on the simulated GPU
        # rather than fail at launch (under pythonw a crash here would be invisible). The header says so.
        log.exception("The Colab backend couldn't load; using a simulated GPU. Reinstall with run_windows.bat.")
        return FakeBackend(preinstalled_models=(settings.default_model,), token_delay=0.02, delay=1.0)
    return ColabBackend(settings)


def adc_stamp() -> tuple[int, int] | None:
    """When and how big Google's sign-in file is (None if absent): changes whenever gcloud rewrites it."""
    try:
        st = adc_path().stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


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
        self.retry_from_settings = True  # tests turn this off to set their own fast policy
        self.metrics: GpuMetrics | None = None
        self.balance: Balance | None = None
        self.last_tok_s: float | None = None
        # protections
        self.activity = activity or ActivityTracker()
        self.idle = IdleWatchdog(self)
        self.budget = BudgetGuard(self)
        self.runtime.on_provisioned = self._session_began
        self.heartbeat = HeartbeatMonitor(self)
        self.balance_monitor = BalanceMonitor(self)
        self.guardians = Guardians(self)
        self.wake = WakeController(self)
        self._api_key: str | None = None
        self._accelerators: list[AcceleratorOption] | None = None
        self._adc_stamp = adc_stamp()  # Google's sign-in file as last seen, to notice a new sign-in
        self.sign_in_generation = 0  # counts the sign-in changes noticed
        self._start_task: asyncio.Task[None] | None = None
        self.proxy_url: str | None = None  # set once the local API is listening
        self.proxy_note: str | None = None  # e.g. "port 11434 was taken"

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
        variant = self.gpu_variant() if h else None
        return Snapshot(self.runtime.state, self.runtime.sm.detail,
                        accelerator=h.accelerator if h else None, gpu_name=h.gpu_name if h else None,
                        model=self.runtime.model, session_started=h.created_at if h else None,
                        metrics=self.metrics, balance=self.balance, last_tok_s=self.last_tok_s,
                        extra={"session_units": used, "session_units_estimated": estimated,
                               "in_flight": self.activity.in_flight, "idle_seconds": self.activity.idle_seconds(),
                               "simulated": isinstance(self.backend, FakeBackend),
                               "gpu_grade": variant.grade_label if variant else ""})

    async def accelerator_options(self, refresh: bool = False) -> list[AcceleratorOption]:
        """GPU types the account can use (cached; refresh after signing in)."""
        if self._accelerators is None or refresh:
            try:
                self._accelerators = await self.backend.accelerators()
            except BackendError as exc:
                log.warning("Could not list accelerators: %s", exc)
                return []
        return self._accelerators

    def sign_in_changed(self) -> None:
        """Drop cached Google credentials and the GPU list, so the next call uses the new sign-in
        (or reports the sign-out) without restarting the app."""
        forget = getattr(self.backend, "forget_sign_in", None)
        if forget is not None:
            forget()
        self._accelerators = None
        self.balance_monitor.auth_warned = False  # warn again if the new sign-in fails too

    async def refresh_sign_in(self) -> bool:
        """Notice a new Google sign-in or sign-out, from the Setup tab or from gcloud in a terminal.

        Compares Google's sign-in file with the one last seen. When it changed: forget the cached
        sign-in, clear a "Signed out" status left from before, and read the balance again. Returns
        True if it changed (the caller then reloads the GPU list).
        """
        stamp = adc_stamp()
        if stamp == self._adc_stamp:
            return False
        self._adc_stamp = stamp
        self.sign_in_generation += 1  # each dashboard tab compares it with the one it last saw
        log.info("Google sign-in %s; reloading GPUs and balance", "changed" if stamp else "removed")
        self.sign_in_changed()
        if stamp is not None:
            self.runtime.clear_auth_expired("Signed in")
        try:
            await self.balance_monitor.tick()
        except Exception as exc:
            log.debug("Balance after sign-in: %s", exc)
        return True

    def gpu_variant(self, accelerator: str | None = None) -> GpuVariant | None:
        """The card to plan for: the one running now, else the chosen (or first preferred) tier."""
        h = self.runtime.handle
        if h is not None and (tier := self.catalog.gpu(h.accelerator)):
            return tier.variant_for(h.gpu_name)
        choice = (accelerator or self.settings.accelerator).upper()
        if choice == "AUTO":
            choice = next((a for a in self.settings.auto_preference if self.catalog.gpu(a)), "L4")
        tier = self.catalog.gpu(choice)
        return tier.smallest if tier else None

    # ------------------------------------------------------------ actions
    def update_settings(self, **changes: Any) -> Settings:
        """Validate, apply in place (everyone holds this same object) and save."""
        merged = Settings.model_validate({**self.settings.model_dump(), **changes})
        for key in changes:
            setattr(self.settings, key, getattr(merged, key))
        self.settings.keep(*changes)
        self.settings.save()
        self.bus.publish("settings", changed=sorted(changes))
        return self.settings

    async def pull_model(self, tag: str, num_ctx: int | None = None) -> AsyncIterator[dict[str, Any]]:
        """Download ``tag`` onto the running GPU and load it with ``num_ctx``, yielding Ollama's progress."""
        with self.activity.active():
            async for progress in self.runtime.pull(tag, num_ctx=num_ctx):
                self.activity.touch()
                yield progress

    async def start(self) -> None:
        """App start-up: background protections, and the first balance read."""
        try:
            self.store.prune_requests()  # the request log keeps the latest 10,000 calls
        except Exception as exc:
            log.warning("Couldn't trim the request log: %s", exc)
        self.guardians.start()

    async def start_runtime(self, accelerator: str | None = None, model: str | None = None,
                            num_ctx: int | None = None) -> None:
        if self.runtime.handle is None:
            if reason := self.budget.start_refusal(self.balance):
                raise BudgetRefused(reason)
        self.activity.touch()  # a fresh runtime gets a full idle period
        if self.retry_from_settings:
            self.runtime.retry = RetryPolicy.for_minutes(self.settings.queue_wait_minutes)
        skip, why = self.over_rate_limit()
        try:
            await self.runtime.start(accelerator or self.settings.accelerator,
                                     model=model or self.settings.default_model, num_ctx=num_ctx,
                                     preference=self.settings.auto_preference, skip=skip, skip_reason=why)
        finally:
            if self.runtime.handle is not None:
                self._session_began(self.runtime.handle)
            self.activity.touch()

    def _session_began(self, h: RuntimeHandle) -> None:
        """Start the budget's session clock (once), as soon as the GPU is ours, so the session cap
        also covers a long download and warm-up."""
        if self.budget.started_at is None:
            self.budget.on_started(h.runtime_id, h.accelerator, h.gpu_name, at=h.created_at or None)

    def over_rate_limit(self) -> tuple[set[str], str]:
        """GPU types Auto leaves out for costing more than the user's hourly limit, and what to say if
        that leaves none. Rates are the catalog's (Colab only reports the rate of a running machine)."""
        cap = self.settings.auto_max_units_per_hour
        if not cap:
            return set(), ""
        skip = {t.accelerator for t in self.catalog.gpus.values() if t.units_per_hour > cap}
        return skip, (f"Every GPU this account can use costs more than your Auto limit of {cap:g} units an "
                      "hour. Raise the limit in Setup, or pick a GPU yourself.")

    def launch_start(self, accelerator: str | None = None, model: str | None = None,
                     num_ctx: int | None = None) -> None:
        """Start in the background (the dashboard follows progress in the status bar).

        Budget refusals are raised here, at once, so the button can say why.
        """
        if self.runtime.handle is not None or self.runtime.state.is_busy:
            return
        if reason := self.budget.start_refusal(self.balance):
            raise BudgetRefused(reason)
        if self._start_task is not None and not self._start_task.done():
            return

        async def run() -> None:
            try:
                await self.start_runtime(accelerator, model, num_ctx)
            except BackendError as exc:
                log.warning("Start failed: %s", exc)
                self.bus.publish("toast", level="warning", text=f"The GPU didn't start: {exc}")
            except Exception:
                log.exception("Start failed")

        self._start_task = asyncio.get_running_loop().create_task(run(), name="ui-start")

    async def stop_runtime(self, reason: str = "user") -> None:
        await self.runtime.stop(reason)
        if self.runtime.handle is None:  # released, or a start cancelled before it got a GPU
            if self.budget.started_at is not None:
                self.budget.on_ended(reason)
            self.metrics = None

    async def aclose(self) -> None:
        """Shutdown path: release the GPU first (it's the thing that costs money), then the rest."""
        try:
            if self._start_task is not None and not self._start_task.done():
                self.runtime.cancel_start()
                self._start_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._start_task
            await self.wake.aclose()
            await self.guardians.stop()
            if self.runtime.handle is not None:
                try:
                    await self.stop_runtime("app exit")
                except BackendError as exc:
                    # Keep shutting down: the runtime ID stays on disk (released at next start) and the
                    # VM's dead-man's switch stops it within minutes.
                    log.error("Couldn't release the GPU at exit: %s", exc)
        finally:
            await self.backend.aclose()
            self.store.close()

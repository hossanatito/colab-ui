"""Heartbeat + GPU telemetry, and the compute-unit balance poller."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..backends.base import AuthExpired, Balance, RuntimeGone

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)


class HeartbeatMonitor:
    """Every tick: tell the VM we're alive (resets its dead-man's switch) and read VRAM/RAM.

    A heartbeat that finds the VM gone means Colab reclaimed it (24 h cap,
    capacity) or it was deleted elsewhere: the runtime is marked RECLAIMED.
    """

    FAILURES_BEFORE_WARNING = 3

    def __init__(self, ctrl: AppController, clock: Callable[[], float] = time.time):
        self.ctrl = ctrl
        self.clock = clock
        self.failures = 0
        self.last_ok: float | None = None  # when the VM last heard from us (resets its dead-man's switch)
        self.last_error: str | None = None
        self._runtime_id: str | None = None

    async def tick(self) -> None:
        rt = self.ctrl.runtime
        if rt.handle is None or not rt.state.has_runtime:
            self.failures = 0
            return
        if rt.handle.runtime_id != self._runtime_id:  # a new machine: nothing heard from it yet
            self._runtime_id, self.last_ok, self.last_error = rt.handle.runtime_id, None, None
        try:
            metrics = await self.ctrl.backend.heartbeat(rt.handle)
        except RuntimeGone as exc:
            log.warning("Heartbeat: runtime is gone (%s)", exc)
            self.ctrl.budget.on_ended("reclaimed")
            rt.mark_reclaimed(f"The GPU runtime disappeared ({exc}). Colab may have reclaimed it.")
            self.ctrl.bus.publish("toast", level="warning", text="Colab took the GPU back. Start it again when ready.")
            return
        except Exception as exc:
            self.failures += 1
            self.last_error = str(exc) or type(exc).__name__
            log.warning("Heartbeat failed (%d in a row): %s", self.failures, exc)
            if self.failures == self.FAILURES_BEFORE_WARNING:
                self.ctrl.bus.publish("toast", level="warning",
                                      text="Can't reach the GPU runtime. If this continues, the runtime will shut "
                                           f"itself down after {self.ctrl.settings.deadman_minutes} minutes.")
            return
        self.failures = 0
        self.last_ok, self.last_error = self.clock(), None
        self.ctrl.metrics = metrics
        self.ctrl.bus.publish("metrics", vram_used_gb=metrics.vram_used_gb, vram_total_gb=metrics.vram_total_gb)


class BalanceMonitor:
    """Reads the live compute-unit balance and burn rate; falls back to an estimate."""

    def __init__(self, ctrl: AppController):
        self.ctrl = ctrl
        self.auth_warned = False

    async def tick(self) -> None:
        try:
            bal = await self.ctrl.backend.balance()
        except AuthExpired as exc:
            if not self.auth_warned:
                self.auth_warned = True
                log.warning("Balance check: signed out (%s)", exc)
                self.ctrl.bus.publish("auth.expired", detail=str(exc))
            bal = Balance(None, None, estimated=True)
        except Exception as exc:
            log.debug("Balance unavailable: %s", exc)
            bal = Balance(None, None, estimated=True)
        if bal.units is None and self.ctrl.runtime.handle is not None:
            bal = Balance(None, self.ctrl.budget.hourly_rate(), estimated=True)
        elif bal.units is not None:
            self.auth_warned = False
        self.ctrl.balance = bal
        self.ctrl.bus.publish("balance", units=bal.units, burn_per_hour=bal.burn_per_hour, estimated=bal.estimated)

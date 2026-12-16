"""Compute-unit protection: refuse to start below a balance floor, stop at a per-session cap.

Session usage comes from the live balance when Colab reports it (balance at
start minus balance now), otherwise from elapsed time x the hourly rate.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..backends.base import Balance

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)
WARN_FRACTION = 0.9


class BudgetGuard:
    def __init__(self, ctrl: AppController, clock: Callable[[], float] = time.time):
        self.ctrl = ctrl
        self.clock = clock
        self.started_at: float | None = None
        self.start_balance: float | None = None
        self.accelerator: str | None = None
        self.session_id: int | None = None
        self._warned = False

    # ------------------------------------------------------------ session bookkeeping
    def on_started(self, runtime_id: str, accelerator: str, gpu_name: str, *, at: float | None = None) -> None:
        bal = self.ctrl.balance
        self.started_at = at or self.clock()
        self.start_balance = bal.units if bal and not bal.estimated else None
        self.accelerator = accelerator
        self._warned = False
        self.session_id = self.ctrl.store.start_session(runtime_id, self.ctrl.backend.name, accelerator, gpu_name,
                                                        at=self.started_at)

    def on_ended(self, reason: str) -> None:
        if self.started_at is None:
            return
        units, estimated = self.session_units()
        if self.session_id is not None:
            self.ctrl.store.end_session(self.session_id, reason, units, estimated, at=self.clock())
        log.info("GPU session ended (%s): %.2f units%s", reason, units, " (estimated)" if estimated else "")
        self.started_at = self.start_balance = self.accelerator = self.session_id = None

    def hourly_rate(self) -> float:
        bal = self.ctrl.balance
        if bal and bal.burn_per_hour:
            return bal.burn_per_hour
        tier = self.ctrl.catalog.gpu(self.accelerator) if self.accelerator else None
        return tier.units_per_hour if tier else 0.0

    def session_units(self) -> tuple[float, bool]:
        """(units used this session, whether that's an estimate)."""
        if self.started_at is None:
            return 0.0, True
        bal = self.ctrl.balance
        if self.start_balance is not None and bal and bal.units is not None and not bal.estimated:
            return max(0.0, self.start_balance - bal.units), False
        hours = (self.clock() - self.started_at) / 3600
        return hours * self.hourly_rate(), True

    # ------------------------------------------------------------ rules
    def start_refusal(self, balance: Balance | None) -> str | None:
        """Why a start should be refused, or None if it's fine."""
        floor = self.ctrl.settings.min_balance_units
        if balance and balance.units is not None and not balance.estimated and balance.units < floor:
            return (f"Your Colab balance is {balance.units:.1f} units, below your minimum of {floor:g}. "
                    "Lower the minimum in Settings to start anyway.")
        return None

    async def tick(self) -> None:
        cap = self.ctrl.settings.session_unit_cap
        if not cap or self.started_at is None or self.ctrl.runtime.handle is None:
            return
        used, estimated = self.session_units()
        if used >= cap:
            self.ctrl.bus.publish("budget.stop", used=used, cap=cap, estimated=estimated)
            self.ctrl.bus.publish("toast", level="warning",
                                  text=f"Stopped the GPU: this session used {used:.1f} of your {cap:g}-unit cap.")
            await self.ctrl.stop_runtime("session unit cap")
        elif used >= cap * WARN_FRACTION and not self._warned:
            self._warned = True
            self.ctrl.bus.publish("budget.warning", used=used, cap=cap, estimated=estimated)

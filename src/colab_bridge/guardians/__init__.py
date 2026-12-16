"""Background protections that run while the app is open.

| Guardian | Every | Does |
|---|---|---|
| HeartbeatMonitor | 15 s | keeps the VM's dead-man's switch fed; reads VRAM; spots reclaimed runtimes |
| IdleWatchdog | 5 s | warns, then releases the GPU after the idle timeout |
| BudgetGuard | 30 s | stops the GPU at the per-session unit cap |
| BalanceMonitor | 60 s | live balance and burn rate for the header bar |
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)

INTERVALS = {"heartbeat": 15.0, "idle": 5.0, "budget": 30.0, "balance": 60.0}


class Guardians:
    def __init__(self, ctrl: AppController, intervals: dict[str, float] | None = None):
        self.ctrl = ctrl
        self.intervals = {**INTERVALS, **(intervals or {})}
        self._tasks: list[asyncio.Task[None]] = []

    def start(self) -> None:
        if self._tasks:
            return
        jobs: dict[str, Callable[[], Awaitable[None]]] = {
            "heartbeat": self.ctrl.heartbeat.tick,
            "idle": self.ctrl.idle.tick,
            "budget": self.ctrl.budget.tick,
            "balance": self.ctrl.balance_monitor.tick,
        }
        for name, fn in jobs.items():
            self._tasks.append(asyncio.create_task(self._loop(name, fn), name=f"guardian:{name}"))

    async def _loop(self, name: str, fn: Callable[[], Awaitable[None]]) -> None:
        while True:
            try:
                await fn()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Guardian %s failed; will retry", name)
            await asyncio.sleep(self.intervals[name])

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
        self._tasks = []

"""Idle auto-shutdown (PRD FR-3.2).

No inference or pull for ``idle_timeout_minutes`` -> warn 60 s ahead, then
release the GPU. Never fires while a request is still streaming.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from ..runtime.state import RuntimeState

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)
WARNING_SECONDS = 60


class IdleWatchdog:
    def __init__(self, ctrl: AppController):
        self.ctrl = ctrl
        self.warned = False
        self.last_stop: float | None = None  # wall-clock time of the last idle shutdown

    def seconds_since_stop(self) -> float | None:
        return None if self.last_stop is None else time.time() - self.last_stop

    async def tick(self) -> None:
        timeout = self.ctrl.settings.idle_timeout_minutes * 60
        if timeout <= 0 or self.ctrl.runtime.state != RuntimeState.READY:
            self.warned = False
            return
        idle = self.ctrl.activity.idle_seconds()
        if idle >= timeout:
            log.info("Idle for %.0f s (limit %d s): releasing the GPU", idle, timeout)
            self.warned = False
            self.last_stop = time.time()
            self.ctrl.bus.publish("idle.stop", idle_seconds=idle)
            self.ctrl.bus.publish("toast", level="info",
                                  text=f"Stopped the GPU after {timeout // 60} minutes without use.")
            await self.ctrl.stop_runtime("idle")
        elif idle >= timeout - WARNING_SECONDS:
            if not self.warned:
                self.warned = True
                self.ctrl.bus.publish("idle.warning", seconds_left=max(0, round(timeout - idle)))
        elif self.warned:
            self.warned = False
            self.ctrl.bus.publish("idle.cancelled")

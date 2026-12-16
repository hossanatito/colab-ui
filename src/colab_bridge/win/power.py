"""What to do when Windows sleeps, wakes, logs off or shuts down (decision D6).

Platform-independent so it can be tested anywhere; :mod:`.lifecycle` calls
these from the Windows message thread.

* **Sleep:** release the GPU (if "stop on sleep" is on). Windows allows only
  ~2 s before sleeping, often with the network already gone, so the release
  may not finish. Then it is retried on wake, and the VM's own 10-minute
  dead-man's switch is the backstop while the PC sleeps.
* **Shutdown / log off:** release the GPU before Windows ends the process.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from ..backends.base import BackendError

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)

RESUME_RETRIES = 6
RESUME_DELAY_S = 5.0  # the network often needs a few seconds after wake


class PowerPolicy:
    def __init__(self, ctrl: AppController, *, resume_delay_s: float = RESUME_DELAY_S):
        self.ctrl = ctrl
        self.resume_delay_s = resume_delay_s
        self.release_pending = False  # a sleep-time release that may not have finished

    async def on_suspend(self) -> None:
        if not self.ctrl.settings.stop_on_sleep:
            log.info("PC is going to sleep; keeping the GPU (stop on sleep is off)")
            return
        if self.ctrl.runtime.handle is None and not self.ctrl.runtime.state.is_busy:
            return
        log.info("PC is going to sleep: releasing the GPU")
        self.release_pending = True
        self.ctrl.runtime.cancel_start()
        try:
            await self.ctrl.stop_runtime("pc sleep")
            self.release_pending = False
        except (BackendError, OSError) as exc:
            log.warning("Release before sleep didn't finish (%s); will retry on wake", exc)

    async def on_resume(self) -> None:
        if not self.release_pending:
            return
        for attempt in range(1, RESUME_RETRIES + 1):
            if self.ctrl.runtime.handle is None:
                self.release_pending = False
                return
            try:
                await self.ctrl.stop_runtime("pc sleep (after wake)")
                self.release_pending = False
                self.ctrl.bus.publish("toast", level="info", text="Released the GPU left running while the PC slept.")
                return
            except (BackendError, OSError) as exc:
                log.warning("Release after wake failed (attempt %d): %s", attempt, exc)
                await asyncio.sleep(self.resume_delay_s)
        self.ctrl.bus.publish("toast", level="warning",
                              text="Couldn't release the GPU after wake. It will shut itself down within "
                                   f"{self.ctrl.settings.deadman_minutes} minutes; check the dashboard.")

    async def on_session_end(self, reason: str = "windows shutdown") -> None:
        """Log off / shutdown / restart: release now; the process is about to end."""
        self.ctrl.runtime.cancel_start()
        if self.ctrl.runtime.handle is None:
            return
        log.info("Windows is ending the session (%s): releasing the GPU", reason)
        try:
            await self.ctrl.stop_runtime(reason)
        except (BackendError, OSError) as exc:
            log.error("Release at %s failed: %s (the VM's dead-man's switch will stop it)", reason, exc)

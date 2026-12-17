"""Wake-on-request (plan §3.3): an inference call while the GPU is off starts it.

Rules, in order:

1. The "auto-start on request" setting must be on (UI requests ignore it: the
   user is clearly asking).
2. Signed-out (AUTH_EXPIRED) never auto-starts: that needs the user.
3. Within ``wake_cooldown_minutes`` of an idle shutdown, API requests don't
   wake the GPU again (stops a polling client from undoing the idle timer).
4. The budget guard's balance floor applies.

Concurrent requests share one start.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..backends.base import BackendError
from ..runtime.state import RuntimeState as S

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)

STARTING = frozenset({S.QUEUED, S.PROVISIONING, S.INSTALLING, S.PULLING})


class WakeRefused(Exception):
    """The GPU is off and won't be started for this request."""

    def __init__(self, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class WakeFailed(Exception):
    """We tried to start the GPU and it didn't come up."""


class WakeController:
    def __init__(self, ctrl: AppController):
        self.ctrl = ctrl
        self._task: asyncio.Task[None] | None = None
        self._changed = asyncio.Event()
        ctrl.runtime.sm.subscribe(lambda _change: self._changed.set())

    def check(self, client: str, *, from_ui: bool = False) -> None:
        """Raise :class:`WakeRefused` if a start for this request isn't allowed."""
        s = self.ctrl.settings
        state = self.ctrl.runtime.state
        if state is S.AUTH_EXPIRED:
            raise WakeRefused("Signed out of Google. Open the dashboard and sign in again.")
        if not from_ui and not s.auto_start_on_request:
            raise WakeRefused("The GPU is off and auto-start on request is turned off. "
                              "Start the GPU from the dashboard.")
        since = self.ctrl.idle.seconds_since_stop()
        cooldown = s.wake_cooldown_minutes * 60
        if not from_ui and since is not None and since < cooldown:
            wait = int(cooldown - since) + 1
            raise WakeRefused(f"The GPU was stopped for being idle {int(since)} s ago. It won't restart on its "
                              f"own for another {wait} s; start it from the dashboard to override.", wait)
        if reason := self.ctrl.budget.start_refusal(self.ctrl.balance):
            raise WakeRefused(reason)

    @property
    def starting(self) -> bool:
        return self.ctrl.runtime.state in STARTING or (self._task is not None and not self._task.done())

    def begin(self, client: str, *, model: str | None = None, from_ui: bool = False,
              num_ctx: int | None = None) -> None:
        """Start the GPU if it's off (after :meth:`check`). Returns at once."""
        if self.ctrl.runtime.ready or self.starting:
            return
        self.check(client, from_ui=from_ui)
        log.info("Waking the GPU for a request from %s", client)
        self.ctrl.bus.publish("wake", client=client, model=model)
        text = ("Starting the GPU (usually 2-4 minutes)..." if from_ui
                else f"GPU starting because {client} sent a request")
        self.ctrl.bus.publish("toast", level="info", text=text)
        self._task = asyncio.create_task(self._start(model, num_ctx), name="wake-start")
        self._task.add_done_callback(lambda _t: self._changed.set())

    async def _start(self, model: str | None, num_ctx: int | None = None) -> None:
        try:
            await self.ctrl.start_runtime(model=model, num_ctx=num_ctx)
        except (BackendError, asyncio.CancelledError) as exc:
            log.warning("Wake start failed: %s", exc)
        except Exception:
            log.exception("Wake start failed")

    async def ensure_ready(self, client: str, *, model: str | None = None, from_ui: bool = False,
                           wait_s: float | None = None, num_ctx: int | None = None) -> None:
        """Return once the GPU is READY, starting it if allowed.

        Raises :class:`WakeRefused`, :class:`WakeFailed`, or ``TimeoutError`` after ``wait_s``.
        """
        if self.ctrl.runtime.ready:
            return
        if self.ctrl.runtime.state is S.STOPPING:  # let the release finish, then start fresh
            await self._wait(lambda: self.ctrl.runtime.state is not S.STOPPING, wait_s)
        self.begin(client, model=model, from_ui=from_ui, num_ctx=num_ctx)
        await self._wait(lambda: self.ctrl.runtime.ready or not self.starting, wait_s)
        if not self.ctrl.runtime.ready:
            raise WakeFailed(self.ctrl.runtime.sm.detail or f"GPU didn't start ({self.ctrl.runtime.state})")

    async def _wait(self, done: Callable[[], bool], wait_s: float | None) -> None:
        async with asyncio.timeout(wait_s):
            while True:
                self._changed.clear()
                if done():
                    return
                await self._changed.wait()

    async def aclose(self) -> None:
        if self._task is not None and not self._task.done():
            self.ctrl.runtime.cancel_start()
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

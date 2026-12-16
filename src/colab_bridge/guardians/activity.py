"""What counts as "someone is using the GPU" (feeds the idle watchdog).

Inference requests and model pulls count, from both the dashboard and the
local API. Listing models or checking the version doesn't. A request that is
still streaming counts as activity for its whole duration, so a long
generation can never be cut off by the idle timer.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator

Clock = Callable[[], float]


class ActivityTracker:
    def __init__(self, clock: Clock = time.monotonic):
        self._clock = clock
        self.in_flight = 0
        self.last_activity = clock()

    def touch(self) -> None:
        self.last_activity = self._clock()

    def begin(self) -> None:
        self.in_flight += 1
        self.touch()

    def end(self) -> None:
        self.in_flight = max(0, self.in_flight - 1)
        self.touch()

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        self.begin()
        try:
            yield
        finally:
            self.end()

    def idle_seconds(self) -> float:
        """0 while anything is in flight, otherwise seconds since the last activity ended."""
        if self.in_flight:
            return 0.0
        return max(0.0, self._clock() - self.last_activity)

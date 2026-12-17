"""Runtime lifecycle state machine.

The header bar, tray icon, proxy and watchdogs all read this one source of
truth. Every transition is validated so a bug can't, say, jump from
DISCONNECTED to READY and leave the UI claiming a GPU that doesn't exist.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

log = logging.getLogger(__name__)


class RuntimeState(StrEnum):
    DISCONNECTED = "Disconnected"
    QUEUED = "Queued"  # the GPU tier is full; retrying with backoff
    PROVISIONING = "Provisioning"
    INSTALLING = "Installing Ollama"
    PULLING = "Pulling Model"
    READY = "Ready"
    STOPPING = "Stopping"
    ERROR = "Error"
    RECLAIMED = "Reclaimed"  # Colab took the VM back (24 h cap, capacity, idle)
    AUTH_EXPIRED = "Auth expired"

    @property
    def has_runtime(self) -> bool:
        """True when a VM may exist and is therefore burning compute units."""
        return self in _BILLABLE

    @property
    def is_busy(self) -> bool:
        """True while a start/stop is in progress (buttons should be disabled)."""
        return self in {RuntimeState.QUEUED, RuntimeState.PROVISIONING, RuntimeState.INSTALLING,
                        RuntimeState.STOPPING}


S = RuntimeState
_BILLABLE = frozenset({S.PROVISIONING, S.INSTALLING, S.PULLING, S.READY, S.STOPPING})

TRANSITIONS: dict[RuntimeState, frozenset[RuntimeState]] = {
    S.DISCONNECTED: frozenset({S.PROVISIONING, S.QUEUED, S.AUTH_EXPIRED, S.ERROR}),
    S.QUEUED: frozenset({S.PROVISIONING, S.DISCONNECTED, S.ERROR, S.AUTH_EXPIRED}),
    S.PROVISIONING: frozenset({S.INSTALLING, S.QUEUED, S.ERROR, S.STOPPING, S.AUTH_EXPIRED}),
    S.INSTALLING: frozenset({S.PULLING, S.READY, S.ERROR, S.STOPPING, S.RECLAIMED, S.AUTH_EXPIRED}),
    S.PULLING: frozenset({S.READY, S.ERROR, S.STOPPING, S.RECLAIMED, S.AUTH_EXPIRED}),
    S.READY: frozenset({S.PULLING, S.STOPPING, S.RECLAIMED, S.ERROR, S.AUTH_EXPIRED}),
    S.STOPPING: frozenset({S.DISCONNECTED, S.ERROR}),
    # ERROR may still have a VM attached, so STOPPING is allowed to release it.
    S.ERROR: frozenset({S.DISCONNECTED, S.STOPPING, S.PROVISIONING, S.QUEUED, S.AUTH_EXPIRED}),
    S.RECLAIMED: frozenset({S.DISCONNECTED, S.PROVISIONING, S.QUEUED, S.ERROR, S.AUTH_EXPIRED}),
    S.AUTH_EXPIRED: frozenset({S.DISCONNECTED, S.STOPPING, S.PROVISIONING, S.QUEUED, S.ERROR}),
}


class InvalidTransition(RuntimeError):
    pass


@dataclass(frozen=True)
class StateChange:
    old: RuntimeState
    new: RuntimeState
    detail: str
    at: float


Listener = Callable[[StateChange], None]


@dataclass
class StateMachine:
    state: RuntimeState = RuntimeState.DISCONNECTED
    detail: str = ""
    changed_at: float = field(default_factory=time.time)
    _listeners: list[Listener] = field(default_factory=list, repr=False)

    def can(self, new: RuntimeState) -> bool:
        return new == self.state or new in TRANSITIONS[self.state]

    def to(self, new: RuntimeState, detail: str = "") -> StateChange:
        """Move to ``new``. Re-entering the same state just updates the detail text."""
        if not self.can(new):
            raise InvalidTransition(f"{self.state} -> {new} is not allowed")
        change = StateChange(self.state, new, detail, time.time())
        if new != self.state:
            log.info("Runtime state: %s -> %s %s", self.state, new, f"({detail})" if detail else "")
            self.changed_at = change.at
        self.state, self.detail = new, detail
        for listener in list(self._listeners):
            try:
                listener(change)
            except Exception:  # a broken listener must never wedge the state machine
                log.exception("State listener failed")
        return change

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener)

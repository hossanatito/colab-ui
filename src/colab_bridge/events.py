"""A tiny in-process async event bus.

Background services (watchdogs, telemetry, proxy) publish; the UI and tray
subscribe. Each subscriber gets its own bounded queue so a slow consumer
drops old events instead of blocking producers.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    topic: str  # e.g. "state", "idle.warning", "budget.stop", "proxy.request", "toast"
    data: dict[str, Any] = field(default_factory=dict)
    at: float = field(default_factory=time.time)


class EventBus:
    def __init__(self, maxsize: int = 256):
        self._subs: list[tuple[frozenset[str] | None, asyncio.Queue[Event]]] = []
        self._maxsize = maxsize

    def publish(self, topic: str, **data: Any) -> Event:
        """Non-blocking; safe to call from sync code running on the event loop thread."""
        event = Event(topic, data)
        for topics, queue in list(self._subs):
            if topics is not None and topic not in topics:
                continue
            if queue.full():
                try:
                    queue.get_nowait()  # drop the oldest
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(event)
        return event

    def subscribe(self, *topics: str) -> Subscription:
        queue: asyncio.Queue[Event] = asyncio.Queue(self._maxsize)
        entry = (frozenset(topics) if topics else None, queue)
        self._subs.append(entry)
        return Subscription(self, entry)

    def _remove(self, entry: tuple[frozenset[str] | None, asyncio.Queue[Event]]) -> None:
        if entry in self._subs:
            self._subs.remove(entry)


class Subscription:
    def __init__(self, bus: EventBus, entry: tuple[frozenset[str] | None, asyncio.Queue[Event]]):
        self._bus, self._entry = bus, entry

    @property
    def queue(self) -> asyncio.Queue[Event]:
        return self._entry[1]

    async def get(self) -> Event:
        return await self.queue.get()

    def drain(self) -> list[Event]:
        out = []
        while not self.queue.empty():
            out.append(self.queue.get_nowait())
        return out

    def close(self) -> None:
        self._bus._remove(self._entry)

    async def __aiter__(self) -> AsyncIterator[Event]:
        while True:
            yield await self.queue.get()

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

"""The Health page: is each part of the chain from this PC to Ollama on the GPU working?

One row per part: the GPU machine, Ollama on it, the connection to it, the heartbeat, the VM's dead-man's
switch, the idle shutdown, the local API and the Google sign-in. Pure reads of controller state, apart from
asking Ollama its version once per machine.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import httpx

from .backends.base import BackendError
from .backends.fake import FakeBackend

if TYPE_CHECKING:
    from .controller import AppController

log = logging.getLogger(__name__)

Level = Literal["ok", "warn", "bad", "off"]


@dataclass(frozen=True)
class Check:
    name: str
    level: Level
    value: str
    note: str = ""


def ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s ago"
    m, s = divmod(seconds, 60)
    return f"{m} min {s:02d} s ago" if m < 60 else f"{m // 60} h {m % 60:02d} min ago"


def countdown(seconds: float) -> str:
    m, s = divmod(max(0, int(seconds)), 60)
    return f"{m}:{s:02d}"


async def ollama_version(ctrl: AppController) -> str | None:
    """Ollama's version on the running machine, asked once and kept with the machine."""
    h = ctrl.runtime.handle
    if h is None:
        return None
    if v := h.extra.get("ollama_version"):
        return str(v)
    if not ctrl.runtime.ready:
        return None
    try:
        async with ctrl.runtime.client(timeout=3) as c:
            r = await c.get("/api/version")
            r.raise_for_status()
            v = r.json().get("version")
    except (httpx.HTTPError, BackendError, ValueError) as exc:
        log.debug("Ollama version: %s", exc)
        return None
    if v:
        h.extra["ollama_version"] = v
    return v


async def collect(ctrl: AppController, now: float | None = None) -> list[Check]:
    now = time.time() if now is None else now
    rt, s, hb = ctrl.runtime, ctrl.settings, ctrl.heartbeat
    h = rt.handle
    remote = ctrl.backend.name == "colab"
    sim = isinstance(ctrl.backend, FakeBackend)
    checks: list[Check] = []

    # --- the machine
    if h is None:
        busy = rt.state.is_busy
        checks.append(Check("GPU machine", "warn" if busy else "off", rt.sm.detail or str(rt.state),
                            "Starting" if busy else "No machine is held, so no units are being spent."))
    else:
        up = countdown(now - h.created_at) if h.created_at else "?"
        level: Level = "ok" if rt.ready else ("bad" if rt.state.name == "ERROR" else "warn")
        checks.append(Check("GPU machine", level, f"{h.gpu_name or h.accelerator} · up {up}",
                            f"Runtime {h.runtime_id}" + (" (simulated)" if sim else "")))

    # --- Ollama
    version = await ollama_version(ctrl)
    if h is None:
        checks.append(Check("Ollama", "off", "-", "Runs on the GPU machine once it starts."))
    else:
        loaded = ", ".join(ctrl.metrics.loaded_models) if ctrl.metrics and ctrl.metrics.loaded_models else ""
        checks.append(Check("Ollama", "ok" if version and rt.ready else "warn",
                            f"version {version}" if version else "not answering yet",
                            f"Loaded: {loaded}" if loaded else "No model in memory"))

    # --- the connection
    if h is None:
        checks.append(Check("Connection", "off", "-", ""))
    else:
        tunnel = h.extra.get("tunnel")
        if tunnel is not None:
            alive = bool(getattr(tunnel, "alive", False))
            again = getattr(tunnel, "reconnects", 0)
            checks.append(Check("Connection", "ok" if alive else "bad",
                                f"SSH tunnel {'open' if alive else 'down'} on 127.0.0.1:{tunnel.port}",
                                (f"Reopened {again} time{'s' if again != 1 else ''}" if again else "Never dropped")
                                + ("" if alive else "; the next heartbeat reopens it")))
        else:
            checks.append(Check("Connection", "ok", "direct", "Simulated GPU on this PC" if sim
                                else "Ollama on this PC, no tunnel"))

    # --- heartbeat and dead-man's switch
    if h is None:
        checks.append(Check("Heartbeat", "off", "-", "Sent every 15 s while a GPU runs."))
        checks.append(Check("Dead-man's switch", "off", "-",
                            f"The GPU machine deletes itself {s.deadman_minutes} min after the last heartbeat."))
    else:
        last = hb.last_ok
        if last is None:
            checks.append(Check("Heartbeat", "warn", "none yet", hb.last_error or "The first one is due within 15 s."))
        else:
            level = "ok" if not hb.failures else ("warn" if hb.failures < hb.FAILURES_BEFORE_WARNING else "bad")
            note = (f"{hb.failures} failed in a row: {hb.last_error}" if hb.failures else "Every 15 s")
            checks.append(Check("Heartbeat", level, ago(now - last), note))
        if remote or sim:
            fed = max(t for t in (last, h.created_at) if t)  # the machine's switch is armed at start
            left = s.deadman_minutes * 60 - (now - fed)
            level = "ok" if left > s.deadman_minutes * 30 else ("warn" if left > 0 else "bad")
            checks.append(Check("Dead-man's switch", level,
                                f"{countdown(left)} left" if left > 0 else "due now",
                                f"Armed: if this PC goes quiet, the machine deletes itself after "
                                f"{s.deadman_minutes} min. Each heartbeat resets it."))
        else:
            checks.append(Check("Dead-man's switch", "off", "not needed", "Local Ollama costs nothing."))

    # --- idle shutdown
    idle_min = s.idle_timeout_minutes
    if h is None or not idle_min:
        checks.append(Check("Idle shutdown", "off", "off" if not idle_min else "-",
                            f"Stops the GPU after {idle_min} min without requests" if idle_min
                            else "Turned off in Setup"))
    else:
        left = idle_min * 60 - ctrl.activity.idle_seconds()
        busy_now = ctrl.activity.in_flight > 0
        checks.append(Check("Idle shutdown", "ok" if busy_now or left > 60 else "warn",
                            "paused while a request runs" if busy_now else f"in {countdown(left)}",
                            f"After {idle_min} min without requests"))

    # --- local API
    if ctrl.proxy_url:
        checks.append(Check("Local API", "ok", ctrl.proxy_url, ctrl.proxy_note or "Listening on this PC only"))
    else:
        checks.append(Check("Local API", "bad", "not listening", "See the app log on API & Logs."))

    # --- Google
    if remote:
        bal = ctrl.balance
        if ctrl.balance_monitor.auth_warned:
            checks.append(Check("Google sign-in", "bad", "signed out", "Open Setup to sign in again."))
        elif bal and bal.units is not None and not bal.estimated:
            checks.append(Check("Google sign-in", "ok", "signed in", f"Balance {bal.units:.1f} units"))
        else:
            checks.append(Check("Google sign-in", "warn", "not checked yet", "The balance is read every minute."))
    return checks

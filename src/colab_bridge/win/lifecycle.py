"""Hear Windows shutdown, log-off and sleep, and release the GPU first.

A hidden top-level window (message-only windows don't receive these
broadcasts) runs its own message loop on a background thread and forwards:

* ``WM_QUERYENDSESSION`` / ``WM_ENDSESSION`` -> :meth:`PowerPolicy.on_session_end`,
  holding shutdown briefly with the reason "Releasing the Colab GPU";
* ``WM_POWERBROADCAST`` suspend / resume -> ``on_suspend`` / ``on_resume``.

A console control handler does the same when the console window is closed
(the app run from a terminal). Ctrl+C is left to Python.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import sys
import threading
from collections.abc import Callable, Coroutine
from typing import Any

from .. import APP_TITLE
from .power import PowerPolicy

log = logging.getLogger(__name__)

WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
WM_QUERYENDSESSION = 0x0011
WM_ENDSESSION = 0x0016
WM_POWERBROADCAST = 0x0218
PBT_APMSUSPEND = 0x0004
PBT_APMRESUMESUSPEND = 0x0007
PBT_APMRESUMEAUTOMATIC = 0x0012
ENDSESSION_LOGOFF = 0x80000000
CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT = 2, 5, 6

SLEEP_BUDGET_S = 1.8  # Windows gives ~2 s before it suspends
SESSION_END_BUDGET_S = 20.0  # shutdown waits (showing our reason) while we release
CONSOLE_CLOSE_BUDGET_S = 4.5  # closing a console window allows ~5 s
BLOCK_REASON = "Releasing the Colab GPU so it stops using compute units"


class Bridge:
    """Run the app's coroutines from the Windows threads and wait (bounded) for them."""

    def __init__(self, loop: asyncio.AbstractEventLoop, policy: PowerPolicy, on_quit: Callable[[], None]):
        self.loop, self.policy, self.on_quit = loop, policy, on_quit

    def call(self, coro: Coroutine[Any, Any, None], budget_s: float | None) -> None:
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        except RuntimeError:  # loop already closed
            coro.close()
            return
        if budget_s is None:
            return
        try:
            fut.result(timeout=budget_s)
        except TimeoutError:
            log.warning("Still releasing after %.1f s; continuing", budget_s)
        except Exception as exc:
            log.warning("Lifecycle action failed: %s", exc)

    def quit(self) -> None:
        try:
            self.loop.call_soon_threadsafe(self.on_quit)
        except RuntimeError:
            pass


class WindowsLifecycle:
    CLASS_NAME = "GCLabsLifecycle"

    def __init__(self, bridge: Bridge):
        self.bridge = bridge
        self.hwnd: int | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._console_handler: Callable[[int], bool] | None = None
        self.events: list[str] = []  # for diagnostics and tests

    # ------------------------------------------------------------ window thread
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="win-lifecycle", daemon=True)
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("lifecycle window did not start")
        self._install_console_handler()

    def _run(self) -> None:
        import win32api
        import win32gui

        hinst = win32api.GetModuleHandle(None)
        wc = win32gui.WNDCLASS()
        wc.hInstance = hinst
        wc.lpszClassName = self.CLASS_NAME
        wc.lpfnWndProc = self._wndproc
        try:
            atom = win32gui.RegisterClass(wc)
        except win32gui.error:  # already registered in this process (tests)
            atom = self.CLASS_NAME
        # Top-level (parent 0) but never shown: receives session and power broadcasts.
        self.hwnd = win32gui.CreateWindowEx(0, atom, APP_TITLE, 0, 0, 0, 0, 0, 0, 0, hinst, None)
        try:  # also needed for some Modern Standby systems
            ctypes.windll.user32.RegisterSuspendResumeNotification(self.hwnd, 0)  # DEVICE_NOTIFY_WINDOW_HANDLE
        except (AttributeError, OSError):
            pass
        self._ready.set()
        win32gui.PumpMessages()

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        import win32gui

        if msg == WM_POWERBROADCAST:
            if wparam == PBT_APMSUSPEND:
                self.events.append("suspend")
                self.bridge.call(self.bridge.policy.on_suspend(), SLEEP_BUDGET_S)
            elif wparam in (PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND):
                self.events.append("resume")
                self.bridge.call(self.bridge.policy.on_resume(), None)  # don't block the message loop
            return 1
        if msg == WM_QUERYENDSESSION:
            reason = "windows log off" if lparam & ENDSESSION_LOGOFF else "windows shutdown"
            self.events.append("query-end-session")
            _block_reason(hwnd, True)
            try:
                self.bridge.call(self.bridge.policy.on_session_end(reason), SESSION_END_BUDGET_S)
            finally:
                _block_reason(hwnd, False)
            return 1  # allow the shutdown: the GPU is released (or its dead-man's switch will be)
        if msg == WM_ENDSESSION:
            self.events.append(f"end-session:{bool(wparam)}")
            if wparam:
                self.bridge.call(self.bridge.policy.on_session_end("windows shutdown"), 4.0)
                self.bridge.quit()
            return 0
        if msg == WM_CLOSE:
            win32gui.DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            win32gui.PostQuitMessage(0)
            return 0
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    # ------------------------------------------------------------ console window
    def _install_console_handler(self) -> None:
        if not ctypes.windll.kernel32.GetConsoleWindow():
            return  # pythonw: no console
        import win32api

        def handler(ctrl_type: int) -> bool:
            if ctrl_type in (CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT):
                self.events.append(f"console:{ctrl_type}")
                self.bridge.call(self.bridge.policy.on_session_end("console closed"), CONSOLE_CLOSE_BUDGET_S)
                self.bridge.quit()
                return True
            return False  # Ctrl+C / Ctrl+Break: Python's normal handling

        self._console_handler = handler
        win32api.SetConsoleCtrlHandler(handler, True)

    def stop(self) -> None:
        if self._console_handler is not None:
            import win32api

            try:
                win32api.SetConsoleCtrlHandler(self._console_handler, False)
            except Exception:
                pass
            self._console_handler = None
        if self.hwnd:
            import win32gui

            try:
                win32gui.PostMessage(self.hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(5)
        self.hwnd = None


def _block_reason(hwnd: int, on: bool) -> None:
    try:
        user32 = ctypes.windll.user32
        if on:
            user32.ShutdownBlockReasonCreate(hwnd, ctypes.c_wchar_p(BLOCK_REASON))
        else:
            user32.ShutdownBlockReasonDestroy(hwnd)
    except (AttributeError, OSError):
        pass


def start_lifecycle(loop: asyncio.AbstractEventLoop, policy: PowerPolicy,
                    on_quit: Callable[[], None]) -> WindowsLifecycle | None:
    """Start listening on Windows; elsewhere do nothing (Ctrl+C / SIGTERM already release the GPU)."""
    if sys.platform != "win32":
        return None
    try:
        lc = WindowsLifecycle(Bridge(loop, policy, on_quit))
        lc.start()
        return lc
    except Exception:
        log.exception("Couldn't watch for Windows shutdown/sleep; the GPU's dead-man's switch still applies")
        return None

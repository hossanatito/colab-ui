"""Real Windows messages to the hidden lifecycle window (runs on the Windows CI runner)."""

import asyncio
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


class RecordingPolicy:
    def __init__(self):
        self.calls = []

    async def on_suspend(self):
        self.calls.append("suspend")

    async def on_resume(self):
        self.calls.append("resume")

    async def on_session_end(self, reason="windows shutdown"):
        self.calls.append(f"end:{reason}")


async def test_window_forwards_sleep_wake_and_shutdown():
    import win32gui

    from colab_bridge.win import lifecycle as lc

    policy = RecordingPolicy()
    quit_called = asyncio.Event()
    life = lc.start_lifecycle(asyncio.get_running_loop(), policy, quit_called.set)
    assert life is not None and life.hwnd
    try:
        def send(msg, wparam, lparam):
            return asyncio.to_thread(win32gui.SendMessage, life.hwnd, msg, wparam, lparam)

        assert await send(lc.WM_POWERBROADCAST, lc.PBT_APMSUSPEND, 0) == 1
        await send(lc.WM_POWERBROADCAST, lc.PBT_APMRESUMEAUTOMATIC, 0)
        assert await send(lc.WM_QUERYENDSESSION, 0, lc.ENDSESSION_LOGOFF) == 1
        await send(lc.WM_ENDSESSION, 1, 0)
        await asyncio.wait_for(quit_called.wait(), 5)
        await asyncio.sleep(0.1)
        assert policy.calls[:3] == ["suspend", "resume", "end:windows log off"]
        assert "end:windows shutdown" in policy.calls
        assert life.events[:3] == ["suspend", "resume", "query-end-session"]
    finally:
        life.stop()
    assert life.hwnd is None


def test_real_pystray_icon_builds():
    import pystray  # noqa: F401  (installed on Windows)

    from colab_bridge.win.tray import Tray, icon_image

    class Ctrl:  # just enough for the menu
        class settings:
            auto_start_on_request = True

    t = Tray(Ctrl(), None, dashboard_url=None, on_quit=lambda: None)
    menu = t._menu(__import__("pystray"))
    assert len(list(menu.items)) >= 8
    assert icon_image("ok").size == (64, 64)

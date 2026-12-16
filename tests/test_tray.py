import asyncio
import sys
import types

from PIL import Image

from colab_bridge.backends.base import Balance
from colab_bridge.runtime.state import RuntimeState as S
from colab_bridge.win import tray as tray_mod
from colab_bridge.win.tray import (
    COLORS,
    TrayModel,
    icon_image,
    notification_text,
    state_kind,
    write_ico,
)


def test_icon_dot_color_follows_state():
    for kind, rgb in COLORS.items():
        img = icon_image(kind, 64)
        assert img.size == (64, 64)
        assert img.getpixel((int(64 * 0.76), int(64 * 0.76)))[:3] == rgb
    assert state_kind(S.READY) == "ok" and state_kind(S.PROVISIONING) == "busy" and state_kind(S.ERROR) == "bad"


def test_app_icon_has_no_status_dot():
    img = icon_image("bad", 64, status=False)
    assert img.getpixel((int(64 * 0.76), int(64 * 0.76)))[:3] != COLORS["bad"]
    assert img.getpixel((0, 0))[3] == 0 and img.getpixel((32, 4))[3] == 255  # rounded tile


def test_write_ico(tmp_path):
    p = tmp_path / "app.ico"
    write_ico(str(p))
    with Image.open(p) as im:
        assert im.format == "ICO" and (256, 256) in im.info["sizes"]


async def test_model_text_and_actions(make_ctrl):
    ctrl = make_ctrl()
    m = TrayModel(ctrl)
    assert m.status_line() == "GPU off" and m.can_start() and not m.can_stop() and m.kind == "off"
    await ctrl.start_runtime("L4")
    ctrl.balance = Balance(123.4, 3.0, estimated=False)
    assert m.status_line().startswith("Ready · NVIDIA L4 (Standard) · 0 min")
    assert "Balance: 123 units" in m.tooltip() and len(m.tooltip()) <= 127
    assert not m.can_start() and m.can_stop() and m.kind == "ok"


def test_notification_text():
    assert notification_text("toast", {"text": "hi"}) == "hi"
    assert "30 s" in notification_text("idle.warning", {"seconds_left": 30})
    assert "4.5 of your 5-unit cap" in notification_text("budget.warning", {"used": 4.5, "cap": 5.0})
    assert notification_text("budget.stop", {}) is None
    assert "Setup tab" in notification_text("auth.expired", {"detail": "invalid_grant"})


class FakeIcon:
    instances: list["FakeIcon"] = []

    def __init__(self, name, icon, title, menu):
        self.name, self.icon, self.title, self.menu = name, icon, title, menu
        self.notes, self.stopped, self.menu_updates = [], False, 0
        FakeIcon.instances.append(self)

    def run(self):
        pass

    def notify(self, text, title):
        self.notes.append(text)

    def update_menu(self):
        self.menu_updates += 1

    def stop(self):
        self.stopped = True


class FakeItem:
    def __init__(self, text, action, **kw):
        self.text, self.action, self.kw = text, action, kw


class FakeMenu:
    SEPARATOR = object()

    def __init__(self, *items):
        self.items = items


async def test_tray_menu_drives_controller(make_ctrl, monkeypatch):
    monkeypatch.setitem(sys.modules, "pystray", types.SimpleNamespace(Icon=FakeIcon, MenuItem=FakeItem, Menu=FakeMenu))
    monkeypatch.setattr(tray_mod, "WATCH_SECONDS", 0.05)
    ctrl = make_ctrl()
    quit_called = asyncio.Event()
    tray = tray_mod.start_tray(ctrl, asyncio.get_running_loop(), dashboard_url="http://127.0.0.1:7860/",
                               on_quit=quit_called.set)
    icon = FakeIcon.instances[-1]
    items = {i.text if isinstance(i.text, str) else "status": i for i in icon.menu.items if isinstance(i, FakeItem)}
    assert set(items) >= {"Open dashboard", "status", "Start GPU", "Stop && release GPU", "Auto-start on request",
                          "Release GPU && quit"}
    assert items["Open dashboard"].kw["default"] is True
    assert items["Start GPU"].kw["enabled"](None) and not items["Stop && release GPU"].kw["enabled"](None)

    items["Start GPU"].action()  # called from the tray thread in real life
    for _ in range(100):
        await asyncio.sleep(0.05)
        if ctrl.runtime.ready:
            break
    assert ctrl.runtime.ready
    await asyncio.sleep(0.15)
    assert tray._shown_kind == "ok"  # icon switched to green

    items["Auto-start on request"].action()
    await asyncio.sleep(0.05)
    assert ctrl.settings.auto_start_on_request is False
    assert items["Auto-start on request"].kw["checked"](None) is False

    ctrl.bus.publish("idle.warning", seconds_left=42)
    await asyncio.sleep(0.05)
    assert any("42 s" in n for n in icon.notes)

    items["Stop && release GPU"].action()
    for _ in range(50):
        await asyncio.sleep(0.05)
        if ctrl.runtime.handle is None:
            break
    assert ctrl.runtime.handle is None

    items["Release GPU && quit"].action()
    await asyncio.wait_for(quit_called.wait(), 2)
    tray.stop()
    assert icon.stopped


def test_no_tray_without_pystray(monkeypatch):
    monkeypatch.setitem(sys.modules, "pystray", None)  # import fails
    assert tray_mod.start_tray(None, None, dashboard_url=None, on_quit=lambda: None) is None

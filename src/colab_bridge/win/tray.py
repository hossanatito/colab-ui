"""System-tray icon: status at a glance, quick actions, notifications.

The icon's dot shows the GPU state (grey off, amber starting, green ready,
red problem). Menu: Open dashboard · status · Start GPU / Stop & release GPU ·
Auto-start on request · Copy local API address · Release GPU & quit.

:class:`TrayModel` and :func:`icon_image` are plain code (tested anywhere);
:class:`Tray` wires them to ``pystray`` on Windows.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import webbrowser
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

from .. import APP_TITLE
from ..backends.base import BackendError
from ..backends.fake import FakeBackend
from ..runtime.state import RuntimeState as S

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)

COLORS = {"off": (148, 163, 184), "busy": (217, 119, 6), "ok": (22, 163, 74), "bad": (220, 38, 38)}
BRAND = (31, 45, 230)  # cobalt, the dashboard accent
KIND = {S.READY: "ok", S.DISCONNECTED: "off", S.ERROR: "bad", S.RECLAIMED: "bad", S.AUTH_EXPIRED: "bad"}
LABEL = {S.DISCONNECTED: "GPU off", S.QUEUED: "Waiting for a GPU", S.PROVISIONING: "Starting GPU",
         S.INSTALLING: "Installing Ollama", S.PULLING: "Downloading model", S.READY: "Ready",
         S.STOPPING: "Stopping", S.ERROR: "Error", S.RECLAIMED: "Reclaimed by Colab", S.AUTH_EXPIRED: "Signed out"}
WATCH_SECONDS = 2.0


def state_kind(state: S) -> str:
    return KIND.get(state, "busy")


def icon_image(kind: str, size: int = 64) -> Image.Image:
    """Cobalt tile with a white ring and a status dot (the GC-Labs mark)."""
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, s - 1, s - 1), radius=s // 5, fill=BRAND)
    w = max(2, s // 9)
    d.arc((s * 0.18, s * 0.18, s * 0.78, s * 0.78), start=40, end=320, fill=(255, 255, 255), width=w)
    r = s * 0.2
    cx, cy = s * 0.76, s * 0.76
    d.ellipse((cx - r - w / 2, cy - r - w / 2, cx + r + w / 2, cy + r + w / 2), fill=(255, 255, 255))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=COLORS.get(kind, COLORS["off"]))
    return img


def write_ico(path: str) -> None:
    """The app icon for shortcuts (install_shortcut.ps1)."""
    icon_image("ok", 256).save(path, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                                          (128, 128), (256, 256)])


class TrayModel:
    """Everything the tray shows, computed from the controller."""

    def __init__(self, ctrl: AppController):
        self.ctrl = ctrl

    @property
    def kind(self) -> str:
        return state_kind(self.ctrl.runtime.state)

    def status_line(self) -> str:
        snap = self.ctrl.snapshot()
        parts = [LABEL.get(snap.state, str(snap.state))]
        if snap.gpu_name:
            grade = snap.extra.get("gpu_grade")
            parts.append(f"{snap.gpu_name} ({grade})" if grade else snap.gpu_name)
        if snap.session_started:
            used = snap.extra.get("session_units") or 0.0
            est = "~" if snap.extra.get("session_units_estimated") else ""
            mins = int(snap.session_seconds // 60)
            parts.append(f"{mins} min, {est}{used:.1f} units")
        return " · ".join(parts)

    def tooltip(self) -> str:
        bal = self.ctrl.balance
        text = f"{APP_TITLE}\n{self.status_line()}"
        if isinstance(self.ctrl.backend, FakeBackend):
            text += " (simulated)"
        if bal and bal.units is not None:
            text += f"\nBalance: {bal.units:.0f} units"
        return text[:127]  # Windows tooltip limit

    def can_start(self) -> bool:
        st = self.ctrl.runtime.state
        return self.ctrl.runtime.handle is None and not st.is_busy and st is not S.PULLING

    def can_stop(self) -> bool:
        return self.ctrl.runtime.handle is not None or self.ctrl.runtime.state.is_busy


NOTIFY_TOPICS = ("toast", "idle.warning", "budget.warning", "budget.stop", "runtime.reclaimed", "auth.expired")
SIGNED_OUT_TEXT = "Google signed you out. Open the dashboard's Setup tab to sign in again."


def notification_text(topic: str, data: dict[str, Any]) -> str | None:
    if topic == "toast":
        return data.get("text")
    if topic == "idle.warning":
        return f"No activity: the GPU stops in about {data.get('seconds_left', 60)} s to save units."
    if topic == "budget.warning":
        return f"This session has used {data['used']:.1f} of your {data['cap']:g}-unit cap."
    if topic == "auth.expired":
        return SIGNED_OUT_TEXT
    return None  # budget.stop / reclaimed arrive as toasts too


class Tray:
    def __init__(self, ctrl: AppController, loop: asyncio.AbstractEventLoop, *, dashboard_url: str | None,
                 on_quit: Callable[[], None]):
        self.ctrl, self.loop = ctrl, loop
        self.model = TrayModel(ctrl)
        self.dashboard_url = dashboard_url
        self.on_quit = on_quit
        self.icon: Any = None
        self._thread: threading.Thread | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._shown_kind: str | None = None

    # ------------------------------------------------------------ menu actions (tray thread)
    def _in_loop(self, fn: Callable[[], Any]) -> None:
        self.loop.call_soon_threadsafe(fn)

    def open_dashboard(self, *_: Any) -> None:
        if self.dashboard_url:
            webbrowser.open(self.dashboard_url)

    def start_gpu(self, *_: Any) -> None:
        def go() -> None:
            try:
                self.ctrl.launch_start()
                self.notify("Starting the GPU (usually 2-4 minutes).")
            except BackendError as exc:
                self.notify(str(exc))
        self._in_loop(go)

    def stop_gpu(self, *_: Any) -> None:
        async def go() -> None:
            self.ctrl.runtime.cancel_start()
            try:
                await self.ctrl.stop_runtime("tray")
                self.notify("GPU released.")
            except BackendError as exc:
                self.notify(f"Couldn't release the GPU: {exc}")
        asyncio.run_coroutine_threadsafe(go(), self.loop)

    def toggle_auto_start(self, *_: Any) -> None:
        self._in_loop(lambda: self.ctrl.update_settings(
            auto_start_on_request=not self.ctrl.settings.auto_start_on_request))

    def copy_api_address(self, *_: Any) -> None:
        url = self.ctrl.proxy_url or ""
        with contextlib.suppress(Exception):
            import win32clipboard

            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardText(url, win32clipboard.CF_UNICODETEXT)
            finally:
                win32clipboard.CloseClipboard()
            self.notify(f"Copied {url}")

    def quit(self, *_: Any) -> None:
        self.notify("Releasing the GPU and quitting...")
        self._in_loop(self.on_quit)

    # ------------------------------------------------------------ pystray
    def _menu(self, pystray: Any) -> Any:
        item, menu = pystray.MenuItem, pystray.Menu
        return menu(
            item("Open dashboard", self.open_dashboard, default=True),
            item(lambda _i: self.model.status_line(), None, enabled=False),
            menu.SEPARATOR,
            item("Start GPU", self.start_gpu, enabled=lambda _i: self.model.can_start()),
            item("Stop && release GPU", self.stop_gpu, enabled=lambda _i: self.model.can_stop()),
            item("Auto-start on request", self.toggle_auto_start,
                 checked=lambda _i: self.ctrl.settings.auto_start_on_request),
            item("Copy local API address", self.copy_api_address),
            menu.SEPARATOR,
            item("Release GPU && quit", self.quit),
        )

    def start(self) -> None:
        import pystray

        self._shown_kind = self.model.kind
        self.icon = pystray.Icon(APP_TITLE, icon_image(self._shown_kind), self.model.tooltip(),
                                 self._menu(pystray))
        self._thread = threading.Thread(target=self.icon.run, name="tray", daemon=True)
        self._thread.start()
        self._tasks = [self.loop.create_task(self._watch_state(), name="tray-state"),
                       self.loop.create_task(self._watch_events(), name="tray-events")]

    def notify(self, text: str) -> None:
        if self.icon is not None:
            with contextlib.suppress(Exception):
                self.icon.notify(text, APP_TITLE)

    def refresh(self) -> None:
        if self.icon is None:
            return
        kind = self.model.kind
        if kind != self._shown_kind:
            self.icon.icon = icon_image(kind)
            self._shown_kind = kind
        self.icon.title = self.model.tooltip()
        with contextlib.suppress(Exception):
            self.icon.update_menu()

    async def _watch_state(self) -> None:
        while True:
            self.refresh()
            await asyncio.sleep(WATCH_SECONDS)

    async def _watch_events(self) -> None:
        with self.ctrl.bus.subscribe(*NOTIFY_TOPICS) as sub:
            while True:
                ev = await sub.get()
                if text := notification_text(ev.topic, ev.data):
                    self.notify(text)

    def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        if self.icon is not None:
            with contextlib.suppress(Exception):
                self.icon.stop()
        if self._thread is not None:
            self._thread.join(5)
        self.icon = None


def start_tray(ctrl: AppController, loop: asyncio.AbstractEventLoop, *, dashboard_url: str | None,
               on_quit: Callable[[], None]) -> Tray | None:
    try:
        import pystray  # noqa: F401
    except Exception as exc:  # not installed (non-Windows) or no desktop session
        log.info("No tray icon: %s", exc)
        return None
    tray = Tray(ctrl, loop, dashboard_url=dashboard_url, on_quit=on_quit)
    try:
        tray.start()
    except Exception:
        log.exception("Couldn't show the tray icon")
        return None
    return tray

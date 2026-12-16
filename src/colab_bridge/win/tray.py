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
import math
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

COLORS = {"off": (148, 152, 160), "busy": (230, 160, 60), "ok": (52, 199, 120), "bad": (232, 72, 60)}
BRAND = (200, 105, 58)  # copper, the dashboard accent
TILE_TOP, TILE_BOTTOM = (46, 42, 38), (20, 18, 16)  # warm ink
GLYPH_TOP, GLYPH_BOTTOM = (246, 184, 134), (200, 105, 58)  # light copper to copper
KIND = {S.READY: "ok", S.DISCONNECTED: "off", S.ERROR: "bad", S.RECLAIMED: "bad", S.AUTH_EXPIRED: "bad"}
LABEL = {S.DISCONNECTED: "GPU off", S.QUEUED: "Waiting for a GPU", S.PROVISIONING: "Starting GPU",
         S.INSTALLING: "Installing Ollama", S.PULLING: "Downloading model", S.READY: "Ready",
         S.STOPPING: "Stopping", S.ERROR: "Error", S.RECLAIMED: "Reclaimed by Colab", S.AUTH_EXPIRED: "Signed out"}
WATCH_SECONDS = 2.0
SUPERSAMPLE = 4


def state_kind(state: S) -> str:
    return KIND.get(state, "busy")


def _vertical_gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    grad = Image.new("RGBA", (1, size))
    for y in range(size):
        t = y / max(1, size - 1)
        grad.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom, strict=True)) + (255,))
    return grad.resize((size, size))


def _glyph_mask(s: int) -> Image.Image:
    """The GC-Labs mark: a geometric G, open at the top right, its bar meeting the bowl at three o'clock."""
    mask = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(mask)
    w = s * 0.1
    c, r = s * 0.5, s * 0.25  # r: the stroke's centre line
    d.arc((c - r - w / 2, c - r - w / 2, c + r + w / 2, c + r + w / 2), start=0, end=305, fill=255, width=round(w))
    x, y = c + r * math.cos(math.radians(305)), c + r * math.sin(math.radians(305))
    d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255)  # round cap at the opening
    d.rectangle((c + s * 0.01, c - w / 2, c + r, c + w / 2), fill=255)  # the bar, with round ends
    for bx in (c + s * 0.01, c + r):
        d.ellipse((bx - w / 2, c - w / 2, bx + w / 2, c + w / 2), fill=255)
    return mask


def icon_image(kind: str, size: int = 64, *, status: bool = True) -> Image.Image:
    """Warm ink tile with a copper G-dial (the GC-Labs mark) and, for the tray, a status dot."""
    s = size * SUPERSAMPLE
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    tile = Image.new("L", (s, s), 0)
    ImageDraw.Draw(tile).rounded_rectangle((0, 0, s - 1, s - 1), radius=round(s * 0.24), fill=255)
    img.paste(_vertical_gradient(s, TILE_TOP, TILE_BOTTOM), (0, 0), tile)
    # a hairline of light along the top edge, fading out downwards, so the tile reads on dark taskbars
    rim = Image.new("L", (s, s), 0)
    ImageDraw.Draw(rim).rounded_rectangle((0, 0, s - 1, s - 1), radius=round(s * 0.24), outline=255,
                                          width=max(1, s // 48))
    fade = _vertical_gradient(s, (34, 34, 34), (0, 0, 0)).convert("L")
    img.paste((255, 255, 255, 255), (0, 0), Image.composite(fade, Image.new("L", (s, s), 0), rim))
    img.paste(_vertical_gradient(s, GLYPH_TOP, GLYPH_BOTTOM), (0, 0), _glyph_mask(s))
    if status:
        d = ImageDraw.Draw(img)
        r, ring = s * 0.17, s * 0.06
        cx = cy = s * 0.76
        d.ellipse((cx - r - ring, cy - r - ring, cx + r + ring, cy + r + ring), fill=TILE_BOTTOM + (255,))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=COLORS.get(kind, COLORS["off"]))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def write_ico(path: str) -> None:
    """The app icon for shortcuts (install_shortcut.ps1): the mark alone, no status dot."""
    icon_image("ok", 256, status=False).save(path, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48),
                                                                         (64, 64), (128, 128), (256, 256)])


def write_favicon(path: str, size: int = 64) -> None:
    icon_image("ok", size, status=False).save(path, format="PNG")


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

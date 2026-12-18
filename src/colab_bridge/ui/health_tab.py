"""Health page: each part between this PC and Ollama on the GPU, and whether it's working."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from .. import health
from . import views

if TYPE_CHECKING:
    from ..controller import AppController


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    with gr.Column(elem_classes="cb-panel"):
        with gr.Row(equal_height=True, elem_classes="cb-row-head"):
            gr.HTML('<p class="cb-h">Health</p><p class="cb-sub">Each part between this PC and Ollama on the GPU. '
                    "Updates every few seconds.</p>")
            ui.health_check = gr.Button("Check now", size="sm", scale=0, min_width=110)
        ui.health_html = gr.HTML('<p class="cb-sub">Checking…</p>')


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    async def show() -> str:
        return views.health_html(await health.collect(ctrl))

    async def check_now() -> str:
        await ctrl.heartbeat.tick()  # a fresh heartbeat (and tunnel check), not the last one
        return await show()

    async def show_if_open(page: str | None) -> Any:
        """The timer's update: only while Health is the page on screen (it asks the GPU each time)."""
        return await show() if page == "health" else gr.update()

    ui.health_check.click(check_now, None, ui.health_html)
    ui.tab_health.select(show, None, ui.health_html)
    ui.timer.tick(show_if_open, ui.nav, ui.health_html, show_progress="hidden")

"""API & Logs: who used the local API, the app log, and setup snippets for clients."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import TYPE_CHECKING

import gradio as gr

from ..config import logs_dir
from ..logging_setup import redact
from . import views

if TYPE_CHECKING:
    from ..controller import AppController


def tail_log(lines: int = 300) -> str:
    path = logs_dir() / "bridge.log"
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return redact("".join(deque(fh, maxlen=lines)))
    except OSError:
        return "(no log yet)"


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    with gr.Row():
        gr.Markdown("### Requests")
        ui.logs_refresh = gr.Button("Refresh", size="sm", scale=0)
    ui.requests = gr.Dataframe(value=views.requests_rows(ctrl), headers=views.REQUEST_HEADERS,
                               interactive=False, wrap=True, max_height=360, elem_classes="cb-table")
    gr.Markdown("### Connect an app")
    with gr.Row():
        ui.snippet_client = gr.Dropdown(label="App", choices=views.CLIENTS, value=views.CLIENTS[0], scale=1)
    code, lang = views.client_snippet(views.CLIENTS[0], ctrl.proxy_url or "http://127.0.0.1:11434",
                                      ctrl.api_key if ctrl.settings.require_api_key else None,
                                      ctrl.settings.default_model)
    ui.snippet = gr.Code(value=code, language=lang, interactive=False, label="Settings to use")
    with gr.Accordion("App log", open=False):
        ui.log_text = gr.Code(value=tail_log(), language=None, interactive=False, lines=20, max_lines=30)


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    def refresh() -> tuple:
        return gr.update(value=views.requests_rows(ctrl)), tail_log()

    ui.logs_refresh.click(refresh, None, [ui.requests, ui.log_text])
    ui.tab_logs.select(refresh, None, [ui.requests, ui.log_text])

    def snippet(client: str, model: str) -> object:
        code, lang = views.client_snippet(client, ctrl.proxy_url or "http://127.0.0.1:11434",
                                          ctrl.api_key if ctrl.settings.require_api_key else None,
                                          model or ctrl.settings.default_model)
        return gr.update(value=code, language=lang)

    ui.snippet_client.change(snippet, [ui.snippet_client, ui.model], ui.snippet)
    ui.model.change(snippet, [ui.snippet_client, ui.model], ui.snippet)
    ui.tab_logs.select(snippet, [ui.snippet_client, ui.model], ui.snippet)

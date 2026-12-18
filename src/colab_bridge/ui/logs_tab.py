"""API & Logs: the local API (addresses, key, access), who used it, setup snippets and the app log.

The only page that shows the local API: the chat page stays about chatting."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from ..config import logs_dir
from ..logging_setup import redact
from . import views
from .theme import ask_js

if TYPE_CHECKING:
    from ..controller import AppController


def tail_log(lines: int = 300, max_bytes: int = 262_144) -> str:
    """Read the last ``lines`` lines of bridge.log without scanning multi-MB files from byte 0."""
    path = logs_dir() / "bridge.log"
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            start = max(0, size - max_bytes)
            fh.seek(start)
            chunk = fh.read().decode("utf-8", errors="replace")
        all_lines = chunk.splitlines(keepends=True)
        if start > 0 and all_lines:
            all_lines = all_lines[1:]  # drop a partial first line when we sought mid-line
        return redact("".join(all_lines[-lines:]))
    except OSError:
        return "(no log yet)"


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    s = ctrl.settings
    url = ctrl.proxy_url or f"http://127.0.0.1:{s.proxy_port}"
    with gr.Row(equal_height=False, elem_classes="cb-page"):
        with gr.Column(scale=2, min_width=300, elem_classes="cb-panel"):
            gr.HTML('<p class="cb-h">Local API</p><p class="cb-sub">Point Ollama and OpenAI clients on this PC '
                    "here. Requests reach your Colab GPU.</p>")
            ui.api_url = gr.Textbox(label="Ollama URL", value=url, interactive=False, buttons=["copy"])
            ui.api_v1 = gr.Textbox(label="OpenAI-compatible URL", value=f"{url}/v1", interactive=False,
                                   buttons=["copy"])
            # Filled on page load, never in the page's built-in config (which /config serves to anyone).
            ui.api_key = gr.Textbox(label="API key", value="", type="password", interactive=False,
                                    buttons=["copy"], visible=s.require_api_key)
            with gr.Row():
                ui.show_key = gr.Checkbox(label="Show key", value=False, visible=s.require_api_key)
                ui.rotate_key = gr.Button("New key", size="sm", visible=s.require_api_key, scale=0, min_width=100)
                ui.rotate_ok = gr.Checkbox(value=False, visible=False)  # the confirm dialog's answer
            with gr.Accordion("Access", open=False, elem_classes="cb-nested"):
                ui.require_key = gr.Checkbox(label="Require API key", value=s.require_api_key,
                                             info="Turn off only for clients that can't send one. Any program on "
                                                  "this PC can then use your GPU.")
                ui.origins = gr.Textbox(label="Allowed browser origins", value=", ".join(s.allowed_origins),
                                        placeholder="e.g. http://localhost:3000",
                                        info="Web pages that may call the local API from your browser. Apps "
                                             "that aren't web pages don't need this.")
        with gr.Column(scale=3, min_width=320, elem_classes="cb-panel"):
            gr.HTML('<p class="cb-h">Connect an app</p><p class="cb-sub">Settings to paste, filled in with your '
                    "address, key and model.</p>")
            ui.snippet_client = gr.Dropdown(label="App", choices=views.CLIENTS, value=views.CLIENTS[0],
                                            filterable=False)
            code, lang = views.client_snippet(views.CLIENTS[0], url, "<filled in when the page loads>"
                                              if s.require_api_key else None, s.default_model)
            ui.snippet = gr.Code(value=code, language=lang, interactive=False, show_label=False)
    with gr.Column(elem_classes="cb-panel"):
        with gr.Row(equal_height=True, elem_classes="cb-row-head"):
            gr.HTML('<p class="cb-h">Requests</p><p class="cb-sub">The latest 200 calls to the local API and '
                    "from this dashboard.</p>")
            ui.logs_refresh = gr.Button("Refresh", size="sm", scale=0, min_width=100)
        ui.requests = gr.Dataframe(value=views.requests_rows(ctrl), headers=views.REQUEST_HEADERS,
                                   interactive=False, wrap=True, max_height=360, elem_classes="cb-table",
                                   show_label=False)
    with gr.Column(elem_classes="cb-panel"):
        with gr.Accordion("App log", open=False):
            ui.log_text = gr.Code(value=tail_log(), language=None, interactive=False, lines=20, max_lines=30,
                                  show_label=False)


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

    # ---- the local API's key and access
    ui.show_key.change(lambda show: gr.update(type="text" if show else "password"), ui.show_key, ui.api_key)

    def rotate(ok: bool) -> Any:
        if not ok:
            return gr.update()
        key = ctrl.rotate_api_key()
        gr.Info("New API key created. Update it in your apps; the old one no longer works.")
        return gr.update(value=key)

    ui.rotate_key.click(
        rotate, ui.rotate_ok, ui.api_key, show_progress="hidden",
        js=ask_js("ok", json.dumps("Make a new API key?"),
                  json.dumps("The current key stops working at once. Apps that use it need the new one."),
                  json.dumps("Make new key"))).then(snippet, [ui.snippet_client, ui.model], ui.snippet)

    def require_key(on: bool):
        ctrl.update_settings(require_api_key=bool(on))
        if not on:
            gr.Warning("API key turned off: any program on this PC can now use your GPU through the local API.")
        vis = gr.update(visible=bool(on))
        return vis, vis, vis

    ui.require_key.input(require_key, ui.require_key, [ui.api_key, ui.show_key, ui.rotate_key]).then(
        snippet, [ui.snippet_client, ui.model], ui.snippet)

    def current_access() -> tuple[Any, ...]:
        s = ctrl.settings
        vis = gr.update(visible=s.require_api_key)
        return (gr.update(value=ctrl.api_key, visible=s.require_api_key), vis, vis, s.require_api_key,
                ", ".join(s.allowed_origins))

    ui.demo.load(current_access, None, [ui.api_key, ui.show_key, ui.rotate_key, ui.require_key, ui.origins]).then(
        snippet, [ui.snippet_client, ui.model], ui.snippet)

    def save_origins(text: str) -> None:
        origins = [o.strip().rstrip("/") for o in (text or "").replace("\n", ",").split(",") if o.strip()]
        bad = [o for o in origins if not o.startswith(("http://", "https://"))]
        if bad:
            raise views.err(f"Origins look like http://host:port; not valid: {', '.join(bad)}")
        ctrl.update_settings(allowed_origins=origins)
        gr.Info("Allowed origins saved.")

    ui.origins.blur(save_origins, ui.origins, None)
    ui.origins.submit(save_origins, ui.origins, None)

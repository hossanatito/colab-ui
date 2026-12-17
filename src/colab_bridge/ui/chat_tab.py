"""Chat page: the conversation and composer (model and thinking chips), and a right rail with chats,
parameters and how much of the context window the chat fills."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from ..catalog.fit import DEFAULT_CONTEXT
from ..chat import SYSTEM_PRESETS, ChatOptions, model_thinking_options, stream_chat, thinking_options
from ..config import data_dir
from ..store.export import export_thread
from . import views

if TYPE_CHECKING:
    from ..controller import AppController


def _initial_think(ctrl: AppController) -> tuple[list[str], str | None]:
    tag = ctrl.settings.default_model
    entry = ctrl.catalog.model(tag)
    opts = thinking_options(tag, entry.capabilities if entry and entry.capabilities else None)
    return opts, views.think_default(opts)


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    s = ctrl.settings
    think_opts, think_value = _initial_think(ctrl)
    with gr.Row(equal_height=False, elem_id="cb-chatrow"):
        with gr.Column(scale=1, min_width=0, elem_id="cb-convo"):
            ui.chatbot = gr.Chatbot(height="calc(100vh - 262px)", min_height=360, show_label=False,
                                    buttons=["copy", "copy_all"], layout="bubble", elem_classes="cb-chat",
                                    placeholder=views.empty_chat_html())
            ui.chat_status = gr.Markdown("", elem_classes="cb-status")
            with gr.Column(elem_classes=["cb-panel", "cb-composer"]):
                with gr.Row(elem_classes="cb-chips"):
                    ui.model = gr.Dropdown(label="Model", show_label=False, container=False,
                                           choices=views.preset_choices(ctrl, ctrl.gpu_variant()),
                                           value=s.default_model, allow_custom_value=True, interactive=True,
                                           elem_id="cb-model", elem_classes="cb-chip-select", scale=0)
                    ui.think = gr.Dropdown(label="Thinking", show_label=False, container=False,
                                           choices=views.think_choices(think_opts), value=think_value,
                                           visible=bool(think_opts), interactive=True, elem_id="cb-think",
                                           elem_classes="cb-chip-select", scale=0)
                    ui.load_btn = gr.Button("Download model", size="sm", visible=False, scale=0)  # GPU ready
                ui.msg = gr.Textbox(placeholder="Message your model. Enter sends, Shift+Enter adds a line.",
                                    show_label=False, lines=1, max_lines=12, container=False,
                                    submit_btn=True, stop_btn=True, autofocus=True)
            ui.pull_status = gr.Markdown("", elem_classes="cb-status")
        with gr.Column(scale=0, min_width=280, elem_id="cb-side"):
            with gr.Column(elem_classes=["cb-panel", "cb-chats"]):
                gr.HTML('<div class="cb-panel-title">Chats</div>')
                ui.search = gr.Textbox(placeholder="Search chats", show_label=False, container=False,
                                       elem_id="cb-search")
                ui.threads = gr.Radio(choices=views.thread_choices(ctrl), show_label=False, container=False,
                                      elem_classes=["cb-list", "cb-threads"], type="value", label="Chats")
                with gr.Row(visible=False) as ui.thread_actions:  # only with a chat open
                    ui.export_chat = gr.DownloadButton("Export", size="sm", min_width=80)
                    ui.delete_chat = gr.Button("Delete", size="sm", variant="stop", min_width=80, elem_id="cb-delete")
                    # The browser's confirm() answer. thread_id is server-side State, which page script can't
                    # override, so the answer travels in a component of its own.
                    ui.delete_ok = gr.Checkbox(value=False, visible=False)
            with gr.Column(elem_classes="cb-panel"):
                with gr.Accordion("Parameters", open=False):
                    ui.preset = gr.Dropdown(label="System prompt preset", choices=list(SYSTEM_PRESETS),
                                            value="None")
                    ui.system = gr.Textbox(label="System prompt", lines=2, placeholder="Optional")
                    ui.temperature = gr.Slider(label="Temperature", minimum=0, maximum=2, step=0.05, value=0.7)
                    ui.num_ctx = gr.Dropdown(label="Context length", choices=views.CONTEXT_DROPDOWN,
                                             value=DEFAULT_CONTEXT)
                    ui.fit_note = gr.Markdown(views.fit_warning(ctrl, s.default_model, DEFAULT_CONTEXT),
                                              elem_classes="cb-status")
            with gr.Column(elem_classes="cb-panel"):
                ui.ctx_meter = gr.HTML(views.context_meter_html(ctrl, None, DEFAULT_CONTEXT))
    ui.thread_id = gr.State(None)


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    def refresh_threads(search: str = "", selected: int | None = None) -> Any:
        return gr.update(choices=views.thread_choices(ctrl, search or ""), value=selected)

    ui.search.change(lambda q, tid: refresh_threads(q, tid), [ui.search, ui.thread_id], ui.threads)
    # the list is built once at start: read it again on every page load and on returning to Chat
    ui.demo.load(lambda q, tid: refresh_threads(q, tid), [ui.search, ui.thread_id], ui.threads)
    ui.tab_chat.select(lambda q, tid: refresh_threads(q, tid), [ui.search, ui.thread_id], ui.threads)

    def open_thread(tid: int | None) -> tuple[Any, Any, str, Any]:
        return views.chat_messages(ctrl, tid), tid, "", gr.update(visible=tid is not None)

    def meter(tid: int | None, num_ctx: Any) -> str:
        return views.context_meter_html(ctrl, tid, int(num_ctx) if num_ctx else None)

    # Delete/Export visibility is set by whoever opens, starts or ends a chat, never by a thread_id change:
    # a reply into a new chat sets thread_id mid-stream, and must not bring Delete back then.
    ui.threads.input(open_thread, ui.threads, [ui.chatbot, ui.thread_id, ui.chat_status, ui.thread_actions])
    ui.thread_id.change(meter, [ui.thread_id, ui.num_ctx], ui.ctx_meter)
    ui.num_ctx.change(meter, [ui.thread_id, ui.num_ctx], ui.ctx_meter)

    async def think_for(model: str, current: str | None) -> Any:
        opts = await model_thinking_options(ctrl, model)
        return gr.update(choices=views.think_choices(opts), value=views.think_default(opts, current),
                         visible=bool(opts))

    ui.model.change(think_for, [ui.model, ui.think], ui.think)

    def delete(tid: int | None, q: str, ok: bool) -> tuple[Any, Any, Any, Any]:
        if tid is None or not ok:  # no chat open, or the user said Cancel
            return gr.update(), gr.update(), gr.update(), gr.update()
        ctrl.store.delete_thread(tid)
        return [], None, refresh_threads(q, None), gr.update(visible=False)

    # Confirmed in the browser first. Not offered while a reply streams (send() hides it).
    ui.delete_chat.click(delete, [ui.thread_id, ui.search, ui.delete_ok],
                         [ui.chatbot, ui.thread_id, ui.threads, ui.thread_actions],
                         js="(tid, q, ok) => [tid, q, confirm('Delete this chat? This cannot be undone.')]")

    def export(tid: int | None) -> Any:
        if tid is None:
            raise gr.Error("Open a chat first.")
        return str(export_thread(ctrl.store, tid, data_dir() / "exports"))

    ui.export_chat.click(export, ui.thread_id, ui.export_chat)

    ui.demo.load(lambda: ctrl.settings.default_model, None, ui.model)  # what's saved now, not at server start

    ui.preset.change(lambda p: SYSTEM_PRESETS.get(p, ""), ui.preset, ui.system)
    for comp in (ui.num_ctx, ui.model):
        comp.change(lambda m, c: views.fit_warning(ctrl, m, int(c) if c else None), [ui.model, ui.num_ctx],
                    ui.fit_note)

    async def send(text: str, history: list, tid: int | None, model: str, system: str, temperature: float,
                   num_ctx: int, think: str | None, search: str):
        text = (text or "").strip()
        if not text:
            return
        model = (model or ctrl.settings.default_model).strip()
        history = [*history, {"role": "user", "content": views.safe_md(text)}]
        busy = gr.update(visible=False)  # no Delete or Export while a reply streams into the chat
        yield history, tid, "", "", gr.update(), gr.update(), busy
        thinking_idx: int | None = None
        answer_idx: int | None = None
        thought, answer = "", ""  # raw text; the Chatbot gets the escaped form
        status = ""
        opts = ChatOptions(model, system or "", float(temperature), int(num_ctx) if num_ctx else None, think or None)
        async for ev in stream_chat(ctrl, tid, text, opts):
            if ev.kind == "thread":
                tid = ev.thread_id
                continue
            if ev.kind == "status":
                status = views.safe_md(ev.text)
            elif ev.kind == "thinking":
                if thinking_idx is None:
                    history.append({"role": "assistant", "content": "",
                                    "metadata": {"title": "Thinking", "status": "pending"}})
                    thinking_idx = len(history) - 1
                thought += ev.text
                history[thinking_idx]["content"] = views.safe_md(thought)
                status = ""
            elif ev.kind == "content":
                if thinking_idx is not None:
                    history[thinking_idx]["metadata"]["status"] = "done"
                if answer_idx is None:
                    history.append({"role": "assistant", "content": ""})
                    answer_idx = len(history) - 1
                answer += ev.text
                history[answer_idx]["content"] = views.safe_md(answer)
                status = ""
            elif ev.kind == "done":
                tok = ev.stats.get("tok_per_s")
                status = views.safe_md(f"{model} · {tok:.1f} tokens/s" if tok else model)
            elif ev.kind == "warning":
                status = f"{status}  \n⚠ {views.safe_md(ev.text)}" if status else f"⚠ {views.safe_md(ev.text)}"
            elif ev.kind == "error":
                status = f"⚠ {views.safe_md(ev.text)}"
            yield history, tid, "", status, gr.update(), gr.update(), gr.update()
        if thinking_idx is not None:
            history[thinking_idx]["metadata"]["status"] = "done"
        yield (history, tid, "", status, refresh_threads(search, tid), meter(tid, num_ctx),
               gr.update(visible=tid is not None))

    inputs = [ui.msg, ui.chatbot, ui.thread_id, ui.model, ui.system, ui.temperature, ui.num_ctx, ui.think,
              ui.search]
    outputs = [ui.chatbot, ui.thread_id, ui.msg, ui.chat_status, ui.threads, ui.ctx_meter, ui.thread_actions]
    submit = ui.msg.submit(send, inputs, outputs)
    # New chat stops the reply: otherwise the screen looks like a fresh chat while the old reply streams on.
    # (The cancel has to sit on the listener that runs: one with no function never reaches the server.)
    ui.new_chat.click(lambda q: ([], None, refresh_threads(q, None), "", "chat", gr.Tabs(selected="chat"),
                                 gr.update(visible=False)),
                      ui.search, [ui.chatbot, ui.thread_id, ui.threads, ui.chat_status, ui.nav, ui.tabs,
                                  ui.thread_actions], cancels=[submit]).then(
        # The cancelled reply's last update can land after the clear above: clear once more after it.
        lambda: ([], None, ""), None, [ui.chatbot, ui.thread_id, ui.chat_status], show_progress="hidden")
    ui.msg.stop(lambda tid, q: (refresh_threads(q, tid), gr.update(visible=tid is not None)),
                [ui.thread_id, ui.search], [ui.threads, ui.thread_actions], cancels=[submit])

"""Chat page: the conversation and composer (model and thinking chips), and a right rail with chats,
parameters and how much of the context window the chat fills."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from .. import attachments
from ..catalog.fit import CONTEXT_CHOICES, DEFAULT_CONTEXT
from ..chat import (
    SYSTEM_PRESETS,
    ChatOptions,
    model_thinking_options,
    prepare_edit,
    prepare_retry,
    stream_chat,
    stream_summary,
    thinking_options,
)
from ..config import data_dir
from ..store.export import export_all, export_thread
from . import views
from .theme import ask_js

EMPTY_MSG = {"text": "", "files": []}
# The reply goes to the browser at most this often while it streams: smooth to read, and far less
# work than escaping and sending the whole reply again for every token.
STREAM_EVERY_S = 0.05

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
            # Your messages can be edited (and resent); the last reply has a retry button.
            ui.chatbot = gr.Chatbot(height="calc(100vh - 262px)", min_height=360, show_label=False,
                                    buttons=["copy", "copy_all"], layout="bubble", elem_classes="cb-chat",
                                    placeholder=views.empty_chat_html(), editable="user",
                                    group_consecutive_messages=False)
            ui.chat_status = gr.Markdown("", elem_classes="cb-status")
            with gr.Column(elem_classes=["cb-panel", "cb-composer"]):
                with gr.Row(elem_classes="cb-chips"):
                    ui.model = gr.Dropdown(label="Model", show_label=False, container=False,
                                           choices=views.preset_choices(ctrl, ctrl.gpu_variant()),
                                           value=s.default_model, allow_custom_value=True, interactive=True,
                                           elem_id="cb-model", elem_classes="cb-chip-select", scale=0)
                    # A picker, not a text box: read-only like the others. It still holds any tag (a chat
                    # pinned to a model this GPU doesn't list, or one entered on GPUs & Models), which is
                    # why allow_custom_value stays on. Gradio won't take both in the constructor, but its
                    # page handles the pair: read-only input, and a value outside the list is kept.
                    ui.model.filterable = False
                    ui.think = gr.Dropdown(label="Thinking", show_label=False, container=False,
                                           choices=views.think_choices(think_opts), value=think_value,
                                           visible=bool(think_opts), interactive=True, filterable=False, elem_id="cb-think",
                                           elem_classes="cb-chip-select", scale=0)
                    ui.load_btn = gr.Button("Download model", size="sm", visible=False, scale=0)  # GPU ready
                ui.msg = gr.MultimodalTextbox(
                    placeholder="Message your model. Enter sends, Shift+Enter adds a line. Attach images or text "
                                "files with the clip.", show_label=False, lines=1, max_lines=12, container=False,
                    submit_btn=True, stop_btn=True, autofocus=True, file_count="multiple", sources=["upload"],
                    file_types=attachments.PICKER_TYPES, elem_id="cb-msg")
            ui.pull_status = gr.Markdown(views.pull_status_md(ctrl, s.default_model),
                                         elem_classes=["cb-status", "cb-status-compact"])
        with gr.Column(scale=0, min_width=280, elem_id="cb-side"):
            with gr.Column(elem_classes=["cb-panel", "cb-chats"]):
                with gr.Row(elem_classes="cb-chats-head"):
                    gr.HTML('<div class="cb-panel-title">Chats</div>')
                    # Select mode: tick chats to delete several at once, or delete them all.
                    ui.pick_mode = gr.Button("Select", size="sm", scale=0, min_width=0, elem_id="cb-pick-mode")
                ui.picking = gr.State(False)
                ui.search = gr.Textbox(placeholder="Search chats (Ctrl+K)", show_label=False, container=False,
                                       elem_id="cb-search")
                ui.threads = gr.Radio(choices=views.thread_choices(ctrl), show_label=False, container=False,
                                      elem_classes=["cb-list", "cb-threads"], type="value", label="Chats")
                ui.picks = gr.CheckboxGroup(choices=[], value=[], show_label=False, container=False, visible=False,
                                            label="Chats to delete", type="value",
                                            elem_classes=["cb-list", "cb-threads", "cb-picks"])
                with gr.Column(visible=False, elem_classes="cb-pick-actions") as ui.pick_actions:
                    with gr.Row():
                        ui.pick_all = gr.Button("Select all", size="sm", min_width=0)
                        ui.pick_delete = gr.Button("Delete", size="sm", variant="stop", min_width=0, interactive=False)
                    ui.pick_wipe = gr.Button("Delete all chats", size="sm", min_width=0, elem_id="cb-pick-wipe")
                    ui.pick_ok = gr.Checkbox(value=False, visible=False)  # the confirm dialog's answers
                    ui.wipe_ok = gr.Checkbox(value=False, visible=False)
                ui.export_all = gr.Button("Export all chats", size="sm", elem_id="cb-export-all")
                with gr.Row(visible=False, elem_id="cb-thread-actions") as ui.thread_actions:  # only with a chat open
                    ui.export_chat = gr.Button("Export", size="sm", min_width=80)
                    ui.delete_chat = gr.Button("Delete", size="sm", variant="stop", min_width=80, elem_id="cb-delete")
                    # The confirm dialog's answer (theme.ask_js). thread_id is server-side State, which page
                    # script can't override, so the answer travels in a component of its own.
                    ui.delete_ok = gr.Checkbox(value=False, visible=False)
                # A download button downloads the file it already holds, so the first click on one that makes
                # the file downloads nothing. The Export buttons make the file and hand it to this one, which is
                # clicked by script (rendered, but hidden by CSS: a visible=False one isn't on the page).
                ui.download = gr.DownloadButton("Download", elem_id="cb-download", elem_classes="cb-hidden")
            with gr.Column(elem_classes="cb-panel"):
                with gr.Accordion("Parameters", open=False):
                    ui.preset = gr.Dropdown(label="System prompt preset", choices=list(SYSTEM_PRESETS),
                                            value="None", filterable=False)
                    ui.system = gr.Textbox(label="System prompt", lines=2, placeholder="Optional")
                    ui.temperature = gr.Slider(label="Temperature", minimum=0, maximum=2, step=0.05, value=0.7)
                    ui.num_ctx = gr.Dropdown(label="Context length", choices=views.CONTEXT_DROPDOWN,
                                             value=DEFAULT_CONTEXT, filterable=False)
                    ui.fit_note = gr.Markdown(views.fit_warning(ctrl, s.default_model, DEFAULT_CONTEXT),
                                              elem_classes="cb-status")
            with gr.Column(elem_classes="cb-panel"):
                ui.ctx_meter = gr.HTML(views.context_meter_html(ctrl, None, DEFAULT_CONTEXT))
                # Offered once the chat fills most of its context window.
                ui.summarise = gr.Button("Summarise and continue", size="sm", visible=False)
    ui.thread_id = gr.State(None)


def _restore(ctrl: AppController, tid: int | None) -> tuple[Any, Any, Any, Any, Any]:
    """The model and parameters a chat last used (model, system, temperature, context, thinking)."""
    saved = ctrl.store.thread_settings(tid) if tid is not None else {}
    if not saved:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    ctx = saved.get("num_ctx")
    think = saved.get("think")
    return (gr.update(value=saved["model"]) if saved.get("model") else gr.update(),
            gr.update(value=saved.get("system") or ""),
            gr.update(value=saved["temperature"]) if isinstance(saved.get("temperature"), (int, float)) else gr.update(),
            gr.update(value=ctx) if ctx in CONTEXT_CHOICES else gr.update(),
            gr.update(value=think) if isinstance(think, str) else gr.update())


def _text_of(value: Any) -> str:
    """The text of a Chatbot message's content (a string, or a list of text and file parts)."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("text") or "") if value.get("type", "text") == "text" else ""
    if isinstance(value, list):
        return "".join(_text_of(v) for v in value)
    return ""


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    def refresh_threads(search: str = "", selected: int | None = None) -> Any:
        return gr.update(choices=views.thread_choices(ctrl, search or ""), value=selected)

    def on_search(q: str, tid: int | None, ids: list[int] | None, picking: bool) -> tuple[Any, Any]:
        choices = views.thread_choices(ctrl, q or "")
        threads_upd = gr.update(choices=choices, value=tid)
        if not picking:
            return threads_upd, gr.update()
        keep = {t for _, t in choices}
        return threads_upd, gr.update(choices=choices, value=[t for t in ids or [] if t in keep])

    ui.search.change(on_search, [ui.search, ui.thread_id, ui.picks, ui.picking], [ui.threads, ui.picks],
                     show_progress="hidden")
    # the list is built once at start: read it again on every page load and on returning to Chat
    ui.demo.load(lambda q, tid: refresh_threads(q, tid), [ui.search, ui.thread_id], ui.threads)
    ui.tab_chat.select(lambda q, tid: refresh_threads(q, tid), [ui.search, ui.thread_id], ui.threads)

    def meter(tid: int | None, num_ctx: Any) -> str:
        return views.context_meter_html(ctrl, tid, int(num_ctx) if num_ctx else None)

    def summarise_btn(tid: int | None, num_ctx: Any) -> Any:
        return gr.update(visible=views.needs_summary(ctrl, tid, int(num_ctx) if num_ctx else None))

    settings_out = [ui.model, ui.system, ui.temperature, ui.num_ctx, ui.think]

    def open_thread(tid: int | None) -> tuple[Any, ...]:
        return (views.chat_messages(ctrl, tid), tid, "", gr.update(visible=tid is not None), *_restore(ctrl, tid))

    # Delete/Export visibility is set by whoever opens, starts or ends a chat, never by a thread_id change:
    # a reply into a new chat sets thread_id mid-stream, and must not bring Delete back then.
    ui.threads.input(open_thread, ui.threads, [ui.chatbot, ui.thread_id, ui.chat_status, ui.thread_actions,
                                               *settings_out])
    for trigger in (ui.thread_id.change, ui.num_ctx.change):
        trigger(meter, [ui.thread_id, ui.num_ctx], ui.ctx_meter)
        trigger(summarise_btn, [ui.thread_id, ui.num_ctx], ui.summarise)

    async def think_for(model: str, current: str | None) -> Any:
        opts = await model_thinking_options(ctrl, model)
        return gr.update(choices=views.think_choices(opts), value=views.think_default(opts, current),
                         visible=bool(opts))

    ui.model.change(think_for, [ui.model, ui.think], ui.think)
    ui.model.change(lambda m: views.pull_status_md(ctrl, m), ui.model, ui.pull_status, show_progress="hidden")

    def delete(tid: int | None, q: str, ok: bool) -> tuple[Any, Any, Any, Any]:
        if tid is None or not ok:  # no chat open, or the user said Cancel
            return gr.update(), gr.update(), gr.update(), gr.update()
        attachments.remove(ctrl.store.delete_thread(tid))
        return [], None, refresh_threads(q, None), gr.update(visible=False)

    # Confirmed in the browser first. Not offered while a reply streams (send() hides it).
    ui.delete_chat.click(delete, [ui.thread_id, ui.search, ui.delete_ok],
                         [ui.chatbot, ui.thread_id, ui.threads, ui.thread_actions], show_progress="hidden",
                         js=ask_js("tid, q, ok", json.dumps("Delete this chat?"),
                                   json.dumps("Its messages and the files sent in it are deleted. You can't undo this."),
                                   json.dumps("Delete chat")))

    # ---- select mode: delete several chats, or all of them
    def chosen(q: str) -> list[tuple[str, int]]:
        return views.thread_choices(ctrl, q or "")

    def pick_mode(picking: bool, q: str) -> tuple[Any, ...]:
        on = not picking
        return (on, gr.update(value="Done" if on else "Select"), gr.update(visible=not on),
                gr.update(visible=on, choices=chosen(q) if on else [], value=[]), gr.update(visible=on))

    ui.pick_mode.click(pick_mode, [ui.picking, ui.search], [ui.picking, ui.pick_mode, ui.threads, ui.picks,
                                                             ui.pick_actions])

    def picked(ids: list[int] | None, q: str) -> tuple[Any, Any]:
        n, shown = len(ids or []), len(chosen(q))
        return (gr.update(value=f"Delete {n}" if n else "Delete", interactive=n > 0),
                gr.update(value="Select none" if n and n >= shown else "Select all"))

    ui.picks.change(picked, [ui.picks, ui.search], [ui.pick_delete, ui.pick_all], show_progress="hidden")

    def pick_all(ids: list[int] | None, q: str) -> Any:
        every = [tid for _, tid in chosen(q)]
        return gr.update(value=[] if every and set(ids or []) >= set(every) else every)

    ui.pick_all.click(pick_all, [ui.picks, ui.search], ui.picks)

    def after_delete(gone: set[int] | None, tid: int | None, q: str, num_ctx: Any, n: int) -> tuple[Any, ...]:
        """Leave select mode with the list read again; close the open chat if it was deleted."""
        closed = tid is not None and (gone is None or tid in gone)
        gr.Info(f"Deleted {n} chat{'' if n == 1 else 's'}.")
        return ([] if closed else gr.update(), None if closed else gr.update(),
                {**refresh_threads(q, None if closed else tid), "visible": True},
                gr.update(visible=False, choices=[], value=[]), gr.update(visible=False), False,
                gr.update(value="Select"), gr.update(visible=False) if closed else gr.update(),
                meter(None, num_ctx) if closed else gr.update(), gr.update(visible=False) if closed else gr.update())

    pick_outs = [ui.chatbot, ui.thread_id, ui.threads, ui.picks, ui.pick_actions, ui.picking, ui.pick_mode,
                 ui.thread_actions, ui.ctx_meter, ui.summarise]
    # Queued behind a reply that's still being written (one "chat-reply" at a time), so a chat isn't
    # deleted under it.
    after_reply = {"concurrency_id": "chat-reply", "concurrency_limit": 1, "show_progress": "hidden"}

    def delete_picked(ids: list[int] | None, tid: int | None, q: str, num_ctx: Any, ok: bool) -> tuple[Any, ...]:
        if not ok or not ids:
            return tuple(gr.update() for _ in pick_outs)
        attachments.remove(ctrl.store.delete_threads(ids))
        return after_delete({int(i) for i in ids}, tid, q, num_ctx, len(ids))

    ui.pick_delete.click(
        delete_picked, [ui.picks, ui.thread_id, ui.search, ui.num_ctx, ui.pick_ok], pick_outs, **after_reply,
        js=ask_js("ids, tid, q, num_ctx, ok",
                  "n === 1 ? 'Delete 1 chat?' : `Delete ${n} chats?`",
                  json.dumps("Their messages and the files sent in them are deleted. You can't undo this."),
                  "n === 1 ? 'Delete chat' : `Delete ${n} chats`", extra="const n = (ids || []).length;"))

    def delete_everything(tid: int | None, q: str, num_ctx: Any, ok: bool) -> tuple[Any, ...]:
        if not ok:
            return tuple(gr.update() for _ in pick_outs)
        n = ctrl.store.count_threads()
        attachments.remove(ctrl.store.delete_all_threads())
        return after_delete(None, tid, q, num_ctx, n)

    ui.pick_wipe.click(
        delete_everything, [ui.thread_id, ui.search, ui.num_ctx, ui.wipe_ok], pick_outs, **after_reply,
        js=ask_js("tid, q, num_ctx, ok", json.dumps("Delete all chats?"),
                  json.dumps("Every chat in your history, from here and from your apps, is deleted with the files "
                             "sent in it. You can't undo this."), json.dumps("Delete all chats")))

    def export(tid: int | None) -> Any:
        if tid is None:
            raise gr.Error("Open a chat first.")
        return str(export_thread(ctrl.store, tid, data_dir() / "exports"))

    fetch = ("() => { setTimeout(() => { const el = document.querySelector('#cb-download');"
             " (el?.tagName === 'BUTTON' ? el : el?.querySelector('button'))?.click(); }, 60); }")
    ui.export_chat.click(export, ui.thread_id, ui.download).success(None, None, None, js=fetch)

    def export_everything() -> Any:
        if not ctrl.store.list_threads(limit=1):
            raise gr.Error("There are no chats to export yet.")
        return str(export_all(ctrl.store, data_dir() / "exports"))

    ui.export_all.click(export_everything, None, ui.download).success(None, None, None, js=fetch)

    ui.demo.load(lambda: ctrl.settings.default_model, None, ui.model)  # what's saved now, not at server start

    ui.preset.change(lambda p: SYSTEM_PRESETS.get(p, ""), ui.preset, ui.system)
    for comp in (ui.num_ctx, ui.model):
        comp.change(lambda m, c: views.fit_warning(ctrl, m, int(c) if c else None), [ui.model, ui.num_ctx],
                    ui.fit_note)

    def options(model: str, system: str, temperature: float, num_ctx: Any, think: str | None) -> ChatOptions:
        return ChatOptions((model or ctrl.settings.default_model).strip(), system or "", float(temperature),
                           int(num_ctx) if num_ctx else None, think or None)

    async def reply(history: list, tid: int | None, text: str, files: list[dict[str, Any]], opts: ChatOptions,
                    num_ctx: Any, search: str):
        """Stream one reply into the chat; ``history`` already ends with your message.

        Yields (chatbot, thread_id, composer, status, chat list, meter, chat actions, summarise button).
        """
        keep = gr.update()
        hidden = gr.update(visible=False)  # no Delete, Export or Summarise while a reply streams into the chat
        yield history, tid, EMPTY_MSG, "", keep, keep, hidden, hidden
        thinking_idx: int | None = None
        answer_idx: int | None = None
        thought, answer = "", ""  # raw text; the Chatbot gets the escaped form
        status = ""
        sent = 0.0  # when the browser last got the reply: tokens are sent in batches, not one by one

        def render() -> None:
            if thinking_idx is not None:
                history[thinking_idx]["content"] = views.safe_md(thought)
            if answer_idx is not None:
                history[answer_idx]["content"] = views.safe_md(answer)

        async for ev in stream_chat(ctrl, tid, text, opts, files):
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
                status = ""
            elif ev.kind == "content":
                if thinking_idx is not None:
                    history[thinking_idx]["metadata"]["status"] = "done"
                if answer_idx is None:
                    history.append({"role": "assistant", "content": ""})
                    answer_idx = len(history) - 1
                answer += ev.text
                status = ""
            elif ev.kind == "done":
                tok = ev.stats.get("tok_per_s")
                status = views.safe_md(f"{opts.model} · {tok:.1f} tokens/s" if tok else opts.model)
            elif ev.kind == "warning":
                status = f"{status}  \n⚠ {views.safe_md(ev.text)}" if status else f"⚠ {views.safe_md(ev.text)}"
            elif ev.kind == "error":
                status = f"⚠ {views.safe_md(ev.text)}"
            now = time.monotonic()
            if ev.kind in ("thinking", "content") and now - sent < STREAM_EVERY_S:
                continue
            sent = now
            render()
            yield history, tid, keep, status, keep, keep, keep, keep
        render()
        if thinking_idx is not None:
            history[thinking_idx]["metadata"]["status"] = "done"
        yield (history, tid, keep, status, refresh_threads(search, tid), meter(tid, num_ctx),
               gr.update(visible=tid is not None), summarise_btn(tid, num_ctx))

    async def send(msg: dict | None, history: list, tid: int | None, model: str, system: str, temperature: float,
                   num_ctx: int, think: str | None, search: str):
        msg = msg or {}
        text = (msg.get("text") or "").strip()
        uploads = [f if isinstance(f, str) else f.get("path") for f in msg.get("files") or []]
        if not text and not uploads:
            return
        try:
            files = attachments.save(u for u in uploads if u)
        except (attachments.AttachmentError, OSError) as exc:  # the composer keeps the message to fix
            keep = gr.update()
            yield keep, keep, keep, f"⚠ {views.safe_md(str(exc))}", keep, keep, keep, keep
            return
        history = [*history, *attachments.chatbot_entries(views.safe_md(text), files)]
        async for out in reply(history, tid, text, files, options(model, system, temperature, num_ctx, think),
                               num_ctx, search):
            yield out

    def _turn(tid: int, index: Any) -> int:
        n = views.user_turn_at(ctrl, tid, index)
        if n is None:
            raise LookupError("That message isn't in this chat any more")
        return n

    async def retry(history: list, tid: int | None, model: str, system: str, temperature: float, num_ctx: int,
                    think: str | None, search: str, data: gr.RetryData):
        """The retry button on the last reply: answer the same message again, with the settings shown now."""
        if tid is None:
            return
        try:
            msg = prepare_retry(ctrl, tid, _turn(tid, data.index))
        except LookupError as exc:
            raise views.err(exc) from None
        base = views.chat_messages(ctrl, tid)
        async for out in reply(base, tid, msg.content, msg.files, options(model, system, temperature, num_ctx,
                                                                           think), num_ctx, search):
            yield out

    async def edit(history: list, tid: int | None, model: str, system: str, temperature: float, num_ctx: int,
                   think: str | None, search: str, data: gr.EditData):
        """Your edited message replaces it and everything after it, and is sent again."""
        if tid is None:
            return
        try:
            old = prepare_edit(ctrl, tid, _turn(tid, data.index))
        except LookupError as exc:
            raise views.err(exc) from None
        text = _text_of(data.value).strip()
        base = views.chat_messages(ctrl, tid)
        base += attachments.chatbot_entries(views.safe_md(text), old.files)
        async for out in reply(base, tid, text, old.files, options(model, system, temperature, num_ctx, think),
                               num_ctx, search):
            yield out

    async def summarise(history: list, tid: int | None, model: str, system: str, temperature: float, num_ctx: int,
                        think: str | None, search: str):
        """Summarise this chat and open a new one that starts from the summary."""
        if tid is None:
            return
        keep, hidden = gr.update(), gr.update(visible=False)
        opts = options(model, system, temperature, num_ctx, think)
        shown: list[dict[str, Any]] = [{"role": "assistant", "content": ""}]
        text, new_tid, status = "", None, ""
        sent = 0.0
        async for ev in stream_summary(ctrl, tid, opts):
            if ev.kind == "status":
                status = views.safe_md(ev.text)
            elif ev.kind == "content":
                text += ev.text
                status = "Writing the summary..."
            elif ev.kind == "thread":
                new_tid = ev.thread_id
                continue
            elif ev.kind == "error":
                yield keep, tid, keep, f"⚠ {views.safe_md(ev.text)}", keep, keep, keep, summarise_btn(tid, num_ctx)
                return
            now = time.monotonic()
            if ev.kind == "content" and now - sent < STREAM_EVERY_S:
                continue
            sent = now
            if text:
                shown[0]["content"] = views.safe_md(text)
            yield (shown if text else keep), tid, keep, status, keep, keep, hidden, hidden
        if text:
            shown[0]["content"] = views.safe_md(text)
        if new_tid is None:
            return
        yield (views.chat_messages(ctrl, new_tid), new_tid, keep,
               "Started a new chat from the summary. The earlier chat is still in the list.",
               refresh_threads(search, new_tid), meter(new_tid, num_ctx), gr.update(visible=True),
               summarise_btn(new_tid, num_ctx))

    settings_in = [ui.model, ui.system, ui.temperature, ui.num_ctx, ui.think, ui.search]
    outputs = [ui.chatbot, ui.thread_id, ui.msg, ui.chat_status, ui.threads, ui.ctx_meter, ui.thread_actions,
               ui.summarise]
    # One reply at a time, whichever way it was asked for: the GPU's Ollama answers one request at a time anyway,
    # and a retry must not cut a chat while another reply is still being saved into it.
    # No Gradio progress marks (spinners, timers, frames) on the chat list, message box and context meter:
    # the reply shows its own progress in the chat (the Thinking spinner) and the Stop button.
    one = {"concurrency_id": "chat-reply", "concurrency_limit": 1, "show_progress": "hidden"}
    replies = [
        ui.msg.submit(send, [ui.msg, ui.chatbot, ui.thread_id, *settings_in], outputs, **one),
        ui.chatbot.retry(retry, [ui.chatbot, ui.thread_id, *settings_in], outputs, **one),
        ui.chatbot.edit(edit, [ui.chatbot, ui.thread_id, *settings_in], outputs, **one),
        ui.summarise.click(summarise, [ui.chatbot, ui.thread_id, *settings_in], outputs, **one),
    ]
    # New chat stops the reply: otherwise the screen looks like a fresh chat while the old reply streams on.
    # (The cancel has to sit on the listener that runs: one with no function never reaches the server.)
    ui.new_chat.click(lambda q: ([], None, refresh_threads(q, None), "", "chat", gr.Tabs(selected="chat"),
                                 gr.update(visible=False), gr.update(visible=False)),
                      ui.search, [ui.chatbot, ui.thread_id, ui.threads, ui.chat_status, ui.nav, ui.tabs,
                                  ui.thread_actions, ui.summarise], cancels=replies).then(
        # The cancelled reply's last update can land after the clear above: clear once more after it.
        lambda: ([], None, ""), None, [ui.chatbot, ui.thread_id, ui.chat_status], show_progress="hidden")
    # The Chatbot's own Clear button: start a new chat (the cleared one stays in the list), not a blank screen
    # that still sends into the old chat.
    ui.chatbot.clear(lambda q: (None, refresh_threads(q, None), "", gr.update(visible=False), gr.update(visible=False)),
                     ui.search, [ui.thread_id, ui.threads, ui.chat_status, ui.thread_actions, ui.summarise],
                     cancels=replies)
    ui.msg.stop(lambda tid, q: (refresh_threads(q, tid), gr.update(visible=tid is not None)),
                [ui.thread_id, ui.search], [ui.threads, ui.thread_actions], cancels=replies)

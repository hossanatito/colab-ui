"""Chat from the dashboard: one turn, streamed, saved to history.

The dashboard calls Ollama directly through the controller (no API key, no
proxy hop). The GPU is started if needed (a dashboard request always may), a
missing model is pulled first, and the reply is saved even if the user stops
it half-way.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import httpx

from . import attachments
from .backends.base import BackendError, RuntimeGone
from .catalog.fit import DEFAULT_CONTEXT
from .proxy.wake import WakeFailed, WakeRefused

if TYPE_CHECKING:
    from .controller import AppController
    from .store.db import Message

log = logging.getLogger(__name__)

UI_SOURCE = "ui"
UI_CLIENT = "Dashboard"
WAKE_WAIT_S = 900.0
CHAT_TIMEOUT = httpx.Timeout(connect=20.0, read=600.0, write=60.0, pool=20.0)

SYSTEM_PRESETS = {
    "None": "",
    "Helpful assistant": "You are a helpful, concise assistant.",
    "Coding assistant": "You are an expert software engineer. Answer with working code and brief explanations.",
    "Explain simply": "Explain things in plain language, with short sentences and concrete examples.",
}


@dataclass
class ChatOptions:
    model: str
    system: str = ""
    temperature: float | None = None
    num_ctx: int | None = None
    # False/None: don't ask for thinking; True or "on": thinking on; "off": ask the model not to think;
    # "low" / "medium" / "high": a thinking budget, for models that take one (gpt-oss).
    think: bool | str | None = False


THINK_LEVELS = ("low", "medium", "high")


def think_value(think: bool | str | None) -> bool | str | None:
    """What goes in Ollama's ``think`` field, or None to leave it out."""
    if think is True or think == "on":
        return True
    if think == "off":
        return False
    if isinstance(think, str) and think in THINK_LEVELS:
        return think
    return None


def thinking_options(model: str | None, capabilities: tuple[str, ...] | list[str] | None) -> list[str]:
    """The thinking settings ``model`` accepts: levels, on/off, or none.

    ``capabilities`` comes from the catalog or Ollama's /api/show; None means unknown (a tag that isn't in
    the catalog and no GPU to ask), which offers on/off: a model that can't think is retried without it.
    """
    family = (model or "").split(":", 1)[0].split("/")[-1].lower()
    if capabilities is not None and "thinking" not in capabilities:
        return []
    if family.startswith("gpt-oss"):
        return list(THINK_LEVELS)  # gpt-oss always thinks; Ollama takes a budget, not on/off
    return ["off", "on"]


@dataclass
class ChatEvent:
    """One update for the UI. ``kind`` says which field changed."""

    kind: Literal["status", "thread", "thinking", "content", "done", "warning", "error", "retry-pull",
                  "retry-no-think"]
    text: str = ""
    thread_id: int | None = None
    stats: dict[str, Any] = field(default_factory=dict)


def _messages_for(ctrl: AppController, thread_id: int, system: str) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system}] if system.strip() else []
    for m in ctrl.store.messages(thread_id):
        if m.role in ("user", "assistant", "system", "tool") and (m.content or m.role == "user"):
            msg: dict[str, Any] = {"role": m.role, "content": m.content}
            if files := m.files:
                msg["content"], images = attachments.for_model(m.content, files)
                if images:
                    msg["images"] = images
            msgs.append(msg)
    return msgs


def options_dict(opts: ChatOptions) -> dict[str, Any]:
    """What a chat remembers about how it was last sent (restored when it's opened again)."""
    return {"model": opts.model, "system": opts.system, "temperature": opts.temperature, "num_ctx": opts.num_ctx,
            "think": opts.think}


def nth_user_message(ctrl: AppController, thread_id: int, n: int) -> Message | None:
    users = [m for m in ctrl.store.messages(thread_id) if m.role == "user"]
    return users[n] if 0 <= n < len(users) else None


def prepare_retry(ctrl: AppController, thread_id: int, n: int) -> Message:
    """Regenerate the reply to the chat's ``n``-th message from you: drop everything after that message."""
    msg = nth_user_message(ctrl, thread_id, n)
    if msg is None:
        raise LookupError("That message isn't in this chat any more")
    after = [m.id for m in ctrl.store.messages(thread_id) if m.id > msg.id]
    if after:
        ctrl.store.delete_messages_from(thread_id, after[0])
    return msg


def prepare_edit(ctrl: AppController, thread_id: int, n: int) -> Message:
    """Edit and resend the ``n``-th message from you: drop it and everything after it (its files are kept
    for the resend)."""
    msg = nth_user_message(ctrl, thread_id, n)
    if msg is None:
        raise LookupError("That message isn't in this chat any more")
    ctrl.store.delete_messages_from(thread_id, msg.id)
    return msg


async def ensure_gpu(ctrl: AppController, model: str | None, num_ctx: int | None = None) -> AsyncIterator[ChatEvent]:
    if ctrl.runtime.ready:
        return
    yield ChatEvent("status", "Starting the GPU (usually 2-4 minutes)...")
    await ctrl.wake.ensure_ready(UI_CLIENT, model=model, from_ui=True, wait_s=WAKE_WAIT_S, num_ctx=num_ctx)


async def stream_chat(ctrl: AppController, thread_id: int | None, user_text: str, opts: ChatOptions,
                      files: Sequence[dict[str, Any]] = ()) -> AsyncIterator[ChatEvent]:
    """Send ``user_text`` (and saved ``files``, see :mod:`attachments`) in ``thread_id`` (a new thread if
    None) and stream the reply."""
    if any(f.get("kind") == "image" for f in files):
        caps = await model_capabilities(ctrl, opts.model)
        if caps is not None and "vision" not in caps:
            yield ChatEvent("error", f"{opts.model} can't read images. Choose a model with vision (in the GPUs & "
                                     "Models list) or send the message without them.", thread_id)
            return
    if thread_id is None or ctrl.store.get_thread(thread_id) is None:
        title = user_text or (files[0].get("name", "") if files else "")
        thread_id = ctrl.store.create_thread(title, source=UI_SOURCE, model=opts.model)
    yield ChatEvent("thread", thread_id=thread_id)
    ctrl.store.set_thread_settings(thread_id, options_dict(opts))
    previous = ctrl.store.messages(thread_id)[-1:]
    if not (previous and previous[0].role == "user" and previous[0].content == user_text
            and [f["path"] for f in previous[0].files] == [f["path"] for f in files]):
        # A resend after the GPU failed to start (or a reply stopped before any text) mustn't store it twice.
        ctrl.store.add_message(thread_id, "user", user_text, model=opts.model, attachments=files)

    try:
        async for ev in ensure_gpu(ctrl, opts.model, opts.num_ctx):
            yield ev
    except (WakeRefused, WakeFailed) as exc:
        yield ChatEvent("error", f"The GPU didn't start: {exc}", thread_id)
        return
    except TimeoutError:
        yield ChatEvent("error", "The GPU is taking unusually long to start. Check the top bar.", thread_id)
        return

    # In a worker thread: a chat's images are read and base64-encoded again for every turn (up to 20 MB each).
    messages = await asyncio.to_thread(_messages_for, ctrl, thread_id, opts.system)
    body: dict[str, Any] = {"model": opts.model, "messages": messages, "stream": True}
    options = {k: v for k, v in (("temperature", opts.temperature), ("num_ctx", opts.num_ctx)) if v is not None}
    if options:
        body["options"] = options
    if (think := think_value(opts.think)) is not None:
        body["think"] = think

    content: list[str] = []
    thinking: list[str] = []
    stats: dict[str, Any] = {}
    status, error = None, None
    started = time.perf_counter()
    first: float | None = None
    with ctrl.activity.active():
        try:
            for _attempt in range(3):
                retry = None
                async with contextlib.aclosing(_one_request(ctrl, body)) as events:
                    async for ev in events:
                        if ev.kind in ("retry-pull", "retry-no-think"):
                            retry = ev.kind
                            break
                        ctrl.activity.touch()  # still producing: not idle, not stalled
                        if ev.kind in ("thinking", "content") and first is None:
                            first = time.perf_counter()
                        if ev.kind == "thinking":
                            thinking.append(ev.text)
                        elif ev.kind == "content":
                            content.append(ev.text)
                        elif ev.kind == "done":
                            stats, status = ev.stats, 200
                        yield ChatEvent(ev.kind, ev.text, thread_id, ev.stats)
                        if ev.kind == "done" and (warn := context_warning(ev.stats, opts.num_ctx)):
                            yield ChatEvent("warning", warn, thread_id)
                if retry is None:
                    break
                if retry == "retry-no-think":
                    asked = body.pop("think", None)
                    if asked:
                        yield ChatEvent("status", f"{opts.model} doesn't support thinking; answering without it.",
                                        thread_id)
                    continue
                yield ChatEvent("status", f"Downloading {opts.model} to the GPU...", thread_id)
                try:
                    async for p in ctrl.pull_model(opts.model, opts.num_ctx):
                        if p.get("total"):
                            pct = 100 * p.get("completed", 0) / p["total"]
                            yield ChatEvent("status", f"Downloading {opts.model}: {pct:.0f}%", thread_id)
                except BackendError as exc:
                    raise _ChatError(str(exc)) from exc
            else:
                raise _ChatError("Ollama kept refusing the request")
        except _ChatError as exc:
            error, status = str(exc), status or 500
            yield ChatEvent("error", error, thread_id)
        except (httpx.TransportError, RuntimeGone) as exc:
            error, status = f"Lost the connection to the GPU: {exc}", 502
            yield ChatEvent("error", error, thread_id)
        finally:
            # Save whatever arrived, including a reply the user stopped half-way.
            text = "".join(content)
            tok_s = stats.get("tok_per_s")
            if tok_s:
                ctrl.last_tok_s = tok_s
            if text or thinking:
                try:
                    ctrl.store.add_message(thread_id, "assistant", text, thinking="".join(thinking) or None,
                                           model=opts.model, eval_count=stats.get("eval_count"),
                                           eval_ms=stats.get("eval_ms"), prompt_tokens=stats.get("prompt_tokens"),
                                           ttft_ms=round((first - started) * 1000, 1) if first else None,
                                           tok_per_s=tok_s)
                except sqlite3.IntegrityError:  # the chat was deleted while it was answering
                    log.info("Chat %s was deleted mid-reply; the reply isn't saved", thread_id)
                    thread_id = None
            ctrl.store.log_request(method="POST", path="/api/chat", client=UI_CLIENT, model=opts.model,
                                   status=status or 499, duration_ms=round((time.perf_counter() - started) * 1000, 1),
                                   tok_per_s=stats.get("tok_per_s"), eval_count=stats.get("eval_count"),
                                   kind="chat", thread_id=thread_id, error=error)


def context_warning(stats: dict[str, Any], num_ctx: int | None) -> str | None:
    """Say so when a chat nears or passes its context window.

    Past it, Ollama quietly drops the oldest messages: the model forgets the start of the chat (and the
    system prompt) without any error. The last reply's prompt plus answer is what the next turn re-sends.
    """
    used = (stats.get("prompt_tokens") or 0) + (stats.get("eval_count") or 0)
    limit = num_ctx or DEFAULT_CONTEXT
    if not used or not limit:
        return None
    label = f"{limit // 1024}k" if limit >= 1024 else str(limit)
    if used >= 0.98 * limit:
        return (f"This chat no longer fits the {label}-token context: the model can't see its start any more. "
                "Summarise and continue starts a new chat from a summary, or raise Context under Parameters.")
    if used >= 0.85 * limit:
        return (f"This chat fills {100 * used / limit:.0f}% of the {label}-token context. Soon the model stops "
                "seeing its start: Summarise and continue starts a new chat from a summary, or raise Context "
                "under Parameters.")
    return None


SUMMARY_PROMPT = (
    "Write a summary of our conversation so far, so that it can be continued in a new chat that won't see any "
    "of the messages above. Keep every fact, decision, name, number, file, piece of code and open question that "
    "later turns may need. Use short notes under headings. Write only the summary.")
SUMMARY_NOTE = "Summary of the chat \u201c{title}\u201d, which was getting too long for the model to see whole:"


async def stream_summary(ctrl: AppController, thread_id: int, opts: ChatOptions) -> AsyncIterator[ChatEvent]:
    """Summarise a long chat and start a new one from the summary ("summarise and continue").

    Streams the summary as ``content`` events, then a ``thread`` event with the new chat (which keeps the old
    one's settings) and ``done``. The old chat is left as it is. Nothing is created if the summary fails.
    """
    old = ctrl.store.get_thread(thread_id)
    if old is None:
        yield ChatEvent("error", "That chat no longer exists.")
        return
    try:
        async for ev in ensure_gpu(ctrl, opts.model, opts.num_ctx):
            yield ev
    except (WakeRefused, WakeFailed, TimeoutError) as exc:
        yield ChatEvent("error", f"The GPU didn't start: {exc}")
        return
    messages = await asyncio.to_thread(_messages_for, ctrl, thread_id, opts.system)
    messages.append({"role": "user", "content": SUMMARY_PROMPT})
    body: dict[str, Any] = {"model": opts.model, "messages": messages, "stream": True,
                            "options": {"temperature": 0.2, **({"num_ctx": opts.num_ctx} if opts.num_ctx else {})}}
    if opts.think in THINK_LEVELS:  # a model that always thinks (gpt-oss): as little as it allows
        body["think"] = "low"
    elif think_value(opts.think) is not None:  # summarising needs no thinking
        body["think"] = False
    yield ChatEvent("status", f"Summarising \u201c{old.title}\u201d with {opts.model}...")
    parts: list[str] = []
    stats: dict[str, Any] = {}
    with ctrl.activity.active():
        try:
            for _attempt in range(2):
                retry = None
                async with contextlib.aclosing(_one_request(ctrl, body)) as events:
                    async for ev in events:
                        ctrl.activity.touch()
                        if ev.kind in ("retry-pull", "retry-no-think"):
                            retry = ev.kind
                            break
                        if ev.kind == "content":
                            parts.append(ev.text)
                            yield ChatEvent("content", ev.text)
                        elif ev.kind == "done":
                            stats = ev.stats
                if retry == "retry-no-think":
                    body.pop("think", None)
                    continue
                if retry == "retry-pull":
                    raise _ChatError(f"{opts.model} isn't on the GPU any more; send a message to download it.")
                break
        except _ChatError as exc:
            yield ChatEvent("error", str(exc))
            return
        except (httpx.TransportError, RuntimeGone) as exc:
            yield ChatEvent("error", f"Lost the connection to the GPU: {exc}")
            return
    summary = "".join(parts).strip()
    if not summary:
        yield ChatEvent("error", "The model returned an empty summary; the chat was left as it is.")
        return
    new_id = ctrl.store.create_thread(f"{old.title} (continued)", source=UI_SOURCE, model=opts.model)
    ctrl.store.set_thread_settings(new_id, options_dict(opts))
    ctrl.store.add_message(new_id, "assistant", f"{SUMMARY_NOTE.format(title=old.title)}\n\n{summary}",
                           model=opts.model, eval_count=stats.get("eval_count"), eval_ms=stats.get("eval_ms"),
                           tok_per_s=stats.get("tok_per_s"))
    yield ChatEvent("thread", thread_id=new_id)
    yield ChatEvent("done", thread_id=new_id, stats=stats)


class _ChatError(Exception):
    pass


async def _one_request(ctrl: AppController, body: dict[str, Any]) -> AsyncIterator[ChatEvent]:
    async with ctrl.runtime.client(timeout=CHAT_TIMEOUT) as client:  # type: ignore[arg-type]
        async with client.stream("POST", "/api/chat", json=body) as resp:
            if resp.status_code != 200:
                raw = (await resp.aread()).decode("utf-8", "replace")
                try:
                    msg = json.loads(raw).get("error", raw)
                except ValueError:
                    msg = raw
                if resp.status_code == 404 and "not found" in msg:
                    yield ChatEvent("retry-pull")
                    return
                if "does not support thinking" in msg and "think" in body:
                    yield ChatEvent("retry-no-think")
                    return
                raise _ChatError(f"Ollama: {msg}")
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    part = json.loads(line)
                except ValueError:
                    continue
                if part.get("error"):
                    raise _ChatError(f"Ollama: {part['error']}")
                m = part.get("message") or {}
                if m.get("thinking"):
                    yield ChatEvent("thinking", m["thinking"])
                if m.get("content"):
                    yield ChatEvent("content", m["content"])
                if part.get("done"):
                    yield ChatEvent("done", stats=_stats(part))


def _stats(part: dict[str, Any]) -> dict[str, Any]:
    n, ns = part.get("eval_count"), part.get("eval_duration")
    return {"eval_count": n, "eval_ms": ns / 1e6 if ns else None, "prompt_tokens": part.get("prompt_eval_count"),
            "tok_per_s": round(n / (ns / 1e9), 1) if n and ns else None, "done_reason": part.get("done_reason")}


async def model_thinking_options(ctrl: AppController, model: str | None) -> list[str]:
    """:func:`thinking_options` for ``model``: from the catalog, else from the GPU's Ollama when one runs."""
    model = (model or "").strip()
    if not model:
        return []
    return thinking_options(model, await model_capabilities(ctrl, model))


async def model_capabilities(ctrl: AppController, model: str) -> tuple[str, ...] | list[str] | None:
    """What ``model`` can do ("vision", "thinking", "tools", ...): Ollama's answer when a GPU runs, else the
    catalog's; None when neither knows."""
    entry = ctrl.catalog.model(model)
    caps: tuple[str, ...] | list[str] | None = entry.capabilities if entry and entry.capabilities else None
    if ctrl.runtime.ready:  # the model on the GPU is the truth (the catalog can be out of date)
        try:
            async with ctrl.runtime.client(timeout=httpx.Timeout(5.0)) as client:  # type: ignore[arg-type]
                r = await client.post("/api/show", json={"model": model})
            if r.status_code == 200 and isinstance(r.json().get("capabilities"), list):
                caps = r.json()["capabilities"]
        except (httpx.HTTPError, RuntimeGone, ValueError) as exc:
            log.debug("Couldn't read %s's capabilities: %s", model, exc)
    return caps

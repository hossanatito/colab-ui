"""Export a chat thread to Markdown (PRD FR-6.2)."""

from __future__ import annotations

import re
import time
from pathlib import Path

from .db import HistoryStore

_ROLE_HEADINGS = {"user": "You", "assistant": "Assistant", "system": "System prompt", "tool": "Tool"}


def thread_to_markdown(store: HistoryStore, thread_id: int) -> str:
    thread = store.get_thread(thread_id)
    if thread is None:
        raise KeyError(f"thread {thread_id} not found")
    lines = [f"# {thread.title}", ""]
    meta = [f"Started {time.strftime('%Y-%m-%d %H:%M', time.localtime(thread.created_at))}"]
    if thread.model:
        meta.append(f"model `{thread.model}`")
    if thread.source != "ui":
        meta.append(f"from {thread.source}")
    lines += [f"_{' · '.join(meta)}_", ""]
    for m in store.messages(thread_id):
        heading = _ROLE_HEADINGS.get(m.role, m.role.title())
        if m.role == "assistant" and m.model and m.model != thread.model:
            heading += f" ({m.model})"
        lines += [f"## {heading}", ""]
        if m.thinking:
            lines += ["<details><summary>Thinking</summary>", "", m.thinking.strip(), "", "</details>", ""]
        lines += [m.content.strip(), ""]
        if m.role == "assistant" and m.tok_per_s:
            lines += [f"<sub>{m.eval_count or '?'} tokens · {m.tok_per_s:.1f} tok/s</sub>", ""]
    return "\n".join(lines).rstrip() + "\n"


_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                     *(f"LPT{i}" for i in range(1, 10))}


def safe_filename(title: str, default: str = "chat") -> str:
    """A filename Windows will accept: no forbidden characters, no reserved device names."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip().rstrip(". ")
    name = re.sub(r"\s+", " ", name)[:80].strip() or default
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        name = "_" + name
    return name + ".md"


def export_thread(store: HistoryStore, thread_id: int, folder: Path) -> Path:
    thread = store.get_thread(thread_id)
    if thread is None:
        raise KeyError(f"thread {thread_id} not found")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe_filename(thread.title)
    n = 2
    while path.exists():
        path = folder / safe_filename(f"{thread.title} ({n})")
        n += 1
    path.write_text(thread_to_markdown(store, thread_id), encoding="utf-8")
    return path

"""Export a chat thread to Markdown (PRD FR-6.2), or every chat to one zip file."""

from __future__ import annotations

import dataclasses
import json
import re
import time
import zipfile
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
        for f in m.files:
            lines += [f"_Attached: {f.get('name') or Path(f['path']).name}_", ""]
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


def export_all(store: HistoryStore, folder: Path) -> Path:
    """Every chat in one zip: a Markdown file per chat, ``chats.json`` with everything stored (thinking,
    speeds, settings), and the files sent in the chats under ``attachments/``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"gc-labs-chats-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    threads = store.all_threads()
    dump = []
    used_names: set[str] = set()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for t in threads:
            name, n = safe_filename(t.title), 2
            while name.lower() in used_names:
                name, n = safe_filename(f"{t.title} ({n})"), n + 1
            used_names.add(name.lower())
            z.writestr(f"chats/{name}", thread_to_markdown(store, t.id))
            messages = []
            for m in store.messages(t.id):
                d = dataclasses.asdict(m)
                d.pop("attachments", None)
                d["files"] = [{"name": f.get("name"), "kind": f.get("kind"), "file": _zip_name(f["path"])}
                              for f in m.files]
                messages.append(d)
            dump.append({**dataclasses.asdict(t), "settings": store.thread_settings(t.id), "markdown": f"chats/{name}",
                         "messages": messages})
        for p in dict.fromkeys(store.attachment_paths()):
            if Path(p).is_file():
                z.write(p, _zip_name(p))
        z.writestr("chats.json", json.dumps({"exported_at": time.time(), "chats": dump}, ensure_ascii=False,
                                            indent=1))
    return path


def _zip_name(path: str) -> str:
    """Where a sent file goes in the zip: its folder (unique) and name, as stored."""
    p = Path(path)
    return f"attachments/{p.parent.name}/{p.name}"

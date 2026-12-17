"""Files sent with a chat message: images for vision models, and text files read into the message.

Each file is copied into the data folder (``attachments/``) when it is sent, so the chat still shows it
and can send it again on later turns after Gradio's upload folder is cleaned. Images go to Ollama as
base64 in the message's ``images``; a text file's contents are added to the message text the model sees,
while the chat shows only the file's name.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import shutil
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .config import data_dir
from .store.export import safe_filename

log = logging.getLogger(__name__)

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_TEXT_BYTES = 512 * 1024  # about 130k tokens: more than a chat context holds anyway
# What the composer's file picker offers; anything else is checked for being text when it arrives.
PICKER_TYPES = [*sorted(IMAGE_TYPES), ".txt", ".md", ".py", ".js", ".ts", ".json", ".csv", ".tsv", ".yaml",
                ".yml", ".toml", ".xml", ".html", ".css", ".sql", ".sh", ".ps1", ".bat", ".c", ".h", ".cpp",
                ".cs", ".java", ".go", ".rs", ".rb", ".php", ".kt", ".swift", ".log", ".ini", ".cfg"]


class AttachmentError(ValueError):
    """A file that can't be sent: too big, or neither an image nor text."""


def attachments_dir() -> Path:
    path = data_dir() / "attachments"
    path.mkdir(parents=True, exist_ok=True)
    return path


def kind_of(path: Path) -> str:
    """'image' or 'text'; raises :class:`AttachmentError` for anything else."""
    size = path.stat().st_size
    if path.suffix.lower() in IMAGE_TYPES:
        if size > MAX_IMAGE_BYTES:
            raise AttachmentError(f"{path.name} is larger than {MAX_IMAGE_BYTES // 2**20} MB")
        return "image"
    if size > MAX_TEXT_BYTES:
        raise AttachmentError(f"{path.name} is larger than {MAX_TEXT_BYTES // 1024} KB; attach a smaller part of it")
    data = path.read_bytes()
    if b"\x00" in data[:8192]:
        raise AttachmentError(f"{path.name} isn't text or an image. PDFs and Office files aren't supported: "
                              "paste their text instead.")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            data.decode("utf-16")
        except UnicodeDecodeError:
            raise AttachmentError(f"{path.name} isn't readable text (UTF-8 or UTF-16)") from None
    return "text"


def save(uploads: Iterable[str | Path], folder: Path | None = None) -> list[dict[str, Any]]:
    """Check and copy uploaded files into the attachments folder. Nothing is kept if one is refused."""
    checked = []
    for upload in uploads:
        src = Path(upload)
        name = src.name
        checked.append((src, name, kind_of(src)))
    folder = folder or attachments_dir()
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for src, name, kind in checked:
        stem = safe_filename(Path(name).stem, "file").removesuffix(".md")
        dest = folder / uuid.uuid4().hex[:12] / f"{stem}{src.suffix.lower()}"  # its own folder: the name shows
        dest.parent.mkdir()
        shutil.copyfile(src, dest)
        out.append({"path": str(dest), "name": name, "kind": kind})
    return out


def remove(paths: Iterable[str], folder: Path | None = None) -> None:
    """Delete saved attachment files (after their chat is deleted). Only files inside the folder."""
    root = (folder or attachments_dir()).resolve()
    for p in paths:
        path = Path(p).resolve()
        if path.parent.parent != root:
            continue
        try:
            path.unlink(missing_ok=True)
            path.parent.rmdir()
        except OSError as exc:
            log.debug("Couldn't delete %s: %s", path, exc)


def read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-16", errors="replace")


def for_model(text: str, files: Sequence[dict[str, Any]]) -> tuple[str, list[str]]:
    """The message text with text files appended, and the images as base64, for Ollama."""
    images: list[str] = []
    parts = [text]
    for f in files:
        path = Path(f["path"])
        try:
            if f.get("kind") == "image":
                images.append(base64.b64encode(path.read_bytes()).decode("ascii"))
            else:
                fence = "````" if "```" in (body := read_text(path)) else "```"
                parts.append(f"Attached file {f.get('name') or path.name}:\n{fence}\n{body.rstrip()}\n{fence}")
        except OSError as exc:
            parts.append(f"(The attached file {f.get('name') or path.name} is missing: {exc.strerror})")
    return "\n\n".join(p for p in parts if p), images


def chatbot_entries(text: str, files: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Your message as Chatbot messages: one per file (shown as an image or a file chip), then the text.

    Separate, not grouped into one message: Gradio's Chatbot can't edit a message that mixes text and files.
    """
    out: list[dict[str, Any]] = []
    for f in files:
        mime = mimetypes.guess_type(f["path"])[0] or "text/plain"
        out.append({"role": "user", "content": {"path": f["path"], "mime_type": mime, "orig_name": f.get("name")}})
    if text or not files:
        out.append({"role": "user", "content": text})
    return out

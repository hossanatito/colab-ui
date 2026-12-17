"""Logging: rotating file in the data dir, console when attached, secrets redacted."""

from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler

from .config import logs_dir

# Things that must never reach a log file: Google access tokens, refresh tokens,
# bearer headers, our proxy API key (cob_...), and the Colab proxy token header.
_SECRET_PATTERNS = [
    (re.compile(r"ya29\.[0-9A-Za-z\-_\.]+"), "ya29.[REDACTED]"),
    (re.compile(r"1//[0-9A-Za-z\-_]{20,}"), "1//[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[^\s'\",]+"), r"\1[REDACTED]"),
    (re.compile(r"cob_[0-9A-Za-z\-_]{16,}"), "cob_[REDACTED]"),
    (re.compile(r"(?i)(x-colab-runtime-proxy-token['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(x-api-key['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(colab-runtime-proxy-token=)[^&\s'\"]+"), r"\1[REDACTED]"),
]


def redact(text: str) -> str:
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        clean = redact(msg)
        if clean != msg:
            record.msg, record.args = clean, None
        return True


class RedactingFormatter(logging.Formatter):
    """Redacts the finished line, so tracebacks and exception text (which a filter never sees) are clean too."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def setup_logging(level: int = logging.INFO, to_console: bool | None = None) -> None:
    root = logging.getLogger()
    if getattr(root, "_colab_bridge_configured", False):
        return
    root.setLevel(level)
    fmt = RedactingFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    redactor = RedactingFilter()

    file_handler = RotatingFileHandler(
        logs_dir() / "bridge.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    file_handler.addFilter(redactor)
    root.addHandler(file_handler)

    # pythonw.exe has no console: sys.stderr is None there.
    if to_console is None:
        to_console = sys.stderr is not None
    if to_console:
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        console.addFilter(redactor)
        root.addHandler(console)

    for noisy in ("httpx", "httpcore", "asyncssh", "websockets", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._colab_bridge_configured = True  # type: ignore[attr-defined]

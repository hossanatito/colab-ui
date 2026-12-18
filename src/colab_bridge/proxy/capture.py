"""Look at requests and replies as they pass through, without slowing them down.

* classify a request (chat / completion / embedding / pull / meta);
* name the client from its User-Agent ("Continue", "Cline", "openai-python", ...);
* tap the response stream to recover the reply text, thinking, token counts,
  time-to-first-token and tokens/second, for the history and the header bar.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Kind(StrEnum):
    CHAT = "chat"
    COMPLETION = "completion"  # plain generate / FIM / autocomplete
    EMBEDDING = "embedding"
    PULL = "pull"
    META = "meta"  # tags, version, show, ps, ...

    @property
    def is_inference(self) -> bool:
        """Needs a running GPU (and may wake one)."""
        return self in (Kind.CHAT, Kind.COMPLETION, Kind.EMBEDDING)

    @property
    def counts_as_activity(self) -> bool:
        return self.is_inference or self is Kind.PULL


_PATH_KINDS = {
    "/api/chat": Kind.CHAT,
    "/v1/chat/completions": Kind.CHAT,
    "/api/generate": Kind.COMPLETION,
    "/v1/completions": Kind.COMPLETION,
    "/api/embed": Kind.EMBEDDING,
    "/api/embeddings": Kind.EMBEDDING,
    "/v1/embeddings": Kind.EMBEDDING,
    "/api/pull": Kind.PULL,
}


def classify(path: str) -> Kind:
    return _PATH_KINDS.get(path.rstrip("/") or "/", Kind.META)


_CLIENTS = [  # (pattern in User-Agent, display name); first match wins
    (re.compile(r"continue", re.I), "Continue"),
    (re.compile(r"cline", re.I), "Cline"),
    (re.compile(r"roo-?code", re.I), "Roo Code"),
    (re.compile(r"open-?webui", re.I), "Open WebUI"),
    (re.compile(r"anythingllm", re.I), "AnythingLLM"),
    (re.compile(r"ollama-python", re.I), "ollama-python"),
    (re.compile(r"ollama-js", re.I), "ollama-js"),
    (re.compile(r"^(Async)?OpenAI/Python", re.I), "openai-python"),
    (re.compile(r"^(Async)?OpenAI/JS", re.I), "openai-js"),
    (re.compile(r"langchain", re.I), "LangChain"),
    (re.compile(r"^curl/", re.I), "curl"),
    (re.compile(r"PowerShell", re.I), "PowerShell"),
    (re.compile(r"vscode|Code/\d", re.I), "VS Code"),
    (re.compile(r"python-requests|python-httpx|aiohttp", re.I), "Python script"),
    (re.compile(r"Mozilla/", re.I), "Browser"),
]


def client_name(user_agent: str | None) -> str:
    if not user_agent:
        return "API client"
    for pattern, name in _CLIENTS:
        if pattern.search(user_agent):
            return name
    return user_agent.split("/")[0].strip()[:40] or "API client"


@dataclass
class RequestInfo:
    kind: Kind
    model: str | None = None
    stream: bool = True
    messages: list[dict[str, Any]] = field(default_factory=list)
    is_fim: bool = False  # fill-in-the-middle / autocomplete
    prompt: str | None = None  # /api/generate and /v1/completions
    openai: bool = False  # /v1/* (OpenAI-compatible: SSE streams, OpenAI-shaped errors)

    @property
    def save_as_chat(self) -> bool:
        return self.kind is Kind.CHAT and bool(self.messages)


def inspect_request(path: str, body: bytes, content_type: str | None) -> RequestInfo:
    kind = classify(path)
    openai = path.startswith("/v1/")
    info = RequestInfo(kind, stream=not openai, openai=openai)
    if not body or "json" not in (content_type or "application/json"):
        return info
    try:
        data = json.loads(body)
    except ValueError:
        return info
    if not isinstance(data, dict):
        return info
    model = data.get("model") or data.get("name")
    info.model = model if isinstance(model, str) else None
    # Ollama streams by default; OpenAI-style endpoints don't.
    info.stream = bool(data.get("stream", not openai))
    if isinstance(data.get("messages"), list):
        info.messages = [m for m in data["messages"] if isinstance(m, dict)]
    if isinstance(data.get("prompt"), str):
        info.prompt = data["prompt"]
    info.is_fim = kind is Kind.COMPLETION and bool(data.get("suffix") or data.get("raw"))
    return info


@dataclass
class TapResult:
    text: str = ""
    thinking: str = ""
    eval_count: int | None = None
    prompt_tokens: int | None = None
    eval_ms: float | None = None
    ttft_ms: float | None = None
    tok_per_s: float | None = None
    error: str | None = None
    tool_calls: list[str] = field(default_factory=list)  # names of the tools the model called, in order


class StreamTap:
    """Feed it the response bytes as they pass; ask for the result at the end.

    Handles Ollama NDJSON streams, OpenAI-style SSE streams and plain JSON bodies.
    Bounded: it never holds more than ``max_buffer`` bytes of an unparsed body.
    """

    def __init__(self, content_type: str | None, started: float, *, max_buffer: int = 4 << 20):
        ct = (content_type or "").lower()
        self.format = "sse" if "event-stream" in ct else "ndjson" if "ndjson" in ct else "json"
        self.started = started
        self.max_buffer = max_buffer
        self._buf = bytearray()  # grown in place: a long body arrives in many chunks
        self._overflow = False
        self._text: list[str] = []
        self._thinking: list[str] = []
        self._first: float | None = None
        self._last: float | None = None
        self._pieces = 0
        self._tools: dict[Any, str] = {}  # OpenAI streams a call's name once, keyed by its index
        self.r = TapResult()

    # ------------------------------------------------------------ feeding
    def feed(self, chunk: bytes, now: float) -> None:
        if self._overflow:
            return
        self._buf += chunk
        if self.format == "json":
            if len(self._buf) > self.max_buffer:
                self._overflow, self._buf = True, bytearray()
            return
        if b"\n" in chunk:  # one split per chunk, not one per line (a chunk can hold hundreds)
            *lines, rest = self._buf.split(b"\n")
            self._buf = bytearray(rest)
            for line in lines:
                self._line(line.decode("utf-8", errors="replace").strip(), now)
        if len(self._buf) > self.max_buffer:
            self._overflow, self._buf = True, bytearray()

    def _line(self, line: str, now: float) -> None:
        if not line:
            return
        if self.format == "sse":
            if not line.startswith("data:"):
                return
            line = line[5:].strip()
            if line == "[DONE]":
                return
        try:
            msg = json.loads(line)
        except ValueError:
            return
        if isinstance(msg, dict):
            self._message(msg, now)

    def _piece(self, text: str | None, thinking: str | None, now: float) -> None:
        if text:
            self._text.append(text)
        if thinking:
            self._thinking.append(thinking)
        if text or thinking:
            self._pieces += 1
            if self._first is None:
                self._first = now
            self._last = now

    def _message(self, msg: dict[str, Any], now: float) -> None:
        if "error" in msg:
            err = msg["error"]
            self.r.error = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            return
        if "choices" in msg:  # OpenAI style
            for choice in msg.get("choices") or []:
                part = choice.get("delta") or choice.get("message") or {}
                self._tool_calls(part.get("tool_calls"))
                self._piece(part.get("content") if isinstance(part.get("content"), str) else choice.get("text"),
                            part.get("reasoning") or part.get("reasoning_content"), now)
            if usage := msg.get("usage"):
                self.r.eval_count = usage.get("completion_tokens", self.r.eval_count)
                self.r.prompt_tokens = usage.get("prompt_tokens", self.r.prompt_tokens)
            return
        message = msg.get("message") or {}
        self._tool_calls(message.get("tool_calls"))
        self._piece(message.get("content") or msg.get("response"), message.get("thinking") or msg.get("thinking"),
                    now)
        if msg.get("done"):
            self.r.eval_count = msg.get("eval_count", self.r.eval_count)
            self.r.prompt_tokens = msg.get("prompt_eval_count", self.r.prompt_tokens)
            if msg.get("eval_duration"):
                self.r.eval_ms = msg["eval_duration"] / 1e6

    def _tool_calls(self, calls: Any) -> None:
        if not isinstance(calls, list):
            return
        for i, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            name = (call.get("function") or {}).get("name")
            key = call.get("index", call.get("id", f"n{len(self._tools)}-{i}"))
            if isinstance(name, str) and name and key not in self._tools:
                self._tools[key] = name

    # ------------------------------------------------------------ result
    def finish(self, now: float) -> TapResult:
        if self.format == "json" and self._buf and not self._overflow:
            try:
                msg = json.loads(self._buf)
                if isinstance(msg, dict):
                    self._message(msg, now)
            except ValueError:
                pass
        elif self._buf.strip() and not self._overflow:
            self._line(self._buf.decode("utf-8", errors="replace").strip(), now)
        self._buf = bytearray()
        r = self.r
        r.text, r.thinking = "".join(self._text), "".join(self._thinking)
        r.tool_calls = list(self._tools.values())
        if self._first is not None:
            r.ttft_ms = round((self._first - self.started) * 1000, 1)
        if r.eval_count and r.eval_ms:
            r.tok_per_s = round(r.eval_count / (r.eval_ms / 1000), 1)
        elif self._first is not None and self._last is not None and self._last > self._first:
            tokens = r.eval_count or self._pieces
            r.tok_per_s = round(max(tokens - 1, 1) / (self._last - self._first), 1)
        return r

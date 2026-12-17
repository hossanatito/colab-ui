"""A fake Ollama server for tests and UI development.

Speaks enough of the real API (native NDJSON streaming and OpenAI-style SSE)
for the proxy, chat tab and benchmark runner to be built and tested without
a GPU or a Google account. Replies are deterministic.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

NDJSON = "application/x-ndjson"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S.000000000Z", time.gmtime())


class FakeOllama:
    def __init__(self, token_delay: float = 0.0, models: list[str] | None = None):
        self.token_delay = token_delay
        self.models: set[str] = set(models or [])
        self.loaded: str | None = None
        self.requests: list[tuple[str, str]] = []  # (method, path) log for assertions
        self.last_chat: dict[str, Any] | None = None  # body of the latest /api/chat request
        self.loaded_ctx: int | None = None  # num_ctx of the latest generate or chat (None: the default)
        self.app = self._build()

    # ------------------------------------------------------------ helpers
    @staticmethod
    def reply_for(messages_or_prompt: Any) -> str:
        if isinstance(messages_or_prompt, list):
            msg = next((m for m in reversed(messages_or_prompt) if m.get("role") == "user"), {})
            last = msg.get("content", "")
            if n := len(msg.get("images") or ()):
                last += f" [{n} image{'s' if n > 1 else ''}]"
        else:
            last = str(messages_or_prompt or "")
        return f"Fake reply to: {last}".strip()

    @staticmethod
    def sees_images(model: str) -> bool:
        """As the catalog says for a model it knows, else guessed from the name."""
        from ..catalog.catalog import default_catalog

        entry = default_catalog().model(model)
        if entry is not None and entry.capabilities:
            return "vision" in entry.capabilities
        return any(k in model.lower() for k in ("vl", "gemma", "llava", "vision"))

    async def _tokens(self, text: str) -> AsyncIterator[str]:
        words = text.split(" ")
        for i, w in enumerate(words):
            if self.token_delay:
                await asyncio.sleep(self.token_delay)
            yield w if i == 0 else " " + w

    @staticmethod
    def _final_stats(n_tokens: int) -> dict[str, int]:
        # Pretend 50 tok/s generation and a 100 ms prompt eval.
        eval_ns = int(n_tokens / 50 * 1e9) or 1
        return {"total_duration": eval_ns + 150_000_000, "load_duration": 50_000_000,
                "prompt_eval_count": 12, "prompt_eval_duration": 100_000_000,
                "eval_count": n_tokens, "eval_duration": eval_ns}

    def _missing(self, model: str) -> JSONResponse | None:
        if model not in self.models:
            return JSONResponse({"error": f"model '{model}' not found"}, status_code=404)
        self.loaded = model
        return None

    # ------------------------------------------------------------ app
    def _build(self) -> FastAPI:
        app = FastAPI()
        fake = self

        @app.middleware("http")
        async def record(request: Request, call_next):  # type: ignore[no-untyped-def]
            fake.requests.append((request.method, request.url.path))
            return await call_next(request)

        @app.api_route("/", methods=["GET", "HEAD"])
        async def root() -> Response:
            return PlainTextResponse("Ollama is running")

        @app.get("/api/version")
        async def version() -> dict[str, str]:
            return {"version": "0.0.0-fake"}

        @app.get("/api/tags")
        async def tags() -> dict[str, Any]:
            return {"models": [{"name": m, "model": m, "modified_at": _now(), "size": 1_000_000,
                                "details": {"family": m.split(":")[0]}} for m in sorted(fake.models)]}

        @app.get("/api/ps")
        async def ps() -> dict[str, Any]:
            if not fake.loaded:
                return {"models": []}
            return {"models": [{"name": fake.loaded, "model": fake.loaded, "size": 2_000_000_000,
                                "size_vram": 2_000_000_000}]}

        @app.post("/api/show")
        async def show(request: Request) -> Response:
            body = await request.json()
            model = body.get("model") or body.get("name", "")
            if model not in fake.models:
                return JSONResponse({"error": f"model '{model}' not found"}, status_code=404)
            return JSONResponse({"details": {"family": model.split(":")[0], "parameter_size": "8B",
                                             "quantization_level": "Q4_K_M"},
                                 "capabilities": ["completion", "thinking",
                                                  *(["vision"] if fake.sees_images(model) else [])]})

        @app.post("/api/pull")
        async def pull(request: Request) -> Response:
            body = await request.json()
            model = body.get("model") or body.get("name", "")
            stream = body.get("stream", True)
            if model.startswith("missing"):
                return JSONResponse({"error": "pull model manifest: file does not exist"}, status_code=404)

            async def gen() -> AsyncIterator[bytes]:
                yield (json.dumps({"status": "pulling manifest"}) + "\n").encode()
                total = 1000
                for done in range(0, total + 1, 250):
                    if fake.token_delay:
                        await asyncio.sleep(fake.token_delay)
                    yield (json.dumps({"status": "pulling abc123", "digest": "sha256:abc123",
                                       "total": total, "completed": done}) + "\n").encode()
                for s in ("verifying sha256 digest", "writing manifest", "success"):
                    yield (json.dumps({"status": s}) + "\n").encode()
                fake.models.add(model)

            if not stream:
                async for _ in gen():
                    pass
                return JSONResponse({"status": "success"})
            return StreamingResponse(gen(), media_type=NDJSON)

        @app.delete("/api/delete")
        async def delete(request: Request) -> Response:
            body = await request.json()
            fake.models.discard(body.get("model") or body.get("name", ""))
            return Response(status_code=200)

        @app.post("/api/chat")
        async def chat(request: Request) -> Response:
            body = await request.json()
            fake.last_chat = body
            fake.loaded_ctx = (body.get("options") or {}).get("num_ctx")
            model = body.get("model", "")
            if err := fake._missing(model):
                return err
            text = fake.reply_for(body.get("messages", []))
            think = bool(body.get("think"))
            thinking = "Let me think about this." if think else ""
            stream = body.get("stream", True)
            n = len(text.split(" "))
            if not stream:
                msg: dict[str, Any] = {"role": "assistant", "content": text}
                if think:
                    msg["thinking"] = thinking
                return JSONResponse({"model": model, "created_at": _now(), "message": msg, "done": True,
                                     "done_reason": "stop", **fake._final_stats(n)})

            async def gen() -> AsyncIterator[bytes]:
                if think:
                    async for t in fake._tokens(thinking):
                        yield (json.dumps({"model": model, "created_at": _now(), "done": False,
                                           "message": {"role": "assistant", "content": "", "thinking": t}})
                               + "\n").encode()
                async for t in fake._tokens(text):
                    yield (json.dumps({"model": model, "created_at": _now(), "done": False,
                                       "message": {"role": "assistant", "content": t}}) + "\n").encode()
                yield (json.dumps({"model": model, "created_at": _now(), "done": True, "done_reason": "stop",
                                   "message": {"role": "assistant", "content": ""}, **fake._final_stats(n)})
                       + "\n").encode()

            return StreamingResponse(gen(), media_type=NDJSON)

        @app.post("/api/generate")
        async def generate(request: Request) -> Response:
            body = await request.json()
            fake.loaded_ctx = (body.get("options") or {}).get("num_ctx")
            model = body.get("model", "")
            if err := fake._missing(model):
                return err
            text = fake.reply_for(body.get("prompt", ""))
            n = len(text.split(" "))
            if not body.get("stream", True):
                return JSONResponse({"model": model, "response": text, "done": True, **fake._final_stats(n)})

            async def gen() -> AsyncIterator[bytes]:
                async for t in fake._tokens(text):
                    yield (json.dumps({"model": model, "response": t, "done": False}) + "\n").encode()
                yield (json.dumps({"model": model, "response": "", "done": True, **fake._final_stats(n)})
                       + "\n").encode()

            return StreamingResponse(gen(), media_type=NDJSON)

        @app.post("/api/embed")
        async def embed(request: Request) -> Response:
            body = await request.json()
            inputs = body.get("input", "")
            inputs = inputs if isinstance(inputs, list) else [inputs]
            return JSONResponse({"model": body.get("model"), "embeddings": [[0.1, 0.2, 0.3] for _ in inputs]})

        @app.get("/v1/models")
        async def v1_models() -> dict[str, Any]:
            return {"object": "list", "data": [{"id": m, "object": "model", "created": 0, "owned_by": "library"}
                                               for m in sorted(fake.models)]}

        @app.post("/v1/chat/completions")
        async def v1_chat(request: Request) -> Response:
            body = await request.json()
            model = body.get("model", "")
            if model not in fake.models:
                return JSONResponse({"error": {"message": f"model '{model}' not found", "type": "api_error"}},
                                    status_code=404)
            fake.loaded = model
            text = fake.reply_for(body.get("messages", []))
            n = len(text.split(" "))
            cid, created = "chatcmpl-fake", int(time.time())
            if not body.get("stream"):
                return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": model,
                                     "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant", "content": text}}],
                                     "usage": {"prompt_tokens": 12, "completion_tokens": n,
                                               "total_tokens": 12 + n}})

            async def gen() -> AsyncIterator[bytes]:
                async for t in fake._tokens(text):
                    chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                             "choices": [{"index": 0, "delta": {"role": "assistant", "content": t},
                                          "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                end = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                yield f"data: {json.dumps(end)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        return app


class FakeOllamaServer:
    """Runs :class:`FakeOllama` on a random loopback port inside the current event loop."""

    def __init__(self, fake: FakeOllama | None = None):
        self.fake = fake or FakeOllama()
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None
        self.port = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> str:
        config = uvicorn.Config(self.fake.app, host="127.0.0.1", port=0, log_level="warning", lifespan="off")
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._task = asyncio.create_task(self._server.serve())
        for _ in range(500):
            if self._server.started:
                break
            await asyncio.sleep(0.01)
        else:
            raise RuntimeError("fake Ollama server did not start")
        self.port = self._server.servers[0].sockets[0].getsockname()[1]
        return self.url

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await self._task
        self._server = self._task = None

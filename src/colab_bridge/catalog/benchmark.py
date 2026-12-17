"""The Guide tab's "Run 10 s speed test": measured tok/s next to the estimates."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from ..backends.base import BackendError

if TYPE_CHECKING:
    from ..controller import AppController

PROMPT = ("Write a detailed, multi-paragraph story about a lighthouse keeper who discovers a message in a "
          "bottle. Keep writing until you are told to stop.")


@dataclass(frozen=True)
class SpeedResult:
    model: str
    accelerator: str
    gpu_name: str
    tok_per_s: float
    ttft_ms: float | None
    tokens: int
    seconds: float

    def summary(self) -> str:
        ttft = f", first token after {self.ttft_ms / 1000:.1f} s" if self.ttft_ms else ""
        return (f"**{self.model}** on {self.gpu_name}: **{self.tok_per_s:.1f} tokens/s** "
                f"({self.tokens} tokens in {self.seconds:.1f} s{ttft}). Saved to your measured results.")


async def speed_test(ctrl: AppController, model: str, *, seconds: float = 10.0,
                     num_ctx: int | None = 8192) -> SpeedResult:
    """Generate for about ``seconds`` and measure. The model must already be on the GPU."""
    handle = ctrl.runtime.handle
    if handle is None or not ctrl.runtime.ready:
        raise BackendError("Start the GPU first.")
    body = {"model": model, "prompt": PROMPT, "stream": True,
            "options": {"num_predict": 4096, **({"num_ctx": num_ctx} if num_ctx else {})}}
    started = time.perf_counter()
    first = last = None
    pieces = 0
    eval_count = eval_ns = None
    with ctrl.activity.active():
        async with ctrl.runtime.client(timeout=httpx.Timeout(connect=20, read=300, write=30, pool=20)) as c:  # type: ignore[arg-type]
            async with c.stream("POST", "/api/generate", json=body) as r:
                if r.status_code != 200:
                    raise BackendError(f"Speed test failed: {(await r.aread()).decode(errors='replace')[:300]}")
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        part = json.loads(line)
                    except ValueError:
                        continue
                    if part.get("error"):
                        raise BackendError(f"Speed test failed: {part['error']}")
                    now = time.perf_counter()
                    if part.get("response") or part.get("thinking"):  # a thinking model's tokens count too
                        pieces += 1
                        first = first or now
                        last = now
                    if part.get("done"):
                        eval_count, eval_ns = part.get("eval_count"), part.get("eval_duration")
                        break
                    if first is not None and now - first >= seconds:
                        break  # closing the stream stops generation on the GPU
    if eval_count and eval_ns:
        tokens, tok_s = eval_count, eval_count / (eval_ns / 1e9)
    elif first is not None and last is not None and last > first:
        tokens, tok_s = pieces, (pieces - 1) / (last - first)
    else:
        raise BackendError("The model produced no output.")
    ttft = round((first - started) * 1000, 1) if first else None
    result = SpeedResult(model, handle.accelerator, handle.gpu_name, round(tok_s, 1), ttft, tokens,
                         round((last or started) - (first or started), 1))
    ctrl.store.add_benchmark(accelerator=_variant_key(ctrl, handle.accelerator, handle.gpu_name), model=model,
                             tok_per_s=result.tok_per_s, gpu_name=handle.gpu_name, num_ctx=num_ctx,
                             ttft_ms=ttft, eval_count=tokens)
    return result


def _variant_key(ctrl: AppController, accelerator: str, gpu_name: str) -> str:
    tier = ctrl.catalog.gpu(accelerator)
    return tier.key_for(tier.variant_for(gpu_name)) if tier else accelerator

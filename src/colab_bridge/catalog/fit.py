"""Will this model fit on that GPU, at this context length? And roughly how fast will it run?

Memory = weights + KV cache (for the chosen ``num_ctx``, at the KV cache type the
bridge configures: q8_0) + runtime overhead. The KV part is exact per layer
type (see :mod:`.gguf`); the overhead is a calibrated estimate.

Speed: single-user token generation is mostly memory-bandwidth bound. Time per
token ~ bytes read per token / (efficiency x bandwidth) + a fixed per-token
cost (kernel launches, sampling), which is what caps small models on fast
cards. Bytes read per token are the *active* weights for mixture-of-experts
models. Calibrated against published llama.cpp numbers (e.g. 8B Q4 on L4 ~
40-45 tok/s, on A100-80GB ~ 140); good to roughly +/-20%. The Guide tab shows
these as estimates next to the user's own measured numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .gguf import ModelFacts

MIB = 1 << 20
CONTEXT_CHOICES = (4096, 8192, 16384, 32768, 65536, 131072)
DEFAULT_CONTEXT = 8192

# Runtime overhead beyond weights + KV: CUDA context plus compute graph, which grows with context.
BASE_OVERHEAD_BYTES = 700_000_000
OVERHEAD_PER_TOKEN_BYTES = 8_000
TIGHT_RATIO = 0.92
BANDWIDTH_EFFICIENCY = 0.75
PER_TOKEN_OVERHEAD_MS = 4.0
MOE_EXTRA_OVERHEAD_MS = 1.5  # expert routing


class FitVerdict(StrEnum):
    FITS = "fits"
    TIGHT = "tight"  # fits, but under 8% headroom: a bigger context or a second request may spill
    OFFLOAD = "offload"  # needs more VRAM than the card has; Ollama would run part on CPU (very slow)


@dataclass(frozen=True)
class FitResult:
    verdict: FitVerdict
    weights_bytes: int
    kv_bytes: int
    overhead_bytes: int
    usable_bytes: int
    context: int

    @property
    def need_bytes(self) -> int:
        return self.weights_bytes + self.kv_bytes + self.overhead_bytes

    @property
    def ok(self) -> bool:
        return self.verdict != FitVerdict.OFFLOAD

    @property
    def need_gb(self) -> float:
        return self.need_bytes / 1e9

    @property
    def headroom_gb(self) -> float:
        return (self.usable_bytes - self.need_bytes) / 1e9

    def label(self) -> str:
        return {FitVerdict.FITS: "Fits", FitVerdict.TIGHT: "Tight fit",
                FitVerdict.OFFLOAD: "Won't fit"}[self.verdict]


def usable_bytes(vram_mib: int, reserve_mib: int = 600) -> int:
    return max(0, vram_mib - reserve_mib) * MIB


def check_fit(facts: ModelFacts, vram_mib: int, context: int = DEFAULT_CONTEXT, *,
              kv_type: str = "q8_0", reserve_mib: int = 600) -> FitResult:
    if facts.context_max:
        context = min(context, facts.context_max)
    kv = facts.kv_cache_bytes(context, kv_type)
    overhead = BASE_OVERHEAD_BYTES + OVERHEAD_PER_TOKEN_BYTES * context
    usable = usable_bytes(vram_mib, reserve_mib)
    need = facts.size_bytes + kv + overhead
    if need > usable:
        verdict = FitVerdict.OFFLOAD
    elif need > usable * TIGHT_RATIO:
        verdict = FitVerdict.TIGHT
    else:
        verdict = FitVerdict.FITS
    return FitResult(verdict, facts.size_bytes, kv, overhead, usable, context)


def max_context(facts: ModelFacts, vram_mib: int, *, kv_type: str = "q8_0", reserve_mib: int = 600,
                choices: tuple[int, ...] = CONTEXT_CHOICES) -> int | None:
    """Largest context from ``choices`` that fits (tight allowed); ``None`` if even the smallest doesn't."""
    best = None
    for ctx in choices:
        if facts.context_max and ctx > facts.context_max:
            break
        if check_fit(facts, vram_mib, ctx, kv_type=kv_type, reserve_mib=reserve_mib).ok:
            best = ctx
    return best


def estimate_tok_s(facts: ModelFacts, bandwidth_gbs: float, *, total_params_b: float | None = None,
                   active_params_b: float | None = None, efficiency: float = BANDWIDTH_EFFICIENCY,
                   overhead_ms: float = PER_TOKEN_OVERHEAD_MS) -> tuple[float, float]:
    """(low, high) single-user generation speed estimate in tokens/second."""
    active_fraction, moe = 1.0, False
    if total_params_b and active_params_b and active_params_b < total_params_b:
        active_fraction, moe = active_params_b / total_params_b, True
    weight_bytes = facts.size_bytes - facts.projector_bytes  # the vision encoder isn't read per token
    bytes_per_token = max(weight_bytes * active_fraction, 1)
    seconds = bytes_per_token / (efficiency * bandwidth_gbs * 1e9)
    seconds += (overhead_ms + (MOE_EXTRA_OVERHEAD_MS if moe else 0.0)) / 1000
    mid = 1 / seconds
    return round(mid * 0.8, 1), round(mid * 1.2, 1)

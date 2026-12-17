"""Read model architecture facts straight from the Ollama registry.

Ollama models are GGUF files. Their header holds the layer count, KV-head
count and head size, which is exactly what we need to compute KV-cache
memory per token for the VRAM-fit calculator. Rather than download a whole
20 GB model, we fetch the first few MB with HTTP Range requests and parse
just the metadata.

Also used at runtime for "Custom Ollama Tag" so the app can warn before a
user pulls something that won't fit.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from typing import Any

import httpx

REGISTRY = "https://registry.ollama.ai"
MANIFEST_ACCEPT = "application/vnd.docker.distribution.manifest.v2+json"
MODEL_MEDIA = "application/vnd.ollama.image.model"
PROJECTOR_MEDIA = "application/vnd.ollama.image.projector"

# GGUF value types
_T_UINT8, _T_INT8, _T_UINT16, _T_INT16, _T_UINT32, _T_INT32, _T_FLOAT32, _T_BOOL, _T_STRING, _T_ARRAY, \
    _T_UINT64, _T_INT64, _T_FLOAT64 = range(13)
_SCALARS = {_T_UINT8: "<B", _T_INT8: "<b", _T_UINT16: "<H", _T_INT16: "<h", _T_UINT32: "<I", _T_INT32: "<i",
            _T_FLOAT32: "<f", _T_BOOL: "<?", _T_UINT64: "<Q", _T_INT64: "<q", _T_FLOAT64: "<d"}


class NeedMoreData(Exception):
    pass


class GGUFError(ValueError):
    pass


def split_tag(tag: str) -> tuple[str, str]:
    """``"qwen3:8b"`` -> ``("library/qwen3", "8b")``; ``"user/model"`` -> ``("user/model", "latest")``."""
    name, _, ref = tag.strip().partition(":")
    if "/" not in name:
        name = f"library/{name}"
    return name, ref or "latest"


# Sanity limits: real metadata is a few MB; anything past these is a corrupt or hostile file.
MAX_STRING = 16 << 20
MAX_KEPT_ITEMS = 1 << 16  # per-layer arrays have one entry per layer


class _Reader:
    def __init__(self, buf: bytes):
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise NeedMoreData
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def scalar(self, t: int) -> Any:
        fmt = _SCALARS.get(t)
        if fmt is None:
            raise GGUFError(f"unknown GGUF value type {t}")
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def _length(self) -> int:
        (n,) = struct.unpack("<Q", self.take(8))
        if n > MAX_STRING:
            raise GGUFError(f"GGUF string of {n} bytes")
        return n

    def string(self) -> str:
        return self.take(self._length()).decode("utf-8", errors="replace")

    def skip(self, t: int) -> None:
        """Step over a value without building it (a 150k-entry tokenizer vocabulary, say)."""
        if t == _T_STRING:
            self.take(self._length())
        elif t == _T_ARRAY:
            (sub,) = struct.unpack("<I", self.take(4))
            (n,) = struct.unpack("<Q", self.take(8))
            if sub in _SCALARS:
                self.take(n * struct.calcsize(_SCALARS[sub]))
            else:
                for _ in range(n):
                    self.skip(sub)
        else:
            self.take(struct.calcsize(_SCALARS.get(t) or _bad_type(t)))

    def value(self, t: int, keep_arrays: bool) -> Any:
        if t == _T_STRING:
            return self.string()
        if t == _T_ARRAY:
            if not keep_arrays:
                self.skip(t)
                return None
            (sub,) = struct.unpack("<I", self.take(4))
            (n,) = struct.unpack("<Q", self.take(8))
            if n > MAX_KEPT_ITEMS:
                raise GGUFError(f"GGUF array of {n} items where one per layer was expected")
            return [self.value(sub, keep_arrays) for _ in range(n)]
        return self.scalar(t)


def _bad_type(t: int) -> str:
    raise GGUFError(f"unknown GGUF value type {t}")


def _keep_array(key: str) -> bool:
    # Per-layer attention layouts matter; tokenizer vocabularies are megabytes we don't need.
    return not key.startswith("tokenizer.") and ".attention." in key


def parse_gguf_metadata(buf: bytes) -> dict[str, Any]:
    """Parse GGUF key/values from the start of a file. Raises :class:`NeedMoreData` if ``buf`` is short.

    Arrays are skipped (stored as ``None``) except per-layer attention arrays.
    """
    r = _Reader(buf)
    if r.take(4) != b"GGUF":
        raise GGUFError("not a GGUF file")
    (version,) = struct.unpack("<I", r.take(4))
    if version < 2:
        raise GGUFError(f"unsupported GGUF version {version}")
    _n_tensors, n_kv = struct.unpack("<QQ", r.take(16))
    meta: dict[str, Any] = {"gguf.version": version}
    for _ in range(n_kv):
        key = r.string()
        (t,) = struct.unpack("<I", r.take(4))
        meta[key] = r.value(t, keep_arrays=_keep_array(key))
    return meta


# KV-cache bytes per stored element, by Ollama KV cache type.
KV_BYTES_PER_ELEMENT = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}


@dataclass(frozen=True)
class KVGroup:
    """A set of layers that store KV cache the same way."""

    n_layers: int
    kv_heads: int
    head_k: int
    head_v: int
    window: int = 0  # 0 = full attention (stores every token); >0 = sliding window size

    def elements(self, context: int) -> int:
        tokens = min(context, self.window) if self.window else context
        return self.n_layers * self.kv_heads * (self.head_k + self.head_v) * tokens


@dataclass(frozen=True)
class ModelFacts:
    tag: str
    size_bytes: int  # model weights (+ vision projector) as downloaded
    architecture: str = ""
    n_layers: int = 0
    context_max: int = 0
    file_type: str = ""
    kv_groups: tuple[KVGroup, ...] = ()
    min_ollama: str = ""  # registry config "requires": oldest Ollama that can run it
    projector_bytes: int = 0  # vision encoder, included in size_bytes

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1e9

    def kv_cache_bytes(self, context: int, kv_type: str = "q8_0") -> int:
        per = KV_BYTES_PER_ELEMENT[kv_type]
        return int(sum(g.elements(context) for g in self.kv_groups) * per)

    @property
    def kv_bytes_per_token_f16(self) -> int:
        """Full-attention KV bytes per token at f16 (sliding-window layers excluded)."""
        return sum(g.elements(1) * 2 for g in self.kv_groups if not g.window)


def _per_layer(value: Any, n: int, default: Any = 0) -> list[Any]:
    if isinstance(value, list):
        return (list(value) + [default] * n)[:n]
    return [value if value is not None else default] * n


def kv_groups_from_metadata(meta: dict[str, Any]) -> tuple[KVGroup, ...]:
    """Work out which layers keep a KV cache, how big, and whether it's windowed.

    Handles: plain GQA models; per-layer KV head arrays (zeros = no attention);
    hybrid linear-attention models (``full_attention_interval``, e.g. Qwen 3.5/3.6);
    sliding-window patterns (Gemma, GPT-OSS).
    """
    arch = str(meta.get("general.architecture", ""))

    def g(key: str, default: Any = None) -> Any:
        return meta.get(f"{arch}.{key}", default)

    n = int(g("block_count", 0) or 0)
    if not n:
        return ()
    heads = g("attention.head_count", 0)
    kv = _per_layer(g("attention.head_count_kv", heads), n)
    if not isinstance(g("attention.head_count_kv"), list) and (interval := g("full_attention_interval")):
        kv = [h if (i + 1) % int(interval) == 0 else 0 for i, h in enumerate(kv)]
    embd = int(g("embedding_length", 0) or 0)
    head_scalar = max(heads) if isinstance(heads, list) else heads
    hk = int(g("attention.key_length", 0) or (embd // head_scalar if head_scalar else 0))
    hv = int(g("attention.value_length", 0) or hk)
    window = int(g("attention.sliding_window", 0) or 0)
    hk_swa = int(g("attention.key_length_swa", 0) or hk)
    hv_swa = int(g("attention.value_length_swa", 0) or hv)

    pattern = g("attention.sliding_window_pattern")
    if isinstance(pattern, list):
        swa = [bool(x) for x in _per_layer(pattern, n, False)]
    elif window and arch == "gpt-oss":
        swa = [i % 2 == 0 for i in range(n)]  # alternates, starting with a sliding layer
    elif window and arch.startswith("gemma3"):
        swa = [(i + 1) % 6 != 0 for i in range(n)]  # 5 local : 1 global
    else:
        swa = [False] * n  # unknown pattern: assume full attention (conservative)

    counts: dict[tuple[int, int, int, int], int] = {}
    for i in range(n):
        heads_i = int(kv[i] or 0)
        if heads_i <= 0:
            continue
        key = (heads_i, hk_swa, hv_swa, window) if (swa[i] and window) else (heads_i, hk, hv, 0)
        counts[key] = counts.get(key, 0) + 1
    return tuple(KVGroup(c, *k) for k, c in sorted(counts.items(), key=lambda kv_: kv_[0][3]))


def facts_from_metadata(tag: str, size_bytes: int, meta: dict[str, Any]) -> ModelFacts:
    arch = str(meta.get("general.architecture", ""))
    ftype = meta.get("general.file_type")
    return ModelFacts(tag=tag, size_bytes=size_bytes, architecture=arch,
                      n_layers=int(meta.get(f"{arch}.block_count", 0) or 0),
                      context_max=int(meta.get(f"{arch}.context_length", 0) or 0),
                      file_type=str(ftype) if ftype is not None else "",
                      kv_groups=kv_groups_from_metadata(meta))


async def fetch_manifest(client: httpx.AsyncClient, tag: str) -> dict[str, Any] | None:
    """The registry manifest for ``tag``, or ``None`` if the tag doesn't exist."""
    name, ref = split_tag(tag)
    r = await client.get(f"{REGISTRY}/v2/{name}/manifests/{ref}", headers={"Accept": MANIFEST_ACCEPT})
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


async def fetch_model_facts(client: httpx.AsyncClient, tag: str, *, first_chunk: int = 1 << 20,
                            max_bytes: int = 64 << 20) -> ModelFacts | None:
    """Exact size + architecture of ``tag`` from the registry; ``None`` if the tag doesn't exist."""
    manifest = await fetch_manifest(client, tag)
    if manifest is None:
        return None
    layers = manifest.get("layers", [])
    model_layers = [lyr for lyr in layers if lyr.get("mediaType") == MODEL_MEDIA]
    if not model_layers:
        raise GGUFError(f"{tag}: manifest has no model layer")
    size = sum(lyr["size"] for lyr in layers if lyr.get("mediaType") in (MODEL_MEDIA, PROJECTOR_MEDIA))
    name, _ = split_tag(tag)
    url = f"{REGISTRY}/v2/{name}/blobs/{model_layers[0]['digest']}"
    buf, want = b"", first_chunk
    while True:
        buf = await _read_range(client, url, buf, want)
        try:
            meta = parse_gguf_metadata(buf)
            projector = sum(lyr["size"] for lyr in layers if lyr.get("mediaType") == PROJECTOR_MEDIA)
            return replace(facts_from_metadata(tag, size, meta), projector_bytes=projector)
        except NeedMoreData:
            if want >= max_bytes:
                raise GGUFError(f"{tag}: GGUF metadata larger than {max_bytes} bytes") from None
            want = min(want * 4, max_bytes)


async def _read_range(client: httpx.AsyncClient, url: str, have: bytes, want: int) -> bytes:
    """The file's first ``want`` bytes, given the first ``len(have)``.

    Streams, and stops reading at ``want``: a server that ignores Range answers 200 with the whole
    file (tens of GB), which must never be read into memory.
    """
    async with client.stream("GET", url, headers={"Range": f"bytes={len(have)}-{want - 1}"},
                             follow_redirects=True) as r:
        r.raise_for_status()
        start = len(have) if r.status_code == 206 else 0  # 200: the body starts at byte 0
        got = bytearray()
        async for part in r.aiter_bytes():
            got += part
            if len(got) >= want - start:
                break
    data = have[:start] + bytes(got[:want - start])
    if len(data) <= len(have):  # nothing new: a file that ends inside its own metadata
        raise GGUFError("the model file ended inside its metadata")
    return data

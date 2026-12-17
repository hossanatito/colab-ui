import struct

import pytest

from colab_bridge.catalog.gguf import (
    GGUFError,
    KVGroup,
    NeedMoreData,
    facts_from_metadata,
    kv_groups_from_metadata,
    parse_gguf_metadata,
    split_tag,
)


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, value) -> bytes:
    if isinstance(value, bool):
        return _s(key) + struct.pack("<I", 7) + struct.pack("<?", value)
    if isinstance(value, int):
        return _s(key) + struct.pack("<I", 4) + struct.pack("<I", value)
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return _s(key) + struct.pack("<IIQ", 9, 8, len(value)) + b"".join(_s(v) for v in value)
    if isinstance(value, list):
        return _s(key) + struct.pack("<IIQ", 9, 4, len(value)) + b"".join(struct.pack("<I", v) for v in value)
    raise TypeError(value)


def gguf(meta: dict) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)) + b"".join(_kv(k, v) for k, v in meta.items())


def test_parse_skips_tokenizer_arrays_keeps_attention_arrays():
    blob = gguf({"general.architecture": "llama", "llama.block_count": 2,
                 "tokenizer.ggml.tokens": ["a", "b", "c"], "llama.attention.head_count_kv": [8, 4]})
    meta = parse_gguf_metadata(blob)
    assert meta["llama.block_count"] == 2
    assert meta["tokenizer.ggml.tokens"] is None
    assert meta["llama.attention.head_count_kv"] == [8, 4]


def test_truncated_and_invalid():
    blob = gguf({"general.architecture": "llama", "llama.block_count": 2})
    with pytest.raises(NeedMoreData):
        parse_gguf_metadata(blob[:-3])
    with pytest.raises(GGUFError):
        parse_gguf_metadata(b"NOPE" + blob[4:])


def test_plain_gqa():
    meta = {"general.architecture": "llama", "llama.block_count": 32, "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8, "llama.embedding_length": 4096}
    groups = kv_groups_from_metadata(meta)
    assert groups == (KVGroup(32, 8, 128, 128, 0),)
    facts = facts_from_metadata("llama3.1:8b", 4_920_000_000, meta)
    assert facts.kv_bytes_per_token_f16 == 128 * 1024  # the well-known 128 KiB/token for Llama 3 8B


def test_hybrid_linear_attention_interval():
    meta = {"general.architecture": "qwen35", "qwen35.block_count": 64, "qwen35.attention.head_count": 24,
            "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
            "qwen35.attention.value_length": 256, "qwen35.full_attention_interval": 4}
    assert kv_groups_from_metadata(meta) == (KVGroup(16, 4, 256, 256, 0),)


def test_per_layer_array_with_zeros_and_sliding_pattern():
    meta = {"general.architecture": "gemma4", "gemma4.block_count": 6, "gemma4.attention.head_count": 16,
            "gemma4.attention.head_count_kv": [8, 8, 0, 8, 8, 2], "gemma4.attention.key_length": 512,
            "gemma4.attention.value_length": 512, "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.value_length_swa": 256, "gemma4.attention.sliding_window": 1024,
            "gemma4.attention.sliding_window_pattern": [True, True, True, True, True, False]}
    groups = kv_groups_from_metadata(meta)
    assert KVGroup(4, 8, 256, 256, 1024) in groups and KVGroup(1, 2, 512, 512, 0) in groups
    facts = facts_from_metadata("g", 1, meta)
    # Sliding layers stop growing past the window.
    assert facts.kv_cache_bytes(4096) < facts.kv_cache_bytes(65536) < 16 * facts.kv_cache_bytes(4096)


def test_gpt_oss_alternates():
    meta = {"general.architecture": "gpt-oss", "gpt-oss.block_count": 4, "gpt-oss.attention.head_count": 64,
            "gpt-oss.attention.head_count_kv": 8, "gpt-oss.attention.key_length": 64,
            "gpt-oss.attention.value_length": 64, "gpt-oss.attention.sliding_window": 128}
    assert set(kv_groups_from_metadata(meta)) == {KVGroup(2, 8, 64, 64, 128), KVGroup(2, 8, 64, 64, 0)}


@pytest.mark.parametrize("tag,expected", [
    ("qwen3:8b", ("library/qwen3", "8b")),
    ("qwen3", ("library/qwen3", "latest")),
    ("someone/model:q4", ("someone/model", "q4")),
])
def test_split_tag(tag, expected):
    assert split_tag(tag) == expected


def test_unknown_value_type_is_a_gguf_error():
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _s("x.odd") + struct.pack("<I", 99) + b"\0" * 8
    with pytest.raises(GGUFError, match="unknown GGUF value type 99"):
        parse_gguf_metadata(blob)


def test_absurd_lengths_fail_fast_instead_of_asking_for_more():
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40)
    with pytest.raises(GGUFError):
        parse_gguf_metadata(blob)


def test_a_huge_vocabulary_is_skipped_quickly():
    import time
    vocab = [f"tok{i}" for i in range(200_000)]
    blob = gguf({"general.architecture": "llama", "tokenizer.ggml.tokens": vocab, "llama.block_count": 2})
    t0 = time.perf_counter()
    meta = parse_gguf_metadata(blob)
    assert meta["tokenizer.ggml.tokens"] is None and meta["llama.block_count"] == 2
    assert time.perf_counter() - t0 < 2.0


async def test_a_server_that_ignores_range_is_not_read_to_the_end():
    import httpx

    from colab_bridge.catalog.gguf import fetch_model_facts
    head = gguf({"general.architecture": "llama", "llama.block_count": 2, "llama.attention.head_count": 8,
                 "llama.embedding_length": 512})
    sent = 0

    async def huge_body():  # "the whole 20 GB file"
        nonlocal sent
        yield head
        while sent < (1 << 30):
            sent += 1 << 20
            yield b"\0" * (1 << 20)

    def handler(request):
        if "/manifests/" in request.url.path:
            return httpx.Response(200, json={"layers": [{"mediaType": "application/vnd.ollama.image.model",
                                                         "size": 5_000_000_000, "digest": "sha256:x"}]})
        return httpx.Response(200, content=huge_body())  # 200, not 206: Range ignored

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        facts = await fetch_model_facts(client, "llama3:8b")
    assert facts.n_layers == 2 and sent < (8 << 20)  # stopped after the first chunk, not 1 GB later

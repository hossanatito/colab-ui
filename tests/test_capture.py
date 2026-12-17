import json

import pytest

from colab_bridge.proxy.capture import Kind, StreamTap, classify, client_name, inspect_request


@pytest.mark.parametrize("path,kind", [("/api/chat", Kind.CHAT), ("/v1/chat/completions", Kind.CHAT),
                                       ("/api/generate", Kind.COMPLETION), ("/v1/embeddings", Kind.EMBEDDING),
                                       ("/api/pull", Kind.PULL), ("/api/tags", Kind.META), ("/", Kind.META)])
def test_classify(path, kind):
    assert classify(path) is kind


def test_only_inference_wakes_and_pull_counts_as_activity():
    assert Kind.CHAT.is_inference and not Kind.PULL.is_inference and not Kind.META.is_inference
    assert Kind.PULL.counts_as_activity and not Kind.META.counts_as_activity


@pytest.mark.parametrize("ua,name", [
    ("Continue/1.2 (VS Code)", "Continue"), ("OpenAI/Python 1.99.0", "openai-python"),
    ("AsyncOpenAI/Python 2.3.0", "openai-python"),
    ("ollama-python/0.6.0 (x86_64 windows) Python/3.12", "ollama-python"), ("curl/8.9.1", "curl"),
    ("Mozilla/5.0 (Windows NT 10.0)", "Browser"), (None, "API client"), ("MyTool/2.0", "MyTool"),
])
def test_client_name(ua, name):
    assert client_name(ua) == name


def test_inspect_defaults():
    native = inspect_request("/api/chat", json.dumps({"model": "m", "messages": [{"role": "user"}]}).encode(),
                             "application/json")
    assert native.stream and native.model == "m" and native.save_as_chat and not native.openai
    oa = inspect_request("/v1/chat/completions", b'{"model":"m","messages":[]}', "application/json")
    assert not oa.stream and oa.openai and not oa.save_as_chat
    fim = inspect_request("/api/generate", b'{"model":"m","prompt":"def f(","suffix":")"}', "application/json")
    assert fim.is_fim and fim.prompt == "def f(" and not fim.save_as_chat
    junk = inspect_request("/api/chat", b"not json", "application/json")
    assert junk.kind is Kind.CHAT and junk.model is None


def test_ndjson_tap_handles_split_chunks_thinking_and_native_stats():
    lines = [{"message": {"role": "assistant", "content": "", "thinking": "hmm"}},
             {"message": {"role": "assistant", "content": "Hel"}},
             {"message": {"role": "assistant", "content": "lo"}},
             {"done": True, "message": {"content": ""}, "eval_count": 40, "eval_duration": 2_000_000_000,
              "prompt_eval_count": 7}]
    raw = b"".join(json.dumps(x).encode() + b"\n" for x in lines)
    tap = StreamTap("application/x-ndjson", started=0.0)
    for i in range(0, len(raw), 7):  # arbitrary chunk boundaries
        tap.feed(raw[i:i + 7], now=1.0 + i / 1000)
    r = tap.finish(now=3.0)
    assert (r.text, r.thinking, r.eval_count, r.prompt_tokens) == ("Hello", "hmm", 40, 7)
    assert r.tok_per_s == 20.0 and r.ttft_ms is not None and r.ttft_ms >= 1000


def test_sse_tap_openai_with_usage_and_timing():
    events = [{"choices": [{"delta": {"role": "assistant", "content": "A"}}]},
              {"choices": [{"delta": {"content": "B"}}]},
              {"choices": [{"delta": {"content": "C"}}], "usage": {"completion_tokens": 3, "prompt_tokens": 5}}]
    tap = StreamTap("text/event-stream; charset=utf-8", started=0.0)
    for i, e in enumerate(events):
        tap.feed(b"data: " + json.dumps(e).encode() + b"\n\n", now=0.5 + i)
    tap.feed(b"data: [DONE]\n\n", now=3.0)
    r = tap.finish(now=3.0)
    assert r.text == "ABC" and r.eval_count == 3 and r.ttft_ms == 500.0
    assert r.tok_per_s == 1.0  # 2 tokens after the first, over 2 s


def test_json_tap_and_error():
    tap = StreamTap("application/json", started=0.0)
    tap.feed(b'{"choices":[{"message":{"content":"whole reply"}}]}', now=0.2)
    assert tap.finish(now=0.2).text == "whole reply"
    tap = StreamTap("application/x-ndjson", started=0.0)
    tap.feed(b'{"error":"model \'x\' not found"}\n', now=0.1)
    assert "not found" in tap.finish(now=0.1).error


def test_tap_is_bounded():
    tap = StreamTap("application/json", started=0.0, max_buffer=10)
    tap.feed(b"x" * 100, now=0.1)
    assert tap.finish(now=0.1).text == ""


def test_tap_records_tool_calls_from_ollama_and_openai_streams():
    import json
    tap = StreamTap("application/x-ndjson", started=0.0)
    tap.feed((json.dumps({"message": {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "read_file", "arguments": {"path": "a.py"}}}]}, "done": False}) + "\n").encode(), 0.1)
    tap.feed((json.dumps({"message": {"content": ""}, "done": True, "eval_count": 9}) + "\n").encode(), 0.2)
    assert tap.finish(0.3).tool_calls == ["read_file"]

    sse = StreamTap("text/event-stream", started=0.0)
    for delta in ({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "search", "arguments": ""}}]},
                  {"tool_calls": [{"index": 0, "function": {"arguments": "{\"q\":"}}]},
                  {"tool_calls": [{"index": 1, "id": "c2", "function": {"name": "open", "arguments": "{}"}}]}):
        sse.feed(f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode(), 0.1)
    sse.feed(b"data: [DONE]\n\n", 0.2)
    assert sse.finish(0.3).tool_calls == ["search", "open"]  # one name per call, not per chunk

import asyncio

from colab_bridge.backends.fake import FakeBackend
from colab_bridge.chat import ChatOptions, stream_chat
from colab_bridge.runtime.state import RuntimeState as S


async def collect(gen):
    return [ev async for ev in gen]


async def test_first_message_starts_gpu_streams_and_saves(make_ctrl):
    ctrl = make_ctrl()
    events = await collect(stream_chat(ctrl, None, "hello", ChatOptions("qwen3:8b", think=True)))
    kinds = [e.kind for e in events]
    assert kinds[0] == "thread" and "status" in kinds and kinds[-1] == "done"
    assert "".join(e.text for e in events if e.kind == "content") == "Fake reply to: hello"
    assert "".join(e.text for e in events if e.kind == "thinking") == "Let me think about this."
    tid = events[0].thread_id
    msgs = ctrl.store.messages(tid)
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].thinking and msgs[1].tok_per_s == 50.0 and msgs[1].ttft_ms is not None
    assert ctrl.store.get_thread(tid).source == "ui"
    assert ctrl.runtime.ready and ctrl.activity.in_flight == 0
    assert ctrl.store.recent_requests()[0]["client"] == "Dashboard"

    # second turn: whole history is sent, same thread
    events = await collect(stream_chat(ctrl, tid, "again", ChatOptions("qwen3:8b", system="Be brief.")))
    assert events[0].thread_id == tid and len(ctrl.store.messages(tid)) == 4
    sent = ctrl.backend.server(ctrl.runtime.handle).fake.last_chat
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]


async def test_missing_model_is_downloaded_then_answered(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime()
    events = await collect(stream_chat(ctrl, None, "hi", ChatOptions("llama3.3:70b")))
    assert any(e.kind == "status" and "Downloading" in e.text for e in events)
    assert events[-1].kind == "done"


async def test_unknown_model_reports_error_but_keeps_question(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime()
    events = await collect(stream_chat(ctrl, None, "hi", ChatOptions("missing-model:1b")))
    assert events[-1].kind == "error"
    tid = events[0].thread_id
    assert [m.role for m in ctrl.store.messages(tid)] == ["user"]
    assert ctrl.runtime.state is S.READY


async def test_balance_floor_reported_in_chat(make_ctrl):
    ctrl = make_ctrl(backend=FakeBackend(start_balance=1.0, preinstalled_models=("qwen3:8b",)))
    await ctrl.balance_monitor.tick()
    events = await collect(stream_chat(ctrl, None, "hi", ChatOptions("qwen3:8b")))
    assert events[-1].kind == "error" and "below your minimum" in events[-1].text


async def test_stopping_mid_reply_keeps_partial_answer(make_ctrl):
    ctrl = make_ctrl(backend=FakeBackend(preinstalled_models=("qwen3:8b",), token_delay=0.05))
    await ctrl.start_runtime()
    gen = stream_chat(ctrl, None, "one two three four five six seven", ChatOptions("qwen3:8b"))
    tid = None
    async for ev in gen:
        tid = tid or ev.thread_id
        if ev.kind == "content":
            break
    await gen.aclose()
    await asyncio.sleep(0)
    msgs = ctrl.store.messages(tid)
    assert msgs[-1].role == "assistant" and msgs[-1].content.startswith("Fake")
    assert ctrl.activity.in_flight == 0


def test_thinking_options_follow_the_model():
    from colab_bridge.chat import think_value, thinking_options

    assert thinking_options("gpt-oss:20b", ["completion", "thinking"]) == ["low", "medium", "high"]
    assert thinking_options("qwen3:8b", ["completion", "thinking"]) == ["off", "on"]
    assert thinking_options("llama3.3:70b", ["completion", "tools"]) == []
    assert thinking_options("someone/new-model:7b", None) == ["off", "on"]  # unknown: offer it, retried without
    assert [think_value(v) for v in ("on", "off", "high", True, None, False)] == [True, False, "high", True, None,
                                                                                    None]


async def test_thinking_level_and_off_reach_ollama(make_ctrl):
    ctrl = make_ctrl()
    events = await collect(stream_chat(ctrl, None, "hi", ChatOptions("qwen3:8b", think="high")))
    fake = ctrl.backend.server(ctrl.runtime.handle).fake
    assert fake.last_chat["think"] == "high" and any(e.kind == "thinking" for e in events)
    events = await collect(stream_chat(ctrl, None, "hi", ChatOptions("qwen3:8b", think="off")))
    assert fake.last_chat["think"] is False and not any(e.kind == "thinking" for e in events)


async def test_model_thinking_options_use_catalog_then_gpu(make_ctrl):
    from colab_bridge.chat import model_thinking_options

    ctrl = make_ctrl()
    assert await model_thinking_options(ctrl, "gpt-oss:20b") == ["low", "medium", "high"]
    assert await model_thinking_options(ctrl, "") == []
    await ctrl.start_runtime("L4")
    ctrl.backend.server(ctrl.runtime.handle).fake.models.add("custom:1b")
    assert await model_thinking_options(ctrl, "custom:1b") == ["off", "on"]  # from /api/show


def test_context_warning_near_and_past_the_limit():
    from colab_bridge.chat import context_warning
    assert context_warning({"prompt_tokens": 3000, "eval_count": 200}, 8192) is None
    near = context_warning({"prompt_tokens": 7000, "eval_count": 200}, 8192)
    assert near and "88%" in near and "8k" in near
    full = context_warning({"prompt_tokens": 8100, "eval_count": 60}, 8192)
    assert full and "no longer fits" in full
    assert context_warning({}, 8192) is None  # no counts (stopped early): say nothing


async def test_a_chat_past_its_context_gets_a_warning(make_ctrl):
    ctrl = make_ctrl(backend=FakeBackend(preinstalled_models=("qwen3:8b",)))
    await ctrl.start_runtime()
    # The fake reports 12 prompt tokens plus its reply: far past a 16-token window.
    events = await collect(stream_chat(ctrl, None, "hello there", ChatOptions("qwen3:8b", num_ctx=16)))
    warnings = [e.text for e in events if e.kind == "warning"]
    assert warnings and "no longer fits" in warnings[0]

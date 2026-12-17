"""Chat features: files sent with messages, regenerate and edit, per-chat settings, summarise and continue,
export of every chat."""

import json
import sqlite3
import zipfile
from importlib import resources
from pathlib import Path

import pytest

from colab_bridge import attachments
from colab_bridge.backends.fake import FakeBackend
from colab_bridge.chat import (
    SUMMARY_PROMPT,
    ChatOptions,
    prepare_edit,
    prepare_retry,
    stream_chat,
    stream_summary,
)
from colab_bridge.store.db import HistoryStore
from colab_bridge.store.export import export_all
from colab_bridge.ui import views

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


async def collect(gen):
    return [ev async for ev in gen]


def text_of(events):
    return "".join(e.text for e in events if e.kind == "content")


@pytest.fixture
def files(tmp_path):
    folder = tmp_path / "up"
    folder.mkdir()
    (folder / "photo.png").write_bytes(PNG)
    (folder / "notes.md").write_text("line one\n```py\nprint(1)\n```\n", encoding="utf-8")
    (folder / "report.pdf").write_bytes(b"%PDF-1.7\x00\x01binary")
    return folder


# ------------------------------------------------------------------ attachments
def test_attachments_are_checked_and_copied(files, tmp_path):
    saved = attachments.save([files / "photo.png", files / "notes.md"], tmp_path / "keep")
    assert [(a["name"], a["kind"]) for a in saved] == [("photo.png", "image"), ("notes.md", "text")]
    assert all(a["path"].startswith(str(tmp_path / "keep")) and a["path"].endswith(a["name"]) for a in saved)
    text, images = attachments.for_model("Look", saved)
    assert len(images) == 1 and "Attached file notes.md:\n````\nline one" in text  # longer fence around ```
    with pytest.raises(attachments.AttachmentError, match="PDF"):
        attachments.save([files / "photo.png", files / "report.pdf"], tmp_path / "none")
    assert not (tmp_path / "none").exists() or not any((tmp_path / "none").iterdir())  # all or nothing


def test_attachment_size_limits(tmp_path, monkeypatch):
    big = tmp_path / "big.txt"
    big.write_text("x" * 100, encoding="utf-8")
    monkeypatch.setattr(attachments, "MAX_TEXT_BYTES", 50)
    with pytest.raises(attachments.AttachmentError, match="larger"):
        attachments.kind_of(big)


def test_remove_only_touches_the_attachments_folder(tmp_path):
    folder = tmp_path / "att"
    (folder / "abc").mkdir(parents=True)
    inside, outside = folder / "abc" / "a.txt", tmp_path / "b.txt"
    inside.write_text("a")
    outside.write_text("b")
    attachments.remove([str(inside), str(outside)], folder)
    assert not inside.exists() and not inside.parent.exists() and outside.exists()


async def test_an_image_reaches_a_vision_model(make_ctrl, files):
    ctrl = make_ctrl(backend=FakeBackend(preinstalled_models=("qwen3:8b", "gemma4:26b")))
    saved = attachments.save([files / "photo.png", files / "notes.md"])
    events = await collect(stream_chat(ctrl, None, "What is this?", ChatOptions("gemma4:26b"), saved))
    assert text_of(events).startswith("Fake reply to: What is this?") and "[1 image]" in text_of(events)
    sent = ctrl.backend.server(ctrl.runtime.handle).fake.last_chat["messages"][-1]
    assert len(sent["images"]) == 1 and "Attached file notes.md" in sent["content"]
    tid = events[0].thread_id
    user = ctrl.store.messages(tid)[0]
    assert user.content == "What is this?" and [f["name"] for f in user.files] == ["photo.png", "notes.md"]
    # the next turn sends the image again, so the model can still see it
    await collect(stream_chat(ctrl, tid, "And now?", ChatOptions("gemma4:26b")))
    again = ctrl.backend.server(ctrl.runtime.handle).fake.last_chat["messages"]
    assert len(again[0]["images"]) == 1 and "images" not in again[-1]
    shown = views.chat_layout(ctrl, tid)
    assert [(e["content"] if isinstance(e["content"], str) else e["content"]["orig_name"], n)
            for e, n in shown[:3]] == [("photo.png", 0), ("notes.md", 0), ("What is this?", 0)]
    assert shown[3][1] is None and shown[4] == ({"role": "user", "content": "And now?"}, 1)
    assert views.user_turn_at(ctrl, tid, 4) == 1 and views.user_turn_at(ctrl, tid, 99) is None


async def test_an_image_to_a_model_without_vision_is_refused(make_ctrl, files):
    ctrl = make_ctrl()
    await ctrl.start_runtime()
    saved = attachments.save([files / "photo.png"])
    events = await collect(stream_chat(ctrl, None, "Look", ChatOptions("qwen3:8b"), saved))
    assert [e.kind for e in events] == ["error"] and "can't read images" in events[0].text
    assert ctrl.store.list_threads() == []


async def test_deleting_a_chat_returns_its_files(make_ctrl, files):
    ctrl = make_ctrl()
    saved = attachments.save([files / "notes.md"])
    events = await collect(stream_chat(ctrl, None, "", ChatOptions("qwen3:8b"), saved))
    tid = events[0].thread_id
    assert ctrl.store.get_thread(tid).title == "notes.md"  # a message with only a file is titled after it
    paths = ctrl.store.delete_thread(tid)
    assert paths == [saved[0]["path"]]


# ------------------------------------------------------------------ regenerate and edit
async def _chat(ctrl, *turns):
    tid = None
    for text in turns:
        tid = (await collect(stream_chat(ctrl, tid, text, ChatOptions("qwen3:8b"))))[0].thread_id
    return tid


async def test_regenerate_replaces_only_the_last_reply(make_ctrl):
    ctrl = make_ctrl()
    tid = await _chat(ctrl, "one", "two")
    msg = prepare_retry(ctrl, tid, 1)
    assert msg.content == "two" and [m.content for m in ctrl.store.messages(tid)][-1] == "two"
    await collect(stream_chat(ctrl, tid, msg.content, ChatOptions("qwen3:8b"), msg.files))
    assert [m.role for m in ctrl.store.messages(tid)] == ["user", "assistant"] * 2  # the question isn't stored twice


async def test_regenerate_an_earlier_reply_drops_what_came_after(make_ctrl):
    ctrl = make_ctrl()
    tid = await _chat(ctrl, "one", "two", "three")
    prepare_retry(ctrl, tid, 0)
    assert [m.content for m in ctrl.store.messages(tid)] == ["one"]


async def test_edit_and_resend(make_ctrl):
    ctrl = make_ctrl()
    tid = await _chat(ctrl, "one", "two", "three")
    old = prepare_edit(ctrl, tid, 1)
    assert old.content == "two" and [m.content for m in ctrl.store.messages(tid)] == ["one", "Fake reply to: one"]
    events = await collect(stream_chat(ctrl, tid, "two, better", ChatOptions("qwen3:8b"), old.files))
    assert text_of(events) == "Fake reply to: two, better"
    assert [m.content for m in ctrl.store.messages(tid)][-2:] == ["two, better", "Fake reply to: two, better"]


async def test_retry_of_a_message_that_is_gone(make_ctrl):
    ctrl = make_ctrl()
    tid = await _chat(ctrl, "one")
    with pytest.raises(LookupError):
        prepare_retry(ctrl, tid, 5)


# ------------------------------------------------------------------ per-chat settings
async def test_a_chat_remembers_its_model_and_parameters(make_ctrl):
    ctrl = make_ctrl(backend=FakeBackend(preinstalled_models=("qwen3:8b", "gemma4:26b")))
    opts = ChatOptions("gemma4:26b", system="Be terse.", temperature=0.2, num_ctx=16384, think="off")
    tid = (await collect(stream_chat(ctrl, None, "hi", opts)))[0].thread_id
    assert ctrl.store.thread_settings(tid) == {"model": "gemma4:26b", "system": "Be terse.", "temperature": 0.2,
                                               "num_ctx": 16384, "think": "off"}
    from colab_bridge.ui.chat_tab import _restore
    model, system, temp, ctx, think = _restore(ctrl, tid)
    assert (model["value"], system["value"], temp["value"], ctx["value"], think["value"]) == \
        ("gemma4:26b", "Be terse.", 0.2, 16384, "off")
    assert all(u == {"__type__": "update"} for u in _restore(ctrl, None))


# ------------------------------------------------------------------ summarise and continue
async def test_summarise_and_continue(make_ctrl):
    ctrl = make_ctrl()
    tid = await _chat(ctrl, "one", "two")
    events = await collect(stream_summary(ctrl, tid, ChatOptions("qwen3:8b", num_ctx=8192, think="on")))
    kinds = [e.kind for e in events]
    assert kinds[-2:] == ["thread", "done"] and "content" in kinds
    sent = ctrl.backend.server(ctrl.runtime.handle).fake.last_chat
    assert sent["messages"][-1]["content"] == SUMMARY_PROMPT and sent["think"] is False
    assert sent["options"] == {"temperature": 0.2, "num_ctx": 8192}
    new = events[-1].thread_id
    assert new != tid and ctrl.store.get_thread(new).title.endswith("(continued)")
    [summary] = ctrl.store.messages(new)
    assert summary.role == "assistant" and "Summary of the chat" in summary.content and SUMMARY_PROMPT in summary.content
    assert ctrl.store.thread_settings(new)["num_ctx"] == 8192
    assert len(ctrl.store.messages(tid)) == 4  # the old chat is left alone
    # and the new chat carries on from the summary
    await collect(stream_chat(ctrl, new, "go on", ChatOptions("qwen3:8b")))
    sent = ctrl.backend.server(ctrl.runtime.handle).fake.last_chat["messages"]
    assert [m["role"] for m in sent] == ["assistant", "user"]


async def test_a_failed_summary_creates_nothing(make_ctrl):
    ctrl = make_ctrl()
    tid = await _chat(ctrl, "one")
    events = await collect(stream_summary(ctrl, tid, ChatOptions("nope:1b")))
    assert events[-1].kind == "error" and len(ctrl.store.list_threads()) == 1


async def test_summary_offered_once_the_context_is_mostly_full(make_ctrl):
    ctrl = make_ctrl()
    tid = await _chat(ctrl, "one")
    used = views.context_used(ctrl, tid)
    assert used > 0 and not views.needs_summary(ctrl, tid, 8192)
    assert views.needs_summary(ctrl, tid, int(used / 0.9))


# ------------------------------------------------------------------ export everything
async def test_export_every_chat(make_ctrl, files, tmp_path):
    ctrl = make_ctrl()
    saved = attachments.save([files / "notes.md"])
    await collect(stream_chat(ctrl, None, "same title", ChatOptions("qwen3:8b"), saved))
    await collect(stream_chat(ctrl, None, "same title", ChatOptions("qwen3:8b", temperature=0.1)))
    path = export_all(ctrl.store, tmp_path / "out")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        dump = json.loads(z.read("chats.json"))
    assert {"chats/same title.md", "chats/same title (2).md"} <= set(names)
    stored = Path(saved[0]["path"])
    assert f"attachments/{stored.parent.name}/{stored.name}" in names
    first = dump["chats"][0]
    assert first["messages"][0]["files"][0]["name"] == "notes.md" and first["messages"][1]["tok_per_s"]
    assert dump["chats"][1]["settings"]["temperature"] == 0.1


# ------------------------------------------------------------------ storage
def test_a_v2_database_gets_the_new_columns(tmp_path):
    path = tmp_path / "h.db"
    db = sqlite3.connect(path)
    db.executescript(resources.files("colab_bridge.store").joinpath("schema.sql").read_text(encoding="utf-8"))
    db.execute("PRAGMA user_version = 2")
    db.execute("INSERT INTO threads(title, source, created_at, updated_at) VALUES ('old', 'ui', 1, 1)")
    db.commit()
    db.close()
    s = HistoryStore(str(path))
    tid = s.list_threads()[0].id
    s.add_message(tid, "user", "hi", attachments=[{"path": "/x/a.png", "name": "a.png", "kind": "image"}])
    s.set_thread_settings(tid, {"model": "m"})
    assert s.messages(tid)[0].files[0]["name"] == "a.png" and s.thread_settings(tid) == {"model": "m"}
    assert s._one("PRAGMA user_version")[0] == 3


async def test_a_chat_that_starts_the_gpu_loads_the_model_at_its_context_length(make_ctrl):
    ctrl = make_ctrl()
    assert not ctrl.runtime.ready
    events = await collect(stream_chat(ctrl, None, "Hi", ChatOptions(model="qwen3:8b", num_ctx=16384)))
    assert text_of(events) and ctrl.runtime.num_ctx == 16384


async def test_deleting_several_chats_or_all_of_them(make_ctrl, files):
    ctrl = make_ctrl(backend=FakeBackend(preinstalled_models=("qwen3:8b", "gemma4:26b")))
    note = attachments.save([files / "notes.md"])
    photo = attachments.save([files / "photo.png"])
    a = (await collect(stream_chat(ctrl, None, "one", ChatOptions("qwen3:8b"), note)))[0].thread_id
    b = (await collect(stream_chat(ctrl, None, "two", ChatOptions("qwen3:8b"))))[0].thread_id
    c = (await collect(stream_chat(ctrl, None, "three", ChatOptions("gemma4:26b"), photo)))[0].thread_id
    assert ctrl.store.count_threads() == 3
    assert ctrl.store.delete_threads([a, b]) == [note[0]["path"]]
    assert [t.id for t in ctrl.store.list_threads()] == [c] and ctrl.store.messages(a) == []
    d = ctrl.store.record_external_turn("cline", "qwen3:8b", [{"role": "user", "content": "hi"}], "hello")
    assert ctrl.store.count_threads() == 2
    assert ctrl.store.delete_all_threads() == [photo[0]["path"]]  # chats from apps go too
    assert ctrl.store.count_threads() == 0 and ctrl.store.messages(d) == []

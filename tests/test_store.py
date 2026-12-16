from colab_bridge.store.db import HistoryStore, conversation_hash, make_title
from colab_bridge.store.export import export_thread, safe_filename, thread_to_markdown


def store(tmp_path):
    return HistoryStore(tmp_path / "h.db")


def test_threads_messages_search(tmp_path):
    s = store(tmp_path)
    t1 = s.create_thread("Refactoring FastAPI middleware", model="qwen3:8b", at=1)
    s.add_message(t1, "user", "How do I add CORS?", at=2)
    s.add_message(t1, "assistant", "Use CORSMiddleware.", thinking="hmm", model="qwen3:8b", at=3,
                  eval_count=10, tok_per_s=42.0)
    t2 = s.create_thread("Debug PyInstaller spec", at=4)
    s.add_message(t2, "user", "hidden imports for gradio_client", at=5)

    assert [t.id for t in s.list_threads()] == [t2, t1]
    assert [t.id for t in s.list_threads("cors")] == [t1]  # message text
    assert [t.id for t in s.list_threads("pyinstaller")] == [t2]  # title
    assert [t.id for t in s.list_threads("gradio_cli")] == [t2]  # prefix match, underscore escaped
    assert s.list_threads('quote " and * stars') == []  # FTS syntax can't break the query
    assert s.get_thread(t1).message_count == 2
    msgs = s.messages(t1)
    assert msgs[1].thinking == "hmm" and msgs[1].tok_per_s == 42.0

    s.delete_thread(t1)
    assert s.get_thread(t1) is None and s.messages(t1) == []
    assert [t.id for t in s.list_threads("cors")] == []


def test_external_conversation_grouping(tmp_path):
    s = store(tmp_path)
    sys_msg = {"role": "system", "content": "You are helpful"}
    turn1 = [sys_msg, {"role": "user", "content": "Explain asyncio"}]
    t = s.record_external_turn("VS Code", "qwen3-coder:30b", turn1, "It is an event loop.", eval_count=5)
    turn2 = [*turn1, {"role": "assistant", "content": "It is an event loop. "},  # client re-sends with trailing space
             {"role": "user", "content": "Show an example"}]
    t_again = s.record_external_turn("VS Code", "qwen3-coder:30b", turn2, "asyncio.run(main())")
    assert t_again == t
    roles = [m.role for m in s.messages(t)]
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert s.get_thread(t).source == "VS Code" and s.get_thread(t).title == "Explain asyncio"

    # A different conversation starts its own thread.
    other = s.record_external_turn("VS Code", "m", [{"role": "user", "content": "Unrelated"}], "ok")
    assert other != t


def test_openai_content_parts(tmp_path):
    s = store(tmp_path)
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Describe"}, {"type": "image_url"}]}]
    t = s.record_external_turn("openai-python", "m", msgs, "A cat")
    assert s.messages(t)[0].content == "Describe"
    assert conversation_hash(msgs) == conversation_hash([{"role": "user", "content": "Describe"}])


def test_request_log_benchmarks_sessions(tmp_path):
    s = store(tmp_path)
    s.log_request(method="POST", path="/v1/chat/completions", client="Cline", model="m", status=200,
                  tok_per_s=50.0, kind="chat")
    assert s.recent_requests()[0]["client"] == "Cline"
    s.add_benchmark(accelerator="L4", model="m", tok_per_s=40, ttft_ms=300)
    s.add_benchmark(accelerator="L4", model="m", tok_per_s=50)
    assert s.best_measured()[("m", "L4")] == 45
    sid = s.start_session("rt-1", "colab", "L4", "NVIDIA L4", at=0)
    s.end_session(sid, "idle", 1.5, estimated=False, at=1800)
    assert s.sessions()[0]["units_used"] == 1.5


def test_markdown_export(tmp_path):
    s = store(tmp_path)
    t = s.create_thread("What: is <this>?")
    s.add_message(t, "user", "Hello")
    s.add_message(t, "assistant", "Hi!", thinking="greeting", model="qwen3:8b", eval_count=2, tok_per_s=30)
    md = thread_to_markdown(s, t)
    assert md.startswith("# What: is <this>?") and "## You" in md and "<summary>Thinking</summary>" in md
    assert "30.0 tok/s" in md
    p1 = export_thread(s, t, tmp_path / "out")
    p2 = export_thread(s, t, tmp_path / "out")
    assert p1.name == "What is this.md" and p2.name == "What is this (2).md"


def test_titles_and_filenames():
    assert make_title("  a\n b  ") == "a b"
    assert len(make_title("x" * 200)) == 60
    assert safe_filename("CON?.") == "_CON.md"
    assert safe_filename("lpt1") == "_lpt1.md"
    assert safe_filename("///") == "chat.md"


def test_reopen_keeps_data(tmp_path):
    s = store(tmp_path)
    s.create_thread("persist me")
    s.close()
    assert store(tmp_path).list_threads()[0].title == "persist me"

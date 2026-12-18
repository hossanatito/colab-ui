from colab_bridge.store.db import HistoryStore, make_title, prefix_hashes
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
    assert prefix_hashes(msgs) == prefix_hashes([{"role": "user", "content": "Describe"}])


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


def test_reads_stay_consistent_while_other_threads_write(tmp_path):
    """Gradio reads from worker threads while the proxy writes on the event loop (one shared connection)."""
    import threading
    import time

    s = HistoryStore(str(tmp_path / "h.db"))
    t0 = s.create_thread("seed")
    for i in range(30):
        s.add_message(t0, "user", f"hello {i}")
    stop = time.time() + 1.5
    problems: list[str] = []

    def reader():
        while time.time() < stop:
            try:
                ms = s.messages(t0)
                if len(ms) != 30 or any(m.thread_id != t0 for m in ms):
                    problems.append("wrong rows")
                s.list_threads()
            except Exception as exc:  # noqa: BLE001 - any error is the failure we're looking for
                problems.append(repr(exc))

    def writer():
        while time.time() < stop:
            t = s.record_external_turn("x", "m", [{"role": "user", "content": "q"}], "r")
            s.log_request(method="POST", path="/x")
            s.delete_thread(t)

    threads = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=writer) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert problems == []


def test_same_opening_from_two_apps_stays_in_two_threads(tmp_path):
    s = HistoryStore(str(tmp_path / "h.db"))
    a = s.record_external_turn("VS Code", "m", [{"role": "user", "content": "hi"}], "Hello!")
    b = s.record_external_turn("curl", "m", [{"role": "user", "content": "hi"}], "Hello!")
    turn2 = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}]
    assert s.record_external_turn("VS Code", "m", [*turn2, {"role": "user", "content": "A?"}], "a") == a
    assert s.record_external_turn("curl", "m", [*turn2, {"role": "user", "content": "B?"}], "b") == b


def test_changing_system_prompt_keeps_one_thread(tmp_path):
    s = HistoryStore(str(tmp_path / "h.db"))
    t = s.record_external_turn("Continue", "m", [{"role": "system", "content": "Time 10:00"},
                                                 {"role": "user", "content": "q1"}], "a1")
    again = s.record_external_turn("Continue", "m", [{"role": "system", "content": "Time 10:01"},
                                                     {"role": "user", "content": "q1"},
                                                     {"role": "assistant", "content": "a1"},
                                                     {"role": "user", "content": "q2"}], "a2")
    assert again == t and [m.content for m in s.messages(t)] == ["Time 10:00", "q1", "a1", "q2", "a2"]


def _u(t):
    return {"role": "user", "content": t}


def _a(t):
    return {"role": "assistant", "content": t}


def test_a_regenerated_reply_stays_in_its_thread(tmp_path):
    s = HistoryStore(str(tmp_path / "h.db"))
    t = s.record_external_turn("Open WebUI", "m", [_u("q1")], "a1")
    assert s.record_external_turn("Open WebUI", "m", [_u("q1"), _a("a1"), _u("q2")], "a2") == t
    # Regenerate: the same request again, with a new answer.
    assert s.record_external_turn("Open WebUI", "m", [_u("q1"), _a("a1"), _u("q2")], "a2 again") == t
    assert [m.content for m in s.messages(t)] == ["q1", "a1", "q2", "a2", "a2 again"]
    # ...and the conversation can carry on from the regenerated answer.
    assert s.record_external_turn("Open WebUI", "m", [_u("q1"), _a("a1"), _u("q2"), _a("a2 again"), _u("q3")],
                                  "a3") == t


def test_an_edited_last_message_stays_in_its_thread(tmp_path):
    s = HistoryStore(str(tmp_path / "h.db"))
    t = s.record_external_turn("Open WebUI", "m", [_u("q1")], "a1")
    s.record_external_turn("Open WebUI", "m", [_u("q1"), _a("a1"), _u("q2")], "a2")
    assert s.record_external_turn("Open WebUI", "m", [_u("q1"), _a("a1"), _u("q2, reworded")], "a2b") == t
    assert [m.content for m in s.messages(t)][-2:] == ["q2, reworded", "a2b"]


def test_agent_tool_steps_stay_in_one_thread(tmp_path):
    s = HistoryStore(str(tmp_path / "h.db"))
    ask = [{"role": "system", "content": "You are Cline. Time: 10:00"}, _u("Fix the bug")]
    t = s.record_external_turn("Cline", "m", ask, "", tool_calls=["read_file"])
    call = {"role": "assistant", "content": None,
            "tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]}
    step2 = [{"role": "system", "content": "You are Cline. Time: 10:01"}, _u("Fix the bug"), call,
             {"role": "tool", "content": "def f(): ..."}]
    assert s.record_external_turn("Cline", "m", step2, "Fixed it.") == t
    assert [(m.role, m.content) for m in s.messages(t)] == [
        ("system", "You are Cline. Time: 10:00"), ("user", "Fix the bug"), ("assistant", "Called tool: read_file"),
        ("tool", "def f(): ..."), ("assistant", "Fixed it.")]
    assert len(s.list_threads()) == 1


def test_a_new_chat_with_a_familiar_first_message_is_a_new_thread(tmp_path):
    s = HistoryStore(str(tmp_path / "h.db"))
    first = s.record_external_turn("curl", "m", [_u("hi")], "Hello!")
    assert s.record_external_turn("curl", "m", [_u("hi")], "Hey there") != first


def test_an_existing_v1_database_is_upgraded(tmp_path):
    import sqlite3
    from importlib import resources
    path = tmp_path / "h.db"
    db = sqlite3.connect(path)
    db.executescript(resources.files("colab_bridge.store").joinpath("schema.sql").read_text(encoding="utf-8"))
    db.execute("PRAGMA user_version = 1")
    db.execute("INSERT INTO threads(title, source, created_at, updated_at) VALUES ('old', 'ui', 1, 1)")
    db.commit()
    db.close()
    s = HistoryStore(str(path))
    assert [t.title for t in s.list_threads()] == ["old"]
    t = s.record_external_turn("curl", "m", [_u("q")], "a")  # uses the new table
    assert s.record_external_turn("curl", "m", [_u("q"), _a("a"), _u("q2")], "a2") == t


def test_last_context_is_the_latest_counted_reply(tmp_path):
    s = store(tmp_path)
    t = s.create_thread("x")
    assert s.last_context(t) == 0
    s.add_message(t, "user", "hi")
    s.add_message(t, "assistant", "a", prompt_tokens=100, eval_count=20)
    s.add_message(t, "user", "more")
    s.add_message(t, "assistant", "b (stopped, not counted)")
    assert s.last_context(t) == 120


def test_an_external_turn_is_saved_whole_or_not_at_all(tmp_path, monkeypatch):
    s = store(tmp_path)
    msgs = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"}]
    real = s.add_message
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise OSError("disk full")
        return real(*a, **k)

    monkeypatch.setattr(s, "add_message", flaky)
    try:
        s.record_external_turn("app", "m", msgs, "four")
    except OSError:
        pass
    assert s.list_threads() == [] and len(calls) == 3  # no half-saved chat left behind
    monkeypatch.setattr(s, "add_message", real)
    tid = s.record_external_turn("app", "m", msgs, "four")
    assert [m.content for m in s.messages(tid)] == ["one", "two", "three", "four"]

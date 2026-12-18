"""SQLite history: chats, the proxy request log, speed tests and GPU sessions.

Stored at ``%APPDATA%\\GC-Labs\\history.db``. Calls are short and
synchronous, guarded by a lock so the proxy, UI and watchdogs (all on one event
loop, plus the tray thread) can share one connection safely.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from ..config import history_db_path

SCHEMA_VERSION = 3
TITLE_MAX = 60


@dataclass(frozen=True)
class Thread:
    id: int
    title: str
    source: str
    model: str | None
    created_at: float
    updated_at: float
    message_count: int = 0


@dataclass(frozen=True)
class Message:
    id: int
    thread_id: int
    role: str
    content: str
    thinking: str | None
    model: str | None
    created_at: float
    eval_count: int | None = None
    eval_ms: float | None = None
    prompt_tokens: int | None = None
    ttft_ms: float | None = None
    tok_per_s: float | None = None
    attachments: str | None = None  # JSON list of {"path", "name", "kind"}: files sent with a user message

    @property
    def files(self) -> list[dict[str, Any]]:
        try:
            items = json.loads(self.attachments) if self.attachments else []
        except ValueError:
            return []
        return [a for a in items if isinstance(a, dict) and isinstance(a.get("path"), str)]


_EMPTY_HASH = hashlib.sha256(b"").hexdigest()
# A thread is only continued on a match that includes a reply: a first message alone ("hi") is too common
# to say two conversations are the same one.
MIN_MATCH_TURNS = 2


def prefix_hashes(messages: Sequence[dict[str, Any]], start: str = _EMPTY_HASH) -> list[str]:
    """Hashes of every opening of a conversation: ``[h(m1), h(m1, m2), ...]``.

    Chained (each hash covers the one before it), so all of them cost one pass over the text, even for an
    agent conversation full of large tool outputs. Only role and text count, so a client that resends a
    message with different formatting (content parts, trailing spaces, null for "") still matches.
    """
    out, h = [], start
    for m in messages:
        if m.get("role") not in ("system", "user", "assistant", "tool"):
            continue
        part = json.dumps([m.get("role", ""), _text(m.get("content")).strip()], ensure_ascii=False)
        h = hashlib.sha256(f"{h}\n{part}".encode()).hexdigest()
        out.append(h)
    return out


def tool_summary(names: Sequence[str]) -> str:
    """What a reply that only called tools shows in the history."""
    return f"Called tool{'s' if len(names) > 1 else ''}: {', '.join(names)}" if names else ""


def _call_names(message: dict[str, Any]) -> list[str]:
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [c["function"]["name"] for c in calls if isinstance(c, dict) and isinstance(c.get("function"), dict)
            and isinstance(c["function"].get("name"), str)]


def _text(content: Any) -> str:
    """OpenAI-style content may be a list of parts; keep only the text parts."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return "" if content is None else str(content)


def make_title(text: str) -> str:
    line = " ".join(_text(text).split())
    return (line[: TITLE_MAX - 1] + "…") if len(line) > TITLE_MAX else (line or "New chat")


class HistoryStore:
    def __init__(self, path: Path | str | None = None):
        self.path = str(path or history_db_path())
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self._db.execute("PRAGMA journal_mode = WAL")
                # Safe with WAL (a crash can't corrupt the file); commits skip the wait for the disk.
                self._db.execute("PRAGMA synchronous = NORMAL")
            self._migrate()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------ plumbing
    def _migrate(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"history.db is from a newer version of the app (schema {version})")
        if version < 1:
            sql = resources.files(__package__).joinpath("schema.sql").read_text(encoding="utf-8")
            self._db.executescript(sql)
        if version < 2:
            # Every point an external conversation reached, so a request continues the thread it shares the
            # longest opening with (a regenerated reply, an agent's tool steps), not only the latest point.
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS thread_points (
                    thread_id INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                    source    TEXT    NOT NULL,
                    hash      TEXT    NOT NULL,
                    PRIMARY KEY (source, hash, thread_id)
                ) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS idx_thread_points_thread ON thread_points(thread_id);
            """)
        if version < 3:
            # Files sent with a message (images for vision models, text files), and the model and parameters
            # a dashboard chat last used, so reopening it picks them up again.
            columns = {r["name"] for r in self._db.execute("PRAGMA table_info(messages)")}
            if "attachments" not in columns:
                self._db.execute("ALTER TABLE messages ADD COLUMN attachments TEXT")
            columns = {r["name"] for r in self._db.execute("PRAGMA table_info(threads)")}
            if "settings" not in columns:
                self._db.execute("ALTER TABLE threads ADD COLUMN settings TEXT")
        if version < SCHEMA_VERSION:
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    # One connection is shared by the event loop and Gradio's worker threads. Every statement, and reading
    # its rows, happens under the lock: rows fetched after releasing it can come from another thread's query.
    def _run(self, sql: str, params: Iterable[Any] = ()) -> int:
        """Run a write; return the new row's id (for an INSERT)."""
        with self._lock:
            return int(self._db.execute(sql, tuple(params)).lastrowid or 0)

    def _all(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, tuple(params)).fetchall()

    def _one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, tuple(params)).fetchone()

    def _tx(self, statements: Sequence[tuple[str, Iterable[Any]]]) -> list[int]:
        """Run writes in one transaction; return each statement's new row id."""
        with self._transaction():
            return [int(self._db.execute(sql, tuple(p)).lastrowid or 0) for sql, p in statements]

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[None]:
        """One transaction, under the lock; inside another, it joins that one."""
        with self._lock:
            if self._db.in_transaction:
                yield
                return
            self._db.execute("BEGIN")
            try:
                yield
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------ threads
    def create_thread(self, title: str = "New chat", *, source: str = "ui", model: str | None = None,
                      at: float | None = None) -> int:
        now = at or time.time()
        return self._run("INSERT INTO threads(title, source, model, created_at, updated_at) VALUES (?,?,?,?,?)",
                         (make_title(title), source, model, now, now))

    def rename_thread(self, thread_id: int, title: str) -> None:
        self._run("UPDATE threads SET title=? WHERE id=?", (make_title(title), thread_id))

    def delete_thread(self, thread_id: int) -> list[str]:
        """Delete a chat; returns the paths of the files sent in it, for the caller to remove."""
        files = self.attachment_paths(thread_id)
        self._run("DELETE FROM threads WHERE id=?", (thread_id,))
        return files

    def delete_threads(self, thread_ids: Iterable[int]) -> list[str]:
        """Delete several chats at once, all or none; returns the paths of the files sent in them."""
        ids = sorted({int(t) for t in thread_ids})
        with self._lock:  # an external client's next turn can't land in a chat between the two steps
            files = [f for t in ids for f in self.attachment_paths(t)]
            self._tx([("DELETE FROM threads WHERE id=?", (t,)) for t in ids])
        return files

    def count_threads(self) -> int:
        row = self._one("SELECT COUNT(*) AS n FROM threads")
        return int(row["n"]) if row else 0

    def delete_all_threads(self) -> list[str]:
        """Delete every chat, from the dashboard and from apps; returns the paths of the files sent in them."""
        with self._lock:
            files = self.attachment_paths()
            self._run("DELETE FROM threads")
        return files

    def attachment_paths(self, thread_id: int | None = None) -> list[str]:
        """Files referenced by one chat's messages (or by every chat)."""
        sql = "SELECT attachments FROM messages WHERE attachments IS NOT NULL"
        rows = self._all(sql + " AND thread_id=?", (thread_id,)) if thread_id is not None else self._all(sql)
        out: list[str] = []
        for r in rows:
            out += [a["path"] for a in Message(0, 0, "", "", None, None, 0, attachments=r["attachments"]).files]
        return out

    def thread_settings(self, thread_id: int) -> dict[str, Any]:
        """The model and parameters a dashboard chat last used ({} if none were saved)."""
        row = self._one("SELECT settings FROM threads WHERE id=?", (thread_id,))
        try:
            value = json.loads(row["settings"]) if row and row["settings"] else {}
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}

    def set_thread_settings(self, thread_id: int, settings: dict[str, Any]) -> None:
        self._run("UPDATE threads SET settings=? WHERE id=?", (json.dumps(settings), thread_id))

    def all_threads(self) -> list[Thread]:
        return [_thread(r) for r in self._all(
            "SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id=t.id) AS n FROM threads t "
            "ORDER BY t.created_at, t.id")]

    def get_thread(self, thread_id: int) -> Thread | None:
        row = self._one(
            "SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id=t.id) AS n FROM threads t WHERE id=?",
            (thread_id,))
        return _thread(row) if row else None

    def list_threads(self, search: str = "", *, limit: int = 100, source: str | None = None) -> list[Thread]:
        """Most recent first. ``search`` matches titles and message text."""
        params: list[Any] = []
        where = []
        if source:
            where.append("t.source = ?")
            params.append(source)
        if search.strip():
            fts = _fts_query(search)
            where.append("(t.title LIKE ? ESCAPE '\\' OR t.id IN "
                         "(SELECT thread_id FROM messages_fts WHERE messages_fts MATCH ?))")
            params += [f"%{_like_escape(search.strip())}%", fts]
        sql = ("SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id=t.id) AS n FROM threads t "
               + (f"WHERE {' AND '.join(where)} " if where else "")
               + "ORDER BY t.updated_at DESC, t.id DESC LIMIT ?")
        params.append(limit)
        return [_thread(r) for r in self._all(sql, params)]

    def thread_at(self, source: str, point: str) -> int | None:
        """The one thread from ``source`` that reached ``point``; None if none did, or several did."""
        rows = self._all("SELECT DISTINCT thread_id FROM thread_points WHERE source=? AND hash=? LIMIT 2",
                         (source, point))
        return int(rows[0]["thread_id"]) if len(rows) == 1 else None

    def _add_points(self, thread_id: int, source: str, points: Sequence[str]) -> None:
        sql = "INSERT OR IGNORE INTO thread_points(thread_id, source, hash) VALUES (?,?,?)"
        self._tx([(sql, (thread_id, source, h)) for h in points])  # one transaction

    # ------------------------------------------------------------ messages
    def add_message(self, thread_id: int, role: str, content: str, *, thinking: str | None = None,
                    model: str | None = None, at: float | None = None, eval_count: int | None = None,
                    eval_ms: float | None = None, prompt_tokens: int | None = None,
                    ttft_ms: float | None = None, tok_per_s: float | None = None,
                    attachments: Sequence[dict[str, Any]] = ()) -> int:
        now = at or time.time()
        ids = self._tx([
            ("INSERT INTO messages(thread_id, role, content, thinking, model, created_at, eval_count, eval_ms, "
             "prompt_tokens, ttft_ms, tok_per_s, attachments) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
             (thread_id, role, _text(content), thinking, model, now, eval_count, eval_ms, prompt_tokens,
              ttft_ms, tok_per_s, json.dumps(list(attachments)) if attachments else None)),
            ("UPDATE threads SET updated_at=?, model=COALESCE(?, model) WHERE id=?", (now, model, thread_id)),
        ])
        return ids[0]

    def last_context(self, thread_id: int) -> int:
        """Tokens the chat's latest counted reply used: its prompt plus its answer (0 if none was counted)."""
        row = self._one("SELECT COALESCE(prompt_tokens, 0) + COALESCE(eval_count, 0) AS n FROM messages "
                        "WHERE thread_id=? AND role='assistant' AND (prompt_tokens > 0 OR eval_count > 0) "
                        "ORDER BY id DESC LIMIT 1", (thread_id,))
        return int(row["n"]) if row else 0

    def messages(self, thread_id: int) -> list[Message]:
        rows = self._all("SELECT * FROM messages WHERE thread_id=? ORDER BY id", (thread_id,))
        return [Message(**{k: r[k] for k in r.keys()}) for r in rows]

    def delete_messages_from(self, thread_id: int, message_id: int) -> None:
        """Drop ``message_id`` and everything after it in the chat (to regenerate or edit a turn)."""
        self._run("DELETE FROM messages WHERE thread_id=? AND id>=?", (thread_id, message_id))

    # ------------------------------------------------------------ external conversations
    def record_external_turn(self, source: str, model: str | None, request_messages: Sequence[dict[str, Any]],
                             reply: str, *, thinking: str | None = None, tool_calls: Sequence[str] = (),
                             **metrics: Any) -> int:
        """Save one request/response from an external client, continuing its thread when possible.

        The request joins the thread from the same client that it shares the longest opening with: the
        usual next turn, a regenerated reply (the same request again), an edited last message, or an
        agent's next step after tool calls. Matching leaves out system messages: agent clients (Continue,
        Cline) put the time or open files there, which changes every turn.
        """
        msgs = [m for m in request_messages if m.get("role") in ("system", "user", "assistant", "tool")]
        turns = [m for m in msgs if m.get("role") != "system"]
        points = prefix_hashes(turns)
        # One transaction: find-then-create can't interleave with another turn from the same client, and
        # the whole turn is written (and committed) at once.
        with self._transaction():
            thread_id, known = None, 0
            for n in range(len(points), MIN_MATCH_TURNS - 1, -1):
                thread_id = self.thread_at(source, points[n - 1])
                if thread_id is not None:
                    known = n
                    break
            if thread_id is None:
                first_user = next((m.get("content") for m in msgs if m.get("role") == "user"), "")
                thread_id = self.create_thread(_text(first_user) or f"{source} chat", source=source, model=model)
                new = msgs  # store the whole visible conversation once
            else:
                new = turns[known:]  # what the thread hasn't seen yet (nothing, for a regenerated reply)
            for m in new:
                text = _text(m.get("content"))
                if m.get("role") == "assistant" and not text.strip():
                    text = tool_summary(_call_names(m))
                self.add_message(thread_id, m["role"], text, model=model)
            self.add_message(thread_id, "assistant", reply if reply.strip() else tool_summary(tool_calls),
                             thinking=thinking, model=model, **metrics)
            # Hash the reply as the client will resend it (its text, "" for a tool-only reply).
            after = prefix_hashes([{"role": "assistant", "content": reply}], points[-1] if points else _EMPTY_HASH)
            self._add_points(thread_id, source, [*points, *after])
            return thread_id

    # ------------------------------------------------------------ request log
    def log_request(self, *, method: str, path: str, client: str | None = None, model: str | None = None,
                    status: int | None = None, duration_ms: float | None = None, ttft_ms: float | None = None,
                    eval_count: int | None = None, tok_per_s: float | None = None, kind: str | None = None,
                    thread_id: int | None = None, error: str | None = None, at: float | None = None) -> int:
        return self._run(
            "INSERT INTO requests_log(at, client, method, path, model, status, duration_ms, ttft_ms, eval_count, "
            "tok_per_s, kind, thread_id, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (at or time.time(), client, method, path, model, status, duration_ms, ttft_ms, eval_count, tok_per_s,
             kind, thread_id, error))

    def recent_requests(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = self._all("SELECT * FROM requests_log ORDER BY at DESC, id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def prune_requests(self, keep: int = 10_000) -> None:
        self._run("DELETE FROM requests_log WHERE id NOT IN (SELECT id FROM requests_log ORDER BY id DESC LIMIT ?)",
                   (keep,))

    # ------------------------------------------------------------ benchmarks
    def add_benchmark(self, *, accelerator: str, model: str, tok_per_s: float, gpu_name: str | None = None,
                      num_ctx: int | None = None, ttft_ms: float | None = None, eval_count: int | None = None,
                      source: str = "speed_test", at: float | None = None) -> int:
        return self._run(
            "INSERT INTO benchmarks(at, accelerator, gpu_name, model, num_ctx, ttft_ms, tok_per_s, eval_count, source)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (at or time.time(), accelerator, gpu_name, model, num_ctx, ttft_ms, tok_per_s, eval_count, source))

    def best_measured(self) -> dict[tuple[str, str], float]:
        """(model, accelerator) -> median-ish (average) measured tok/s, for the Guide tab."""
        rows = self._all("SELECT model, accelerator, AVG(tok_per_s) AS v FROM benchmarks "
                         "GROUP BY model, accelerator")
        return {(r["model"], r["accelerator"]): float(r["v"]) for r in rows}

    # ------------------------------------------------------------ runtime sessions
    def start_session(self, runtime_id: str, backend: str, accelerator: str | None, gpu_name: str | None,
                      at: float | None = None) -> int:
        return self._run("INSERT INTO runtime_sessions(runtime_id, backend, accelerator, gpu_name, started_at) "
                         "VALUES (?,?,?,?,?)", (runtime_id, backend, accelerator, gpu_name, at or time.time()))

    def end_session(self, session_id: int, reason: str, units_used: float | None, estimated: bool,
                    at: float | None = None) -> None:
        self._run("UPDATE runtime_sessions SET ended_at=?, end_reason=?, units_used=?, units_estimated=? "
                   "WHERE id=?", (at or time.time(), reason, units_used, int(estimated), session_id))

    def sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._all("SELECT * FROM runtime_sessions ORDER BY started_at DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]


def _thread(row: sqlite3.Row) -> Thread:
    return Thread(row["id"], row["title"], row["source"], row["model"], row["created_at"], row["updated_at"],
                  row["n"] if "n" in row.keys() else 0)


def _like_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _fts_query(search: str) -> str:
    """Turn free text into a safe FTS5 query: each word becomes a quoted prefix term."""
    words = [w.replace('"', '""') for w in search.split() if w.strip()]
    return " ".join(f'"{w}"*' for w in words) or '""'

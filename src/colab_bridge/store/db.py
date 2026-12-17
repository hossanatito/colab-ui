"""SQLite history: chats, the proxy request log, speed tests and GPU sessions.

Stored at ``%APPDATA%\\GC-Labs\\history.db``. Calls are short and
synchronous, guarded by a lock so the proxy, UI and watchdogs (all on one event
loop, plus the tray thread) can share one connection safely.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from ..config import history_db_path

SCHEMA_VERSION = 1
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


def conversation_hash(messages: Sequence[dict[str, Any]]) -> str:
    """Stable hash of a conversation's role/content sequence.

    External clients resend the whole conversation every turn. After each reply we
    store the hash of (request messages + reply); the next request's messages minus
    its newest user turn hash to the same value, which identifies the thread.
    """
    norm = [{"role": m.get("role", ""), "content": _text(m.get("content")).strip()} for m in messages
            if m.get("role") in ("system", "user", "assistant", "tool")]
    return hashlib.sha256(json.dumps(norm, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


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
        with self._lock:
            self._db.execute("BEGIN")
            try:
                out = [int(self._db.execute(sql, tuple(p)).lastrowid or 0) for sql, p in statements]
                self._db.execute("COMMIT")
                return out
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

    def delete_thread(self, thread_id: int) -> None:
        self._run("DELETE FROM threads WHERE id=?", (thread_id,))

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

    def find_thread_by_prefix(self, prefix_hash: str, source: str | None = None) -> int | None:
        """The thread whose conversation so far hashes to ``prefix_hash``, from the same client.

        Two conversations from different apps (or two that open identically in one app) can share a prefix:
        only a single match from the same source is trusted; otherwise a new thread is safer than a mix-up.
        """
        sql, params = "SELECT id FROM threads WHERE prefix_hash=?", [prefix_hash]
        if source is not None:
            sql += " AND source=?"
            params.append(source)
        rows = self._all(sql + " ORDER BY updated_at DESC LIMIT 2", params)
        return int(rows[0]["id"]) if len(rows) == 1 else None

    def set_prefix_hash(self, thread_id: int, prefix_hash: str | None) -> None:
        self._run("UPDATE threads SET prefix_hash=? WHERE id=?", (prefix_hash, thread_id))

    # ------------------------------------------------------------ messages
    def add_message(self, thread_id: int, role: str, content: str, *, thinking: str | None = None,
                    model: str | None = None, at: float | None = None, eval_count: int | None = None,
                    eval_ms: float | None = None, prompt_tokens: int | None = None,
                    ttft_ms: float | None = None, tok_per_s: float | None = None) -> int:
        now = at or time.time()
        ids = self._tx([
            ("INSERT INTO messages(thread_id, role, content, thinking, model, created_at, eval_count, eval_ms, "
             "prompt_tokens, ttft_ms, tok_per_s) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
             (thread_id, role, _text(content), thinking, model, now, eval_count, eval_ms, prompt_tokens,
              ttft_ms, tok_per_s)),
            ("UPDATE threads SET updated_at=?, model=COALESCE(?, model) WHERE id=?", (now, model, thread_id)),
        ])
        return ids[0]

    def messages(self, thread_id: int) -> list[Message]:
        rows = self._all("SELECT * FROM messages WHERE thread_id=? ORDER BY id", (thread_id,))
        return [Message(**{k: r[k] for k in r.keys()}) for r in rows]

    # ------------------------------------------------------------ external conversations
    def record_external_turn(self, source: str, model: str | None, request_messages: Sequence[dict[str, Any]],
                             reply: str, *, thinking: str | None = None, **metrics: Any) -> int:
        """Save one request/response from an external client, continuing its thread when possible.

        Threads are matched on the conversation without its system messages: agent clients (Continue, Cline)
        put the time or open files in the system prompt, which changes every turn.
        """
        msgs = [m for m in request_messages if m.get("role") in ("system", "user", "assistant", "tool")]
        turns = [m for m in msgs if m.get("role") != "system"]
        with self._lock:  # find-then-create must not interleave with another turn from the same client
            thread_id = (self.find_thread_by_prefix(conversation_hash(turns[:-1]), source)
                         if len(turns) > 1 else None)
            if thread_id is None:
                first_user = next((m.get("content") for m in msgs if m.get("role") == "user"), "")
                thread_id = self.create_thread(_text(first_user) or f"{source} chat", source=source, model=model)
                new = msgs  # store the whole visible conversation once
            else:
                new = turns[-1:]
            for m in new:
                self.add_message(thread_id, m["role"], _text(m.get("content")), model=model)
            self.add_message(thread_id, "assistant", reply, thinking=thinking, model=model, **metrics)
            self.set_prefix_hash(thread_id, conversation_hash([*turns, {"role": "assistant", "content": reply}]))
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

    def benchmarks(self, model: str | None = None, accelerator: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM benchmarks WHERE 1=1", []
        if model:
            sql += " AND model=?"
            params.append(model)
        if accelerator:
            sql += " AND accelerator=?"
            params.append(accelerator)
        return [dict(r) for r in self._all(sql + " ORDER BY at DESC", params)]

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

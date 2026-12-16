-- Colab-Ollama Bridge history database. Version tracked in PRAGMA user_version.

CREATE TABLE IF NOT EXISTS threads (
    id          INTEGER PRIMARY KEY,
    title       TEXT    NOT NULL DEFAULT 'New chat',
    source      TEXT    NOT NULL DEFAULT 'ui',     -- 'ui' or an external client name ('VS Code', 'openai-python', ...)
    model       TEXT,
    created_at  REAL    NOT NULL,
    updated_at  REAL    NOT NULL,
    -- For external clients that resend the whole conversation each turn: a hash of the
    -- message prefix lets a follow-up request land in the same thread.
    prefix_hash TEXT
);
CREATE INDEX IF NOT EXISTS idx_threads_updated ON threads(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_threads_prefix ON threads(prefix_hash);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY,
    thread_id   INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    role        TEXT    NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
    content     TEXT    NOT NULL DEFAULT '',
    thinking    TEXT,
    model       TEXT,
    created_at  REAL    NOT NULL,
    -- Generation metrics (assistant messages)
    eval_count     INTEGER,
    eval_ms        REAL,
    prompt_tokens  INTEGER,
    ttft_ms        REAL,
    tok_per_s      REAL
);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, id);

-- Full-text search over message content (and thread titles via the trigger below).
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content, thread_id UNINDEXED, content='messages', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content, thread_id) VALUES (new.id, new.content, new.thread_id);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content, thread_id) VALUES ('delete', old.id, old.content, old.thread_id);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content, thread_id) VALUES ('delete', old.id, old.content, old.thread_id);
    INSERT INTO messages_fts(rowid, content, thread_id) VALUES (new.id, new.content, new.thread_id);
END;

-- Every request through the local proxy (the API & Logs tab). Never stores prompt text.
CREATE TABLE IF NOT EXISTS requests_log (
    id          INTEGER PRIMARY KEY,
    at          REAL    NOT NULL,
    client      TEXT,
    method      TEXT    NOT NULL,
    path        TEXT    NOT NULL,
    model       TEXT,
    status      INTEGER,
    duration_ms REAL,
    ttft_ms     REAL,
    eval_count  INTEGER,
    tok_per_s   REAL,
    kind        TEXT,     -- 'chat', 'completion', 'embedding', 'pull', 'meta'
    thread_id   INTEGER REFERENCES threads(id) ON DELETE SET NULL,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_at ON requests_log(at DESC);

-- Speed-test results ("Run 10s Speed Test" and passive measurements).
CREATE TABLE IF NOT EXISTS benchmarks (
    id          INTEGER PRIMARY KEY,
    at          REAL    NOT NULL,
    accelerator TEXT    NOT NULL,
    gpu_name    TEXT,
    model       TEXT    NOT NULL,
    num_ctx     INTEGER,
    ttft_ms     REAL,
    tok_per_s   REAL    NOT NULL,
    eval_count  INTEGER,
    source      TEXT    NOT NULL DEFAULT 'speed_test'
);
CREATE INDEX IF NOT EXISTS idx_bench_model ON benchmarks(model, accelerator);

-- One row per GPU session, for unit accounting and the history of what ran.
CREATE TABLE IF NOT EXISTS runtime_sessions (
    id           INTEGER PRIMARY KEY,
    runtime_id   TEXT    NOT NULL,
    backend      TEXT    NOT NULL,
    accelerator  TEXT,
    gpu_name     TEXT,
    started_at   REAL    NOT NULL,
    ended_at     REAL,
    end_reason   TEXT,
    units_used   REAL,
    units_estimated INTEGER NOT NULL DEFAULT 1
);

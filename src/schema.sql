PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    pi_session_id TEXT NOT NULL UNIQUE,
    source_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    pi_entry_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('user', 'assistant', 'toolResult', 'bashExecution',
                                      'branch_summary', 'compaction', 'custom_message')),
    body TEXT NOT NULL,
    tool_name TEXT,
    UNIQUE (session_id, pi_entry_id),
    CHECK ((kind = 'toolResult') = (tool_name IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY,
    input_hash BLOB NOT NULL UNIQUE CHECK (length(input_hash) = 32),
    vector BLOB NOT NULL CHECK (length(vector) = 512 * 4)
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    entry_id INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    chunk_no INTEGER NOT NULL CHECK (chunk_no >= 0),
    start_byte INTEGER NOT NULL CHECK (start_byte >= 0),
    end_byte INTEGER NOT NULL CHECK (end_byte > start_byte),
    embedding_id INTEGER NOT NULL REFERENCES embeddings(id),
    UNIQUE (entry_id, chunk_no)
);

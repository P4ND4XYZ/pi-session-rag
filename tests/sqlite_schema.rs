use rusqlite::{Connection, ffi, params};

#[test]
fn rejects_duplicate_pi_session_ids_even_from_different_paths() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(include_str!("../src/schema.sql"))
        .unwrap();

    let insert = "INSERT INTO sessions (pi_session_id, source_path) VALUES (?1, ?2)";
    conn.execute(insert, params!["pi-1", "first.jsonl"])
        .unwrap();
    conn.execute(insert, params!["pi-2", "second.jsonl"])
        .unwrap();

    let err = conn
        .execute(insert, params!["pi-1", "copy.jsonl"])
        .unwrap_err();
    assert_eq!(
        err.sqlite_error().map(|err| err.extended_code),
        Some(ffi::SQLITE_CONSTRAINT_UNIQUE),
    );
}

#[test]
fn enforces_entry_identity_and_chunk_references() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(include_str!("../src/schema.sql"))
        .unwrap();
    conn.execute_batch(
        "INSERT INTO sessions VALUES (1, 'one', 'one.jsonl'), (2, 'two', 'two.jsonl');
         INSERT INTO entries VALUES (1, 1, 'a', 'user', 'hi', NULL), (2, 2, 'a', 'user', 'hi', NULL);
         INSERT INTO embeddings VALUES (1, zeroblob(32), zeroblob(2048));
         INSERT INTO chunks VALUES (1, 1, 0, 0, 2, 1), (2, 2, 0, 0, 2, 1);",
    ).unwrap();
    for (sql, expected) in [
        (
            "INSERT INTO entries VALUES (3, 1, 'a', 'user', 'hi', NULL)",
            ffi::SQLITE_CONSTRAINT_UNIQUE,
        ),
        (
            "INSERT INTO chunks VALUES (3, 1, 1, 0, 1, 999)",
            ffi::SQLITE_CONSTRAINT_FOREIGNKEY,
        ),
    ] {
        let err = conn.execute(sql, []).unwrap_err();
        assert_eq!(
            err.sqlite_error().map(|err| err.extended_code),
            Some(expected)
        );
    }
    conn.execute("DELETE FROM sessions WHERE id = 1", [])
        .unwrap();
    let remaining: i64 = conn
        .query_row("SELECT entry_id FROM chunks", [], |row| row.get(0))
        .unwrap();
    assert_eq!(remaining, 2);
}

use std::{fs, path::Path};

use pi_rag::{
    db::open_import,
    error::{Error, Result},
    import::{Sources, import},
    model::{DIMENSIONS, DOCUMENT_PREFIX, Embedder},
};
use rusqlite::Connection;
use serde_json::{Value, json};

mod common;
use common::TestDir;

#[derive(Default)]
struct Embed {
    calls: Vec<String>,
    fail: bool,
}

impl Embedder for Embed {
    fn token_count(&mut self, input: &str) -> Result<usize> {
        assert!(input.starts_with(DOCUMENT_PREFIX));
        Ok(input.chars().count() + 2)
    }

    fn embed(&mut self, input: &str) -> Result<Vec<f32>> {
        self.calls.push(input.to_owned());
        if self.fail && input.ends_with("fail inference") {
            return Err(Error::new("MODEL_ERROR", "injected model failure"));
        }
        let mut vector = vec![0.0; DIMENSIONS];
        vector[0] = 1.0;
        Ok(vector)
    }
}

fn write(file: &Path, id: &str, entries: &[Value]) {
    let header = json!({"type":"session", "version":3, "id":id});
    let text = std::iter::once(&header)
        .chain(entries)
        .map(|value| format!("{value}\n"))
        .collect::<String>();
    fs::write(file, text).unwrap();
}

fn user(id: &str, body: &str) -> Value {
    json!({"type":"message", "id":id, "message":{"role":"user", "content":body}})
}

fn entries(db: &Connection) -> Vec<(String, String, String, Option<String>)> {
    db.prepare("SELECT pi_entry_id, kind, body, tool_name FROM entries ORDER BY pi_entry_id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn imports_every_branch_and_only_displayed_text_for_the_seven_kinds() {
    let dir = TestDir::new();
    let file = dir.0.join("fixture.jsonl");
    write(
        &file,
        "fixture",
        &[
            user("01", "root"),
            json!({"type":"message","id":"02","parentId":"01","message":{"role":"assistant","content":[
            {"type":"thinking","thinking":"private thought"}, {"type":"text","text":"branch A"},
            {"type":"toolCall","name":"bash","arguments":{"command":"raw args"}}, {"type":"text","text":"second block"}]}}),
            json!({"type":"message","id":"03","parentId":"01","message":{"role":"toolResult","toolName":"bash","isError":true,"content":[
            {"type":"text","text":"error output"},{"type":"image","data":"image data"}]}}),
            json!({"type":"message","id":"04","parentId":"03","message":{"role":"bashExecution","command":"cmd","output":"captured","fullOutputPath":"must-not-read"}}),
            json!({"type":"branch_summary","id":"05","parentId":"missing","summary":"branch summary"}),
            json!({"type":"compaction","id":"06","parentId":"06","summary":"compacted"}),
            json!({"type":"custom_message","id":"07","display":true,"content":"visible extension"}),
            json!({"type":"message","id":"08","message":{"role":"custom","display":true,"content":[{"type":"text","text":"visible role"}]}}),
            json!({"type":"message","id":"09","message":{"role":"custom","display":false,"content":"hidden role"}}),
            json!({"type":"custom_message","id":"10","display":false,"content":"hidden extension"}),
            json!({"type":"custom","id":"11","data":"internal"}),
            json!({"type":"message","id":"12","message":{"role":"system","content":"system prompt"}}),
            json!({"type":"message","id":"13","message":{"role":"user","content":[{"type":"image","data":"image only"}]}}),
            json!({"type":"model_change","id":"14","provider":"setting"}),
            json!({"type":"future_format", "payload":true}),
        ],
    );
    let mut db = open_import(&dir.0.join("test.db")).unwrap();
    let result = import(
        &mut db,
        Sources::collect(&file).unwrap(),
        &mut Embed::default(),
    )
    .unwrap();
    assert_eq!(result.counts.created, 1);
    assert_eq!(result.new_embeddings, 8);
    let stored = entries(&db);
    let expected = [
        ("01", "user", "root", None),
        ("02", "assistant", "branch A\nsecond block", None),
        ("03", "toolResult", "error output", Some("bash")),
        ("04", "bashExecution", "cmd\ncaptured", None),
        ("05", "branch_summary", "branch summary", None),
        ("06", "compaction", "compacted", None),
        ("07", "custom_message", "visible extension", None),
        ("08", "custom_message", "visible role", None),
    ];
    assert_eq!(
        stored
            .iter()
            .map(|(id, kind, text, name)| (
                id.as_str(),
                kind.as_str(),
                text.as_str(),
                name.as_deref()
            ))
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn changes_reuse_input_hashes_and_failure_rolls_back_entire_session() {
    let dir = TestDir::new();
    let file = dir.0.join("a.jsonl");
    let nested = dir.0.join("nested");
    fs::create_dir(&nested).unwrap();
    let other = nested.join("b.jsonl");
    write(
        &file,
        "s",
        &[user("1", "same"), user("2", "old"), user("3", "gone")],
    );
    write(&other, "other", &[user("1", "same")]);
    fs::write(nested.join("ignore.txt"), "not a session").unwrap();
    let mut db = open_import(&dir.0.join("test.db")).unwrap();
    let mut embed = Embed::default();
    let first = import(&mut db, Sources::collect(&dir.0).unwrap(), &mut embed).unwrap();
    assert_eq!((first.counts.created, first.new_embeddings), (2, 3));
    assert_eq!(embed.calls.len(), 3);

    fs::remove_file(other).unwrap();
    write(
        &file,
        "s",
        &[user("3", "gone"), user("2", "old"), user("1", "same")],
    );
    let unchanged = import(&mut db, Sources::collect(&dir.0).unwrap(), &mut embed).unwrap();
    assert_eq!(
        (unchanged.counts.unchanged, unchanged.new_embeddings),
        (1, 0)
    );
    assert_eq!(
        db.query_row("SELECT count(*) FROM sessions", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        2
    );

    write(
        &file,
        "s",
        &[user("1", "new"), user("4", "same"), user("5", "same")],
    );
    let updated = import(&mut db, Sources::collect(&file).unwrap(), &mut embed).unwrap();
    assert_eq!((updated.counts.updated, updated.new_embeddings), (1, 1));
    assert_eq!(
        embed.calls.last().unwrap(),
        &format!("{DOCUMENT_PREFIX}new")
    );
    let snapshot = entries(&db);
    assert!(
        !snapshot
            .iter()
            .any(|(_, _, body, _)| body == "gone" || body == "old")
    );
    let chunk_count = |db: &Connection| {
        db.query_row("SELECT count(*) FROM chunks", [], |r| r.get::<_, i64>(0))
            .unwrap()
    };
    assert_eq!(chunk_count(&db), 4);

    write(
        &file,
        "s",
        &[user("1", "retry me"), user("4", "fail inference")],
    );
    embed.fail = true;
    let err = import(&mut db, Sources::collect(&file).unwrap(), &mut embed).unwrap_err();
    assert_eq!(err.code, "IMPORT_FAILED");
    assert_eq!(err.details.unwrap()["failures"][0]["code"], "MODEL_ERROR");
    assert_eq!(entries(&db), snapshot);
    assert_eq!(chunk_count(&db), 4);
    embed.fail = false;
    let retry = import(&mut db, Sources::collect(&file).unwrap(), &mut embed).unwrap();
    assert_eq!((retry.counts.updated, retry.new_embeddings), (1, 2));
}

#[test]
fn conflicts_are_deterministic_and_malformed_known_records_report_the_line() {
    let dir = TestDir::new();
    write(&dir.0.join("z.jsonl"), "s", &[user("1", "must not win")]);
    write(
        &dir.0.join("a.jsonl"),
        "s",
        &[user("1", "first in path order")],
    );
    write(
        &dir.0.join("bad.jsonl"),
        "bad",
        &[
            json!({"type":"message","id":"1","message":{"role":"assistant","content":[{"type":"text"}]}}),
        ],
    );
    let mut db = open_import(&dir.0.join("test.db")).unwrap();
    let result = import(
        &mut db,
        Sources::collect(&dir.0).unwrap(),
        &mut Embed::default(),
    )
    .unwrap();
    assert_eq!((result.counts.created, result.counts.failed), (1, 2));
    assert_eq!(result.failures[0].code, "INVALID_SESSION");
    assert_eq!(result.failures[0].line, Some(2));
    assert_eq!(result.failures[1].code, "SESSION_CONFLICT");
    assert_eq!(entries(&db)[0].2, "first in path order");
}

#[test]
fn duplicate_ids_in_excluded_records_cannot_erase_an_existing_index() {
    let dir = TestDir::new();
    let file = dir.0.join("session.jsonl");
    let mut db = open_import(&dir.0.join("test.db")).unwrap();
    let mut embed = Embed::default();
    write(&file, "s", &[user("original", "keep this body")]);
    import(&mut db, Sources::collect(&file).unwrap(), &mut embed).unwrap();
    let previous_entries = entries(&db);
    let indexed_chunk = |db: &Connection| {
        db.query_row(
            "SELECT e.pi_entry_id, c.start_byte, c.end_byte, c.embedding_id
             FROM chunks c JOIN entries e ON e.id = c.entry_id",
            [],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, u32>(1)?,
                    r.get::<_, u32>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            },
        )
        .unwrap()
    };
    let previous_chunk = indexed_chunk(&db);

    for duplicate in [
        json!({"type":"custom","id":"dup","data":"internal"}),
        user("dup", "must not replace the original"),
    ] {
        write(
            &file,
            "s",
            &[json!({"type":"model_change","id":"dup"}), duplicate],
        );
        let error = import(&mut db, Sources::collect(&file).unwrap(), &mut embed).unwrap_err();
        assert_eq!(error.code, "IMPORT_FAILED");
        let details = error.details.unwrap();
        assert_eq!(details["failures"][0]["code"], "INVALID_SESSION");
        assert_eq!(details["failures"][0]["line"], 3);
        assert_eq!(entries(&db), previous_entries);
        assert_eq!(indexed_chunk(&db), previous_chunk);
    }
}

#[test]
fn long_japanese_body_is_split_losslessly_at_utf8_boundaries_and_keeps_the_tail() {
    let dir = TestDir::new();
    let file = dir.0.join("large.jsonl");
    let section = format!("{}\n\n", "段落".repeat(100));
    let body = format!("{section}{}\n{}", "日本語🙂".repeat(300), "末尾だよ");
    write(&file, "large", &[user("1", &body)]);
    let mut db = open_import(&dir.0.join("test.db")).unwrap();
    let mut embed = Embed::default();
    import(&mut db, Sources::collect(&file).unwrap(), &mut embed).unwrap();
    assert_eq!(entries(&db)[0].2, body);
    let mut stmt = db
        .prepare("SELECT start_byte, end_byte FROM chunks ORDER BY chunk_no")
        .unwrap();
    let offsets = stmt
        .query_map([], |r| Ok((r.get::<_, u32>(0)?, r.get::<_, u32>(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    let mut previous = 0;
    assert!(offsets.len() > 2);
    assert_eq!(offsets[0].1 as usize, section.len());
    for (start, end) in offsets {
        assert_eq!(start as usize, previous);
        let chunk = &body[start as usize..end as usize];
        assert!(chunk.chars().count() + DOCUMENT_PREFIX.chars().count() + 2 <= 384);
        previous = end as usize;
    }
    assert_eq!(previous, body.len());
    assert!(embed.calls.iter().any(|input| input.ends_with("末尾だよ")));
}

#[test]
fn rejects_invalid_headers_and_duplicate_ids_without_storing_a_session() {
    let dir = TestDir::new();
    let file = dir.0.join("invalid.jsonl");
    let mut db = open_import(&dir.0.join("test.db")).unwrap();
    for (text, line) in [
        ("", 1),
        (r#"{"type":"session","id":"s"}"#, 1),
        (r#"{"type":"message","version":3,"id":"s"}"#, 1),
        (r#"{"type":"session","version":2,"id":"s"}"#, 1),
    ] {
        fs::write(&file, text).unwrap();
        let error = import(
            &mut db,
            Sources::collect(&file).unwrap(),
            &mut Embed::default(),
        )
        .unwrap_err();
        assert_eq!(error.details.unwrap()["failures"][0]["line"], line);
    }
    write(&file, "s", &[user("dup", "first"), user("dup", "second")]);
    let error = import(
        &mut db,
        Sources::collect(&file).unwrap(),
        &mut Embed::default(),
    )
    .unwrap_err();
    assert_eq!(error.details.unwrap()["failures"][0]["line"], 3);
    let session_count: i64 = db
        .query_row("SELECT count(*) FROM sessions", [], |row| row.get(0))
        .unwrap();
    assert_eq!(session_count, 0);
}

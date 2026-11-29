use pi_rag::{
    db::{open_import, open_search},
    error::Result,
    import::{Sources, import},
    model::{DIMENSIONS, DOCUMENT_PREFIX, Embedder, QUERY_PREFIX, Reranker},
    search::search,
};
use std::fs;

mod common;
use common::TestDir;

struct Vectors;
impl Embedder for Vectors {
    fn token_count(&mut self, input: &str) -> Result<usize> {
        Ok(input.chars().count() + 2)
    }

    fn embed(&mut self, input: &str) -> Result<Vec<f32>> {
        let mut vector = vec![0.0; DIMENSIONS];
        let axis = if input == format!("{QUERY_PREFIX}50%_") {
            0
        } else {
            let document = input.strip_prefix(DOCUMENT_PREFIX).unwrap();
            usize::from(document.contains("50%_"))
        };
        vector[axis] = 1.0;
        Ok(vector)
    }
}

#[derive(Default)]
struct Scores(Vec<String>);
impl Reranker for Scores {
    fn score(&mut self, query: &str, snippet: &str) -> Result<f32> {
        assert_eq!(query, "50%_");
        self.0.push(snippet.to_owned());
        Ok(if snippet.contains("50%_") {
            30.0
        } else if snippet.contains("best") {
            20.0
        } else if snippet.starts_with("first") {
            10.0
        } else {
            0.0
        })
    }
}

#[test]
fn lexical_fallback_is_literal_and_reranking_deduplicates_before_limit() {
    let dir = TestDir::new();
    let history = dir.0.join("records.jsonl");
    let header = serde_json::json!({"type":"session","version":3,"id":"history"});
    let message = |id: &str, role: &str, content: String| serde_json::json!({"type":"message","id":id,"message":{"role":role,"content":content}});
    let body = format!("first{}\n\nbest fragment", "x".repeat(367));
    let mut contents = format!(
        "{header}\n{}\n{}\n",
        message("multi", "assistant", body),
        message("zz-exact", "user", "used 50%_today".into()),
    );
    for n in 0..32 {
        contents.push_str(&format!(
            "{}\n",
            message(&format!("other-{n}"), "user", format!("used 50Xtoday {n}"))
        ));
    }
    fs::write(&history, contents).unwrap();
    let path = dir.0.join("test.db");
    {
        let mut db = open_import(&path).unwrap();
        import(&mut db, Sources::collect(&history).unwrap(), &mut Vectors).unwrap();
    }
    let db = open_search(&path).unwrap();
    assert!(db.is_readonly("main").unwrap());
    let mut scores = Scores::default();
    let hits = search(&db, "50%_", 3, &mut Vectors, &mut scores).unwrap();
    assert_eq!(scores.0.len(), 30);
    assert_eq!(
        scores
            .0
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        30
    );
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].pi_session_id, "history");
    assert_eq!(hits[0].pi_entry_id, "zz-exact");
    assert_eq!(hits[0].kind, "user");
    assert_eq!(hits[0].snippet, "used 50%_today");
    assert_eq!(hits[0].cosine_similarity, 0.0);
    assert_eq!(hits[0].reranker_logit, 30.0);
    assert_eq!(hits[1].pi_entry_id, "multi");
    assert_eq!(hits[1].snippet, "best fragment");
    assert_eq!(hits[1].cosine_similarity, 1.0);
    assert_eq!(hits[1].reranker_logit, 20.0);
    assert_ne!(hits[2].pi_entry_id, "multi");
    assert_eq!(std::path::Path::new(&hits[0].source_path), history);
}

#[test]
fn deduplicated_hit_keeps_both_scores_from_the_winning_snippet() {
    #[derive(Default)]
    struct NegativeLogits(Vec<String>);
    impl Reranker for NegativeLogits {
        fn score(&mut self, query: &str, snippet: &str) -> Result<f32> {
            self.0.push(snippet.to_owned());
            Ok(if snippet.contains(query) { -0.5 } else { -2.0 })
        }
    }

    let dir = TestDir::new();
    let history = dir.0.join("multi.jsonl");
    let header = serde_json::json!({"type":"session","version":3,"id":"history"});
    // The first paragraph fits in one chunk, but the full message does not.
    let first = format!("first{}\n\n", "x".repeat(367));
    let winner = "used 50%_today";
    let message = serde_json::json!({
        "type": "message", "id": "multi",
        "message": {"role": "assistant", "content": format!("{first}{winner}")}
    });
    fs::write(&history, format!("{header}\n{message}\n")).unwrap();
    let path = dir.0.join("test.db");
    {
        let mut db = open_import(&path).unwrap();
        import(&mut db, Sources::collect(&history).unwrap(), &mut Vectors).unwrap();
    }
    let db = open_search(&path).unwrap();
    let mut reranker = NegativeLogits::default();
    let hits = search(&db, "50%_", 2, &mut Vectors, &mut reranker).unwrap();
    reranker.0.sort();
    assert_eq!(reranker.0, [first.as_str(), winner]);
    assert_eq!(hits.len(), 1);
    let hit = &hits[0];
    assert_eq!(hit.pi_entry_id, "multi");
    assert_eq!(hit.snippet, winner);
    assert_eq!(hit.cosine_similarity, 0.0);
    assert_eq!(hit.reranker_logit, -0.5);
}

#[test]
fn shared_embedding_uses_first_searchable_chunk_across_sessions() {
    let dir = TestDir::new();
    let excluded = dir.0.join("tool.jsonl");
    let first = dir.0.join("z-first.jsonl");
    let later = dir.0.join("a-later.jsonl");
    fs::write(
        &excluded,
        r#"{"type":"session","version":3,"id":"tool"}
{"type":"message","id":"tool","message":{"role":"toolResult","toolName":"bash","content":"unrelated"}}
"#,
    )
    .unwrap();
    fs::write(
        &first,
        r#"{"type":"session","version":3,"id":"z-first"}
{"type":"message","id":"original","message":{"role":"assistant","content":"unrelated"}}
"#,
    )
    .unwrap();
    fs::write(
        &later,
        r#"{"type":"session","version":3,"id":"a-later"}
{"type":"message","id":"copy","message":{"role":"user","content":"unrelated"}}
{"type":"message","id":"different","message":{"role":"user","content":"different text"}}
"#,
    )
    .unwrap();
    let path = dir.0.join("test.db");
    let mut db = open_import(&path).unwrap();
    for history in [&excluded, &first, &later] {
        import(&mut db, Sources::collect(history).unwrap(), &mut Vectors).unwrap();
    }
    drop(db);
    let db = open_search(&path).unwrap();
    let mut scores = Scores::default();
    let hits = search(&db, "50%_", 30, &mut Vectors, &mut scores).unwrap();
    assert_eq!(scores.0, ["unrelated", "different text"]);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].pi_session_id, "z-first");
    assert_eq!(hits[0].pi_entry_id, "original");
    assert_eq!(hits[0].kind, "assistant");
    assert_eq!(hits[0].snippet, "unrelated");
    assert_eq!(std::path::Path::new(&hits[0].source_path), first);
    assert_eq!(hits[1].pi_entry_id, "different");
    assert_eq!(hits[0].cosine_similarity, hits[1].cosine_similarity);
}

#[test]
fn shared_embedding_does_not_fill_candidate_slots() {
    let dir = TestDir::new();
    let history = dir.0.join("repeated.jsonl");
    let header = serde_json::json!({"type":"session","version":3,"id":"repeated"});
    let mut contents = format!("{header}\n");
    for n in 0..61 {
        let content = match n {
            0..32 => "unrelated".to_owned(),
            60 => "best fragment".to_owned(),
            _ => format!("distinct text {n}"),
        };
        let message = serde_json::json!({
            "type": "message", "id": format!("entry-{n:02}"),
            "message": {"role": "user", "content": content}
        });
        contents.push_str(&format!("{message}\n"));
    }
    fs::write(&history, contents).unwrap();
    let mut db = open_import(&dir.0.join("test.db")).unwrap();
    import(&mut db, Sources::collect(&history).unwrap(), &mut Vectors).unwrap();

    let mut scores = Scores::default();
    let hits = search(&db, "50%_", 30, &mut Vectors, &mut scores).unwrap();
    assert_eq!(scores.0.len(), 30);
    assert_eq!(scores.0.iter().filter(|s| *s == "unrelated").count(), 1);
    assert_eq!(hits.len(), 30);
    assert_eq!(hits[0].pi_entry_id, "entry-60");
    assert_eq!(hits[0].snippet, "best fragment");
}

#[test]
fn only_user_and_assistant_chunks_reach_reranking() {
    let dir = TestDir::new();
    let excluded = dir.0.join("excluded.jsonl");
    fs::write(
        &excluded,
        r#"{"type":"session","version":3,"id":"excluded"}
{"type":"message","id":"tool","message":{"role":"toolResult","toolName":"bash","content":"50%_ tool"}}
{"type":"message","id":"bash","message":{"role":"bashExecution","command":"50%_ bash","output":""}}
{"type":"branch_summary","id":"branch","summary":"50%_ branch"}
{"type":"compaction","id":"compaction","summary":"50%_ compaction"}
{"type":"custom_message","id":"custom","display":true,"content":"50%_ custom"}
"#,
    )
    .unwrap();
    let path = dir.0.join("test.db");
    let mut db = open_import(&path).unwrap();
    import(&mut db, Sources::collect(&excluded).unwrap(), &mut Vectors).unwrap();
    let kinds_with_chunks: i64 = db
        .query_row(
            "SELECT COUNT(DISTINCT e.kind) FROM chunks c JOIN entries e ON c.entry_id = e.id",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(kinds_with_chunks, 5);
    let mut scores = Scores::default();
    // Vectors rejects unexpected query inputs, so neither model may be called.
    assert!(
        search(&db, "not the expected query", 30, &mut Vectors, &mut scores)
            .unwrap()
            .is_empty()
    );
    assert!(scores.0.is_empty());

    let included = dir.0.join("included.jsonl");
    fs::write(
        &included,
        r#"{"type":"session","version":3,"id":"included"}
{"type":"message","id":"a","message":{"role":"assistant","content":"50%_ assistant"}}
{"type":"message","id":"u","message":{"role":"user","content":"50%_ user"}}
"#,
    )
    .unwrap();
    import(&mut db, Sources::collect(&included).unwrap(), &mut Vectors).unwrap();
    drop(db);
    let db = open_search(&path).unwrap();
    let hits = search(&db, "50%_", 30, &mut Vectors, &mut scores).unwrap();
    scores.0.sort();
    assert_eq!(scores.0, ["50%_ assistant", "50%_ user"]);
    assert_eq!(
        hits.iter().map(|hit| hit.kind.as_str()).collect::<Vec<_>>(),
        ["assistant", "user"]
    );
}

#[test]
fn empty_database_does_not_evaluate_models() {
    let dir = TestDir::new();
    let db = open_import(&dir.0.join("test.db")).unwrap();
    let mut scores = Scores::default();
    assert!(
        search(&db, "not the expected query", 10, &mut Vectors, &mut scores)
            .unwrap()
            .is_empty()
    );
    assert!(scores.0.is_empty());
}

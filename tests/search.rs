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
    let message = |id: &str, role: &str, content: String| serde_json::json!({"type":"message","id":id,"message":{"role":role,"toolName":"bash","content":content}});
    let body = format!("first{}\n\nbest fragment", "x".repeat(367));
    let mut contents = format!(
        "{header}\n{}\n{}\n",
        message("multi", "assistant", body),
        message("zz-exact", "toolResult", "used 50%_today".into()),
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
    assert_eq!(hits[0].kind, "toolResult");
    assert_eq!(hits[0].tool_name.as_deref(), Some("bash"));
    assert_eq!(hits[1].pi_entry_id, "multi");
    assert_eq!(hits[1].snippet, "best fragment");
    assert_eq!(hits[1].tool_name, None);
    assert_ne!(hits[2].pi_entry_id, "multi");
    assert_eq!(std::path::Path::new(&hits[0].source_path), history);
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

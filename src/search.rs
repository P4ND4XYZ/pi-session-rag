use std::collections::HashSet;

use rusqlite::Connection;
use serde::Serialize;

use crate::{
    error::{Error, Result},
    model::{DIMENSIONS, Embedder, QUERY_PREFIX, Reranker, validate_embedding},
};

const CANDIDATE_LIMIT: usize = 30;

#[derive(Clone, Debug, Serialize)]
pub struct Hit {
    pub pi_session_id: String,
    pub pi_entry_id: String,
    pub source_path: String,
    pub kind: String,
    pub snippet: String,
    pub cosine_similarity: f64,
    pub reranker_logit: f32,
}

#[derive(Clone)]
struct Candidate {
    chunk_id: i64,
    entry_id: i64,
    pi_session_id: String,
    pi_entry_id: String,
    source_path: String,
    kind: String,
    snippet: String,
    similarity: f64,
}

pub(crate) fn has_searchable_chunks(conn: &Connection) -> Result<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS(
            SELECT 1
            FROM chunks c
            JOIN entries e ON c.entry_id = e.id
            WHERE e.kind IN ('user', 'assistant')
        )",
        [],
        |row| row.get(0),
    )?)
}

pub fn search(
    conn: &Connection,
    query: &str,
    limit: usize,
    embedder: &mut impl Embedder,
    reranker: &mut impl Reranker,
) -> Result<Vec<Hit>> {
    if query.trim().is_empty() || !(1..=30).contains(&limit) {
        return Err(Error::new(
            "INVALID_ARGUMENT",
            "Expected a nonblank query and a limit from 1 to 30",
        ));
    }
    if !has_searchable_chunks(conn)? {
        return Ok(Vec::new());
    }
    let vector = embedder.embed(&format!("{QUERY_PREFIX}{query}"))?;
    validate_embedding(&vector)?;
    let mut stmt = conn.prepare(
        "SELECT c.id, e.id, s.pi_session_id, e.pi_entry_id, s.source_path, e.kind,
                e.body, c.start_byte, c.end_byte, b.vector, c.embedding_id
         FROM chunks c
         JOIN entries e ON c.entry_id = e.id
         JOIN sessions s ON e.session_id = s.id
         JOIN embeddings b ON c.embedding_id = b.id
         WHERE e.kind IN ('user', 'assistant')
         ORDER BY c.id",
    )?;
    let mut rows = stmt.query([])?;
    let mut seen_embeddings = HashSet::new();
    let mut semantic = Vec::new();
    let mut literal = Vec::new();

    while let Some(row) = rows.next()? {
        // Rows are ordered by chunk ID, so the first searchable chunk represents the embedding.
        if !seen_embeddings.insert(row.get::<_, i64>(10)?) {
            continue;
        }
        let body = row
            .get_ref(6)?
            .as_str()
            .map_err(|err| Error::new("DB_ERROR", err.to_string()))?;
        let start = usize::try_from(row.get::<_, i64>(7)?)
            .map_err(|_| Error::new("DB_ERROR", "Invalid chunk start offset"))?;
        let end = usize::try_from(row.get::<_, i64>(8)?)
            .map_err(|_| Error::new("DB_ERROR", "Invalid chunk end offset"))?;
        let snippet = body
            .get(start..end)
            .ok_or_else(|| Error::new("DB_ERROR", "Invalid UTF-8 chunk range"))?;
        let stored = row
            .get_ref(9)?
            .as_blob()
            .map_err(|err| Error::new("DB_ERROR", err.to_string()))?;
        let candidate = Candidate {
            chunk_id: row.get(0)?,
            entry_id: row.get(1)?,
            pi_session_id: row.get(2)?,
            pi_entry_id: row.get(3)?,
            source_path: row.get(4)?,
            kind: row.get(5)?,
            snippet: snippet.to_owned(),
            similarity: similarity(stored, &vector)?,
        };
        if snippet.contains(query) {
            keep_best(&mut literal, candidate.clone());
        }
        keep_best(&mut semantic, candidate);
    }

    // Interleave two ranked lists so literal matches make it to reranking even
    // if their embedding scores are low. Candidates shared by both cost one slot.
    let mut selected = HashSet::new();
    let mut ranked = Vec::new();
    let mut literal = literal.into_iter();
    let mut semantic = semantic.into_iter();
    while ranked.len() < CANDIDATE_LIMIT {
        let a = literal.find(|value| !selected.contains(&value.chunk_id));
        let b = semantic.find(|value| {
            !selected.contains(&value.chunk_id)
                && a.as_ref().is_none_or(|a| a.chunk_id != value.chunk_id)
        });
        if a.is_none() && b.is_none() {
            break;
        }
        for candidate in [a, b]
            .into_iter()
            .flatten()
            .take(CANDIDATE_LIMIT - ranked.len())
        {
            selected.insert(candidate.chunk_id);
            let score = reranker.score(query, &candidate.snippet)?;
            if !score.is_finite() {
                return Err(Error::model("Reranker score is not finite"));
            }
            ranked.push((candidate, score));
        }
    }
    ranked.sort_by(|(a, a_score), (b, b_score)| {
        b_score.total_cmp(a_score).then(a.chunk_id.cmp(&b.chunk_id))
    });
    let mut seen = HashSet::new();
    Ok(ranked
        .into_iter()
        .filter(|(candidate, _)| seen.insert(candidate.entry_id))
        .take(limit)
        .map(|(candidate, logit)| Hit {
            pi_session_id: candidate.pi_session_id,
            pi_entry_id: candidate.pi_entry_id,
            source_path: candidate.source_path,
            kind: candidate.kind,
            snippet: candidate.snippet,
            cosine_similarity: candidate.similarity,
            reranker_logit: logit,
        })
        .collect())
}

fn keep_best(values: &mut Vec<Candidate>, candidate: Candidate) {
    let index = values.partition_point(|value| {
        candidate
            .similarity
            .total_cmp(&value.similarity)
            .then(value.chunk_id.cmp(&candidate.chunk_id))
            .is_lt()
    });
    if index < CANDIDATE_LIMIT {
        if values.len() == CANDIDATE_LIMIT {
            values.pop();
        }
        values.insert(index, candidate);
    }
}

fn similarity(blob: &[u8], query: &[f32]) -> Result<f64> {
    if blob.len() != DIMENSIONS * 4 {
        return Err(Error::new("DB_ERROR", "Invalid stored embedding length"));
    }
    // The ONNX embedder returns L2-normalized vectors, so dot product is cosine similarity.
    let dot: f64 = blob
        .as_chunks::<4>()
        .0
        .iter()
        .zip(query)
        .map(|(&bytes, &q)| f64::from(f32::from_le_bytes(bytes)) * f64::from(q))
        .sum();
    if !dot.is_finite() {
        return Err(Error::new("DB_ERROR", "Invalid stored embedding values"));
    }
    Ok(dot)
}

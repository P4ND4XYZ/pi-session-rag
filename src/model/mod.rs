mod embedder;
mod reranker;
mod runtime;

use crate::error::{Error, Result};
pub(crate) use embedder::OnnxEmbedder;
pub(crate) use reranker::OnnxReranker;

pub const DIMENSIONS: usize = 512;
pub const DOCUMENT_PREFIX: &str = "検索文書: ";
pub const QUERY_PREFIX: &str = "検索クエリ: ";

pub trait Embedder {
    /// Count the input including added special tokens without truncating it.
    fn token_count(&mut self, input: &str) -> Result<usize>;
    /// Embed the provided input (including its role-specific prefix).
    fn embed(&mut self, input: &str) -> Result<Vec<f32>>;
}

pub trait Reranker {
    fn score(&mut self, query: &str, passage: &str) -> Result<f32>;
}

pub(crate) fn validate_embedding(vector: &[f32]) -> Result<()> {
    if vector.len() != DIMENSIONS || vector.iter().any(|v| !v.is_finite()) {
        return Err(Error::model("Expected a finite 512-dimensional embedding"));
    }
    Ok(())
}

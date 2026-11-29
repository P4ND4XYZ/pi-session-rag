use std::path::Path;

use ort::session::Session;
use tokenizers::Tokenizer;

use crate::{
    config::ModelPaths,
    error::{Error, Result},
    model::{Reranker, runtime},
};

const OUTPUT: &str = "logits";

pub(crate) struct OnnxReranker {
    tokenizer: Tokenizer,
    session: Session,
}

impl OnnxReranker {
    pub fn load(config: &Path) -> Result<Self> {
        let paths = ModelPaths::read(config, "reranker")?;
        Ok(Self {
            tokenizer: runtime::tokenizer(&paths.tokenizer, Some(runtime::CONTEXT_TOKENS))?,
            session: runtime::session(&paths.onnx, OUTPUT)?,
        })
    }
}

impl Reranker for OnnxReranker {
    fn score(&mut self, query: &str, passage: &str) -> Result<f32> {
        let encoded = self
            .tokenizer
            .encode((query, passage), true)
            .map_err(Error::model)?;
        let outputs = runtime::run(&mut self.session, &encoded)?;
        let (shape, values) = outputs
            .get(OUTPUT)
            .ok_or_else(|| Error::model("Missing logits"))?
            .try_extract_tensor::<f32>()
            .map_err(Error::model)?;
        match values {
            [score] if (shape[..] == [1, 1] || shape[..] == [1]) && score.is_finite() => Ok(*score),
            _ => Err(Error::model(
                "Expected a single finite reranker logit for the query/passage pair",
            )),
        }
    }
}

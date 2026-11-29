use std::path::PathBuf;

use ort::session::Session;
use tokenizers::{Tokenizer, TruncationParams};

use crate::{
    config::ModelPaths,
    error::{Error, Result},
    model::{DIMENSIONS, Embedder, QUERY_PREFIX, runtime, validate_embedding},
};

const OUTPUT: &str = "last_hidden_state";

pub(crate) struct OnnxEmbedder {
    config: PathBuf,
    tokenizer: Option<(PathBuf, Tokenizer)>,
    session: Option<Session>,
}

impl OnnxEmbedder {
    pub fn new(config: PathBuf) -> Self {
        Self {
            config,
            tokenizer: None,
            session: None,
        }
    }
}

impl Embedder for OnnxEmbedder {
    fn token_count(&mut self, input: &str) -> Result<usize> {
        Ok(self
            .tokenizer()?
            .1
            .encode(input, true)
            .map_err(Error::model)?
            .len())
    }

    fn embed(&mut self, input: &str) -> Result<Vec<f32>> {
        let (path, tokenizer) = self.tokenizer()?;
        let encoding = if input.starts_with(QUERY_PREFIX) {
            tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: runtime::CONTEXT_TOKENS,
                    ..TruncationParams::default()
                }))
                .map_err(Error::model)?;
            let encoded = tokenizer.encode(input, true);
            tokenizer.with_truncation(None).map_err(Error::model)?;
            encoded
        } else {
            tokenizer.encode(input, true)
        }
        .map_err(Error::model)?;

        let path = path.clone();
        let session = match &mut self.session {
            Some(session) => session,
            slot @ None => slot.insert(runtime::session(&path, OUTPUT)?),
        };
        let outputs = runtime::run(session, &encoding)?;
        let (shape, tensor) = outputs
            .get(OUTPUT)
            .ok_or_else(|| Error::model("Missing last_hidden_state"))?
            .try_extract_tensor::<f32>()
            .map_err(Error::model)?;
        if shape[..] != [1, encoding.len() as i64, DIMENSIONS as i64] {
            return Err(Error::model(
                "Expected last_hidden_state with shape [1, tokens, 512]",
            ));
        }
        pool(tensor, encoding.get_attention_mask())
    }
}

impl OnnxEmbedder {
    fn tokenizer(&mut self) -> Result<&mut (PathBuf, Tokenizer)> {
        let loaded = match &mut self.tokenizer {
            Some(loaded) => loaded,
            slot @ None => {
                let paths = ModelPaths::read(&self.config, "embedder")?;
                slot.insert((paths.onnx, runtime::tokenizer(&paths.tokenizer, None)?))
            }
        };
        Ok(loaded)
    }
}

fn pool(tensor: &[f32], mask: &[u32]) -> Result<Vec<f32>> {
    if tensor.len() != mask.len().saturating_mul(DIMENSIONS)
        || tensor.iter().any(|v| !v.is_finite())
    {
        return Err(Error::model(
            "Expected finite last_hidden_state values for each token",
        ));
    }
    let mut sums = vec![0.0_f64; DIMENSIONS];
    let mut count = 0_u32;
    for (values, &include) in tensor.chunks_exact(DIMENSIONS).zip(mask) {
        if include == 0 {
            continue;
        }
        count += 1;
        for (sum, &value) in sums.iter_mut().zip(values) {
            *sum += f64::from(value);
        }
    }
    if count == 0 {
        return Err(Error::model("Attention mask contains no valid tokens"));
    }
    for value in &mut sums {
        *value /= f64::from(count);
    }
    let norm = sums.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(Error::model("Cannot normalize the pooled embedding"));
    }
    let embedding: Vec<f32> = sums.into_iter().map(|x| (x / norm) as f32).collect();
    validate_embedding(&embedding)?;
    Ok(embedding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_uses_only_unmasked_tokens_and_returns_unit_length() {
        let mut tensor = vec![0.0; DIMENSIONS * 3];
        tensor[0] = 3.0;
        tensor[DIMENSIONS] = 100.0;
        tensor[DIMENSIONS * 2 + 1] = 4.0;
        let vector = pool(&tensor, &[1, 0, 1]).unwrap();
        assert_eq!(vector[..2], [0.6, 0.8]);
        assert!(vector[2..].iter().all(|&value| value == 0.0));
        assert!(pool(&tensor, &[0, 0, 0]).is_err());
        tensor[0] = f32::NAN;
        assert!(pool(&tensor, &[1, 0, 1]).is_err());
    }
}

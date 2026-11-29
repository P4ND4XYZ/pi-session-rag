use std::{path::Path, sync::Arc};

use ort::{
    session::{Session, SessionInputValue, SessionOutputs},
    value::{Tensor, TensorElementType},
};
use tokenizers::{Encoding, Tokenizer, TruncationParams};

use crate::error::{Error, Result};

// The Ruri v3 ModernBERT models use an 8192-token context.
pub(super) const CONTEXT_TOKENS: usize = 8192;

pub(super) fn tokenizer(path: &Path, max_length: Option<usize>) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_file(path).map_err(Error::model)?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(max_length.map(|max_length| TruncationParams {
            max_length,
            ..TruncationParams::default()
        }))
        .map_err(Error::model)?;
    Ok(tokenizer)
}

pub(super) fn session(path: &Path, output: &str) -> Result<Session> {
    // Keep native diagnostics out of the CLI's single JSON error stream.
    ort::init()
        .with_logger(Arc::new(|_, _, _, _, _| {}))
        .with_telemetry(false)
        .commit();
    let session = Session::builder()
        .map_err(Error::model)?
        .with_logger(Arc::new(|_, _, _, _, _| {}))
        .map_err(Error::model)?
        .commit_from_file(path)
        .map_err(Error::model)?;
    for name in ["input_ids", "attention_mask"] {
        if !session.inputs().iter().any(|input| input.name() == name) {
            return Err(Error::model(format!("ONNX input not found: {name}")));
        }
    }
    if !session.outputs().iter().any(|value| {
        value.name() == output && value.dtype().tensor_type() == Some(TensorElementType::Float32)
    }) {
        return Err(Error::model(format!(
            "Expected ONNX float32 output: {output}"
        )));
    }
    Ok(session)
}

pub(super) fn run<'a>(session: &'a mut Session, encoded: &Encoding) -> Result<SessionOutputs<'a>> {
    if encoded.is_empty() {
        return Err(Error::model("Tokenizer returned no tokens"));
    }
    let mut values = Vec::new();
    for input in session.inputs() {
        let ids = match input.name() {
            "input_ids" => encoded.get_ids(),
            "attention_mask" => encoded.get_attention_mask(),
            "token_type_ids" => encoded.get_type_ids(),
            other => return Err(Error::model(format!("Unsupported ONNX input: {other}"))),
        };
        let shape = [1, ids.len()];
        let value: SessionInputValue<'_> = match input.dtype().tensor_type() {
            Some(TensorElementType::Int64) => Tensor::from_array((
                shape,
                ids.iter().copied().map(i64::from).collect::<Vec<_>>(),
            ))
            .map_err(Error::model)?
            .into(),
            Some(TensorElementType::Int32) => Tensor::from_array((
                shape,
                ids.iter()
                    .copied()
                    .map(i32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(Error::model)?,
            ))
            .map_err(Error::model)?
            .into(),
            _ => {
                return Err(Error::model(format!(
                    "Unsupported ONNX type for {}",
                    input.name()
                )));
            }
        };
        values.push((input.name().to_owned(), value));
    }
    session.run(values).map_err(Error::model)
}

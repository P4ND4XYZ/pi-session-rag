use std::ops::Range;

use crate::{
    error::{Error, Result},
    model::{DOCUMENT_PREFIX, Embedder},
};

const DOCUMENT_TOKENS: usize = 384;

fn fits(embedder: &mut impl Embedder, text: &str) -> Result<bool> {
    Ok(embedder.token_count(&format!("{DOCUMENT_PREFIX}{text}"))? <= DOCUMENT_TOKENS)
}

pub(crate) fn split(body: &str, embedder: &mut impl Embedder) -> Result<Vec<Range<usize>>> {
    if fits(embedder, body)? {
        return Ok(std::iter::once(0..body.len()).collect());
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < body.len() {
        let rest = &body[start..];
        // Probe bounded prefixes rather than re-tokenizing the whole remaining tail.
        let mut good = 0;
        let mut probe = (DOCUMENT_TOKENS * 4).min(rest.len());
        let mut bad = rest.len();
        loop {
            let boundary = rest.floor_char_boundary(probe);
            if !fits(embedder, &rest[..boundary])? {
                bad = boundary;
                break;
            }
            good = boundary;
            if probe == rest.len() {
                break;
            }
            probe = probe.saturating_mul(2).min(rest.len());
        }
        if good != rest.len() {
            while good < bad {
                let middle = rest.floor_char_boundary(good + (bad - good) / 2);
                if middle == good {
                    break;
                }
                if fits(embedder, &rest[..middle])? {
                    good = middle;
                } else {
                    bad = middle;
                }
            }
            if good == 0 {
                return Err(Error::model(
                    "One character exceeds the document token limit",
                ));
            }
            let prefix = &rest[..good];
            let paragraph = ["\n\n", "\r\n\r\n"]
                .into_iter()
                .filter_map(|sep| prefix.rfind(sep).map(|i| i + sep.len()))
                .max();
            let line = prefix.rfind('\n').map(|i| i + 1);
            for boundary in [paragraph, line].into_iter().flatten() {
                if fits(embedder, &rest[..boundary])? {
                    good = boundary;
                    break;
                }
            }
        }
        let end = start + good;
        chunks.push(start..end);
        start = end;
    }
    Ok(chunks)
}

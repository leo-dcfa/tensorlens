//! The checkpoint's tokenizer: encode raw text without special tokens, decode ids back to text.
//!
//! One token shown on its own is `decode(&[id])`: the byte-level pieces the vocabulary stores (`ĠParis`,
//! `ĊĊ`) are turned back into the characters they stand for, and a token that is half a UTF-8 sequence is
//! rendered lossily. The table is built once at load so the lens and the candidate lists never decode in a
//! hot loop.

use std::path::Path;

use anyhow::{Context, Result};
use rayon::prelude::*;
use tokenizers::Tokenizer;

/// A loaded tokenizer.
pub struct TokenizerFile {
    inner: Tokenizer,
    /// `decode(&[id])` for every id of the vocabulary, decoded lossily.
    texts: Vec<String>,
}

impl std::fmt::Debug for TokenizerFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenizerFile")
            .field("vocabulary", &self.texts.len())
            .finish_non_exhaustive()
    }
}

impl TokenizerFile {
    /// Load `tokenizer.json` from a checkpoint directory and decode every single token once.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let path = directory.as_ref().join("tokenizer.json");
        let inner = Tokenizer::from_file(&path)
            .map_err(|error| anyhow::anyhow!("{error}"))
            .with_context(|| format!("loading tokenizer {}", path.display()))?;
        let texts = (0..inner.get_vocab_size(true) as u32)
            .into_par_iter()
            .map(|id| decode_one(&inner, id))
            .collect();
        Ok(Self { inner, texts })
    }

    /// Encode text to token ids, without adding special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|error| anyhow::anyhow!("{error}"))
            .context("tokenizing text")?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The id of a special token the vocabulary defines, if any.
    pub fn piece_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// One token decoded on its own (lossily for a partial UTF-8 sequence).
    pub fn piece(&self, id: u32) -> String {
        match self.texts.get(id as usize) {
            Some(text) => text.clone(),
            // An id outside the vocabulary still has to render as something.
            None => format!("<{id}>"),
        }
    }

    /// Decode token ids back to text. Special tokens are kept, as the model may emit them.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|error| anyhow::anyhow!("{error}"))
            .context("detokenizing ids")
    }
}

/// `decode(&[id])`, falling back to the stored piece when the bytes are not valid UTF-8 on their own.
fn decode_one(tokenizer: &Tokenizer, id: u32) -> String {
    match tokenizer.decode(&[id], false) {
        Ok(text) => text,
        Err(_) => tokenizer.id_to_token(id).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_tokenizer_is_an_error() {
        assert!(TokenizerFile::load("/nonexistent/checkpoint").is_err());
    }
}

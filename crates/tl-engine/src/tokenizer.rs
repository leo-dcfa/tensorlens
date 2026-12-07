//! The checkpoint's tokenizer: encode raw text without special tokens, decode ids back to text.

use std::path::Path;

use anyhow::{Context, Result};
use tokenizers::Tokenizer;

/// A loaded tokenizer.
pub struct TokenizerFile {
    inner: Tokenizer,
}

impl std::fmt::Debug for TokenizerFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenizerFile").finish_non_exhaustive()
    }
}

impl TokenizerFile {
    /// Load `tokenizer.json` from a checkpoint directory.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let path = directory.as_ref().join("tokenizer.json");
        let inner = Tokenizer::from_file(&path)
            .map_err(|error| anyhow::anyhow!("{error}"))
            .with_context(|| format!("loading tokenizer {}", path.display()))?;
        Ok(Self { inner })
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

    /// The stored text of one token id, if the vocabulary has it.
    pub fn piece(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Decode token ids back to text. Special tokens are kept, as the model may emit them.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|error| anyhow::anyhow!("{error}"))
            .context("detokenizing ids")
    }
}

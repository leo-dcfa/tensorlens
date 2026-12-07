//! The checkpoint's tokenizer reproduces the oracle's ids and text.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;

use tl_engine::TokenizerFile;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

fn model_dir() -> PathBuf {
    match std::env::var("TL_MODEL_DIR") {
        Ok(value) => PathBuf::from(value),
        Err(_) => workspace_root().join("models/Inkling-2-Mini-b85c3cfa"),
    }
}

#[test]
fn oracle_prompts_round_trip() -> Result<()> {
    let directory = model_dir();
    if !directory.exists() {
        eprintln!(
            "SKIPPED tokenizer test: no checkpoint at {} (set TL_MODEL_DIR)",
            directory.display()
        );
        return Ok(());
    }
    let oracle_path = workspace_root().join("tests/fixtures/oracle/oracle.json");
    let oracle: Value = serde_json::from_str(&std::fs::read_to_string(&oracle_path)?)
        .with_context(|| format!("parsing {}", oracle_path.display()))?;
    let prompts = oracle["prompts"]
        .as_object()
        .context("oracle.json has no prompts")?;
    let tokenizer = TokenizerFile::load(&directory)?;
    for (name, prompt) in prompts {
        let text = prompt["text"].as_str().context("prompt text")?;
        let expected: Vec<u32> = prompt["ids"]
            .as_array()
            .context("prompt ids")?
            .iter()
            .map(|value| value.as_u64().unwrap_or(0) as u32)
            .collect();
        let got = tokenizer.encode(text)?;
        assert_eq!(got, expected, "prompt {name} encodes differently");
        let greedy: Vec<u32> = prompt["greedy_ids"]
            .as_array()
            .context("greedy ids")?
            .iter()
            .map(|value| value.as_u64().unwrap_or(0) as u32)
            .collect();
        let text = tokenizer.decode(&greedy)?;
        assert_eq!(
            text,
            prompt["greedy_text"].as_str().context("greedy_text")?,
            "prompt {name} decodes differently"
        );
    }
    Ok(())
}

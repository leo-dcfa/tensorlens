//! `config.json` of a GPT-NeoX checkpoint.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

fn default_eps() -> f32 {
    1e-5
}

fn default_rotary_pct() -> f32 {
    0.25
}

fn default_rotary_base() -> f32 {
    10000.0
}

fn default_true() -> bool {
    true
}

fn default_act() -> String {
    "gelu".to_string()
}

/// The dimensions of a GPT-NeoX model.
#[derive(Debug, Clone, Deserialize)]
pub struct PythiaConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    /// The longest sequence the model was trained on; the engine's context limit.
    pub max_position_embeddings: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f32,
    /// The share of each head's dimensions that the rotary embedding turns.
    #[serde(default = "default_rotary_pct")]
    pub rotary_pct: f32,
    #[serde(default = "default_rotary_base")]
    pub rotary_emb_base: f32,
    /// True: attention and the MLP both read the stream entering the layer. False: the MLP reads the
    /// stream after attention has been added.
    #[serde(default = "default_true")]
    pub use_parallel_residual: bool,
    #[serde(default = "default_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub eos_token_id: u32,
}

impl PythiaConfig {
    /// Whether `directory` holds a GPT-NeoX checkpoint.
    pub fn matches(directory: impl AsRef<Path>) -> bool {
        std::fs::read_to_string(directory.as_ref().join("config.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .is_some_and(|config| config["model_type"] == "gpt_neox")
    }

    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let path = directory.as_ref().join("config.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let config: Self =
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<()> {
        if self.model_type != "gpt_neox" {
            bail!("model_type is {:?}, not gpt_neox", self.model_type);
        }
        if self.hidden_act != "gelu" {
            bail!(
                "hidden_act {:?} is not supported, only gelu",
                self.hidden_act
            );
        }
        if self.hidden_size == 0
            || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            bail!(
                "hidden_size {} does not divide into {} heads",
                self.hidden_size,
                self.num_attention_heads
            );
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > u16::MAX as usize {
            bail!(
                "num_hidden_layers {} is out of range",
                self.num_hidden_layers
            );
        }
        if self.vocab_size == 0 || self.intermediate_size == 0 || self.max_position_embeddings == 0
        {
            bail!("a size in config.json is zero");
        }
        if !(0.0..=1.0).contains(&self.rotary_pct)
            || self.rotary_emb_base.is_nan()
            || self.rotary_emb_base <= 1.0
        {
            bail!("the rotary settings are out of range");
        }
        if !self.rotary_dims().is_multiple_of(2) {
            bail!("the rotary embedding needs an even number of dimensions");
        }
        Ok(())
    }

    /// Dimensions of one attention head.
    pub fn head_size(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// How many of a head's dimensions the rotary embedding turns (the first ones).
    pub fn rotary_dims(&self) -> usize {
        (self.head_size() as f32 * self.rotary_pct) as usize
    }
}

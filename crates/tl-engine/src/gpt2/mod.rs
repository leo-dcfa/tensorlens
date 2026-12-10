//! GPT-2: OpenAI's 2019 models, the ones most published circuits were found in.
//!
//! A plain transformer: token embedding plus a learned vector per position, `n_layer` blocks of
//! self-attention and a GELU MLP (the MLP reads the stream after attention has been added), a final layer
//! norm, and the embedding again as the unembedding. [`Gpt2Config`] reads the dimensions and [`load`] the
//! weights; the forward pass is [`crate::dense`], shared with Pythia.
//!
//! Every GPT-2 size is the same architecture, so they all load.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::dense::model::{tensor, Activation, DenseModel, Layer, Linear, Norm, Positions, Spec};
use crate::ops::Mat;
use crate::weights::Checkpoint;

fn default_eps() -> f32 {
    1e-5
}

fn default_act() -> String {
    "gelu_new".to_string()
}

fn default_eos() -> u32 {
    50256
}

/// The dimensions of a GPT-2 model, from its `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Gpt2Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub n_positions: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// Width of the MLP's hidden layer; four times `n_embd` when absent.
    #[serde(default)]
    pub n_inner: Option<usize>,
    #[serde(default = "default_act")]
    pub activation_function: String,
    #[serde(default = "default_eps")]
    pub layer_norm_epsilon: f32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
}

impl Gpt2Config {
    /// Whether `directory` holds a GPT-2 checkpoint.
    pub fn matches(directory: impl AsRef<Path>) -> bool {
        std::fs::read_to_string(directory.as_ref().join("config.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .is_some_and(|config| config["model_type"] == "gpt2")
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
        if self.model_type != "gpt2" {
            bail!("model_type is {:?}, not gpt2", self.model_type);
        }
        if self.activation().is_none() {
            bail!(
                "activation_function {:?} is not supported, only gelu_new and gelu",
                self.activation_function
            );
        }
        if self.n_embd == 0 || self.n_head == 0 || !self.n_embd.is_multiple_of(self.n_head) {
            bail!(
                "n_embd {} does not divide into {} heads",
                self.n_embd,
                self.n_head
            );
        }
        if self.n_layer == 0 || self.n_layer > u16::MAX as usize {
            bail!("n_layer {} is out of range", self.n_layer);
        }
        if self.vocab_size == 0 || self.n_positions == 0 || self.inner() == 0 {
            bail!("a size in config.json is zero");
        }
        Ok(())
    }

    fn activation(&self) -> Option<Activation> {
        match self.activation_function.as_str() {
            "gelu_new" => Some(Activation::GeluTanh),
            "gelu" => Some(Activation::Gelu),
            _ => None,
        }
    }

    /// Width of the MLP's hidden layer.
    pub fn inner(&self) -> usize {
        self.n_inner.unwrap_or(4 * self.n_embd)
    }
}

fn norm(checkpoint: &Checkpoint, name: &str, width: usize) -> Result<Norm> {
    Ok(Norm {
        weight: tensor(checkpoint, &format!("{name}.weight"), &[width])?,
        bias: tensor(checkpoint, &format!("{name}.bias"), &[width])?,
    })
}

/// `values` is `rows x cols` row major; the answer is its transpose, `cols x rows`.
fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; values.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = values[row * cols + col];
        }
    }
    out
}

/// A GPT-2 projection. The checkpoint stores it as `[inputs, outputs]` (`y = x W + b`), the transpose of
/// what the rest of the engine holds.
fn linear(checkpoint: &Checkpoint, name: &str, inputs: usize, outputs: usize) -> Result<Linear> {
    let stored = tensor(checkpoint, &format!("{name}.weight"), &[inputs, outputs])?;
    Ok(Linear {
        weight: Mat::new(outputs, inputs, transpose(&stored, inputs, outputs)),
        bias: tensor(checkpoint, &format!("{name}.bias"), &[outputs])?,
    })
}

/// Split GPT-2's one projection to queries, keys and values into three.
///
/// Its outputs are `[queries | keys | values]`, each `width` wide and already head after head.
fn split_query_key_value(joint: Linear, width: usize) -> [Linear; 3] {
    [0, 1, 2].map(|part| Linear {
        weight: Mat::new(
            width,
            width,
            joint.weight.data[part * width * width..(part + 1) * width * width].to_vec(),
        ),
        bias: joint.bias[part * width..(part + 1) * width].to_vec(),
    })
}

/// Load a GPT-2 checkpoint directory (`config.json`, `model.safetensors`).
pub fn load(directory: impl AsRef<Path>) -> Result<DenseModel> {
    let directory = directory.as_ref();
    let config = Gpt2Config::load(directory)?;
    let checkpoint = Checkpoint::open(directory)
        .with_context(|| format!("opening the weights in {}", directory.display()))?;
    // The original checkpoints name tensors `wte.weight`; ones saved by transformers since name them
    // `transformer.wte.weight`.
    let prefix = if checkpoint.contains("wte.weight") {
        ""
    } else {
        "transformer."
    };
    let width = config.n_embd;
    let inner = config.inner();
    let embedding = Mat::new(
        config.vocab_size,
        width,
        tensor(
            &checkpoint,
            &format!("{prefix}wte.weight"),
            &[config.vocab_size, width],
        )?,
    );
    let positions = tensor(
        &checkpoint,
        &format!("{prefix}wpe.weight"),
        &[config.n_positions, width],
    )?;
    let mut layers = Vec::with_capacity(config.n_layer);
    for index in 0..config.n_layer {
        let block = format!("{prefix}h.{index}");
        let joint = linear(
            &checkpoint,
            &format!("{block}.attn.c_attn"),
            width,
            3 * width,
        )?;
        let [query, key, value] = split_query_key_value(joint, width);
        layers.push(Layer {
            attention_norm: norm(&checkpoint, &format!("{block}.ln_1"), width)?,
            mlp_norm: norm(&checkpoint, &format!("{block}.ln_2"), width)?,
            query,
            key,
            value,
            attention_out: linear(&checkpoint, &format!("{block}.attn.c_proj"), width, width)?,
            mlp_up: linear(&checkpoint, &format!("{block}.mlp.c_fc"), width, inner)?,
            mlp_down: linear(&checkpoint, &format!("{block}.mlp.c_proj"), inner, width)?,
        });
    }
    let final_norm = norm(&checkpoint, &format!("{prefix}ln_f"), width)?;
    Ok(DenseModel {
        spec: Spec {
            architecture: "gpt2",
            hidden: width,
            heads: config.n_head,
            layers: config.n_layer,
            inner,
            vocabulary: config.vocab_size,
            max_context: config.n_positions,
            eps: config.layer_norm_epsilon,
            parallel_residual: false,
            activation: config
                .activation()
                .expect("the activation was checked when the config was read"),
            eos: config.eos_token_id,
        },
        checkpoint,
        embedding,
        // GPT-2 unembeds with its embedding.
        unembedding: None,
        positions: Positions::Learned(positions),
        layers,
        final_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_projection_is_transposed() {
        // Two inputs, three outputs, stored [inputs, outputs].
        let stored = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(transpose(&stored, 2, 3), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }
}

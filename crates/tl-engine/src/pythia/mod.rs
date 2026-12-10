//! Pythia: EleutherAI's GPT-NeoX models, the small open models much interpretability work is done on.
//!
//! A plain transformer: token embedding, `num_hidden_layers` blocks of rotary self-attention and a GELU
//! MLP, both read from the same residual stream (the "parallel residual"), a final layer norm and an
//! untied unembedding. [`config`] reads the dimensions and [`load`] the weights; the forward pass is
//! [`crate::dense`], shared with GPT-2.
//!
//! Every Pythia size is the same architecture, so they all load; so does any other GPT-NeoX checkpoint
//! with these tensor names.

use std::path::Path;

use anyhow::{Context, Result};

use crate::dense::model::{tensor, Activation, DenseModel, Layer, Linear, Norm, Positions, Spec};
use crate::ops::Mat;
use crate::weights::Checkpoint;

pub mod config;

pub use config::PythiaConfig;

fn norm(checkpoint: &Checkpoint, name: &str, width: usize) -> Result<Norm> {
    Ok(Norm {
        weight: tensor(checkpoint, &format!("{name}.weight"), &[width])?,
        bias: tensor(checkpoint, &format!("{name}.bias"), &[width])?,
    })
}

fn linear(checkpoint: &Checkpoint, name: &str, out: usize, inner: usize) -> Result<Linear> {
    Ok(Linear {
        weight: Mat::new(
            out,
            inner,
            tensor(checkpoint, &format!("{name}.weight"), &[out, inner])?,
        ),
        bias: tensor(checkpoint, &format!("{name}.bias"), &[out])?,
    })
}

/// Split GPT-NeoX's one projection to queries, keys and values into three.
///
/// The checkpoint stores, per head, `[query | key | value]`: output row `head * 3 * head_size + part *
/// head_size + d`. Each of the three projections returned owns its part of every head, head after head.
fn split_query_key_value(joint: Linear, width: usize, head_size: usize) -> [Linear; 3] {
    let heads = width / head_size;
    [0, 1, 2].map(|part| {
        let mut weight = Vec::with_capacity(width * width);
        let mut bias = Vec::with_capacity(width);
        for head in 0..heads {
            let first = head * 3 * head_size + part * head_size;
            weight
                .extend_from_slice(&joint.weight.data[first * width..(first + head_size) * width]);
            bias.extend_from_slice(&joint.bias[first..first + head_size]);
        }
        Linear {
            weight: Mat::new(width, width, weight),
            bias,
        }
    })
}

/// Load a GPT-NeoX checkpoint directory (`config.json`, `model.safetensors`).
pub fn load(directory: impl AsRef<Path>) -> Result<DenseModel> {
    let directory = directory.as_ref();
    let config = PythiaConfig::load(directory)?;
    let checkpoint = Checkpoint::open(directory)
        .with_context(|| format!("opening the weights in {}", directory.display()))?;
    let width = config.hidden_size;
    let inner = config.intermediate_size;
    let embedding = Mat::new(
        config.vocab_size,
        width,
        tensor(
            &checkpoint,
            "gpt_neox.embed_in.weight",
            &[config.vocab_size, width],
        )?,
    );
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for index in 0..config.num_hidden_layers {
        let prefix = format!("gpt_neox.layers.{index}");
        let joint = linear(
            &checkpoint,
            &format!("{prefix}.attention.query_key_value"),
            3 * width,
            width,
        )?;
        let [query, key, value] = split_query_key_value(joint, width, config.head_size());
        layers.push(Layer {
            attention_norm: norm(&checkpoint, &format!("{prefix}.input_layernorm"), width)?,
            mlp_norm: norm(
                &checkpoint,
                &format!("{prefix}.post_attention_layernorm"),
                width,
            )?,
            query,
            key,
            value,
            attention_out: linear(
                &checkpoint,
                &format!("{prefix}.attention.dense"),
                width,
                width,
            )?,
            mlp_up: linear(
                &checkpoint,
                &format!("{prefix}.mlp.dense_h_to_4h"),
                inner,
                width,
            )?,
            mlp_down: linear(
                &checkpoint,
                &format!("{prefix}.mlp.dense_4h_to_h"),
                width,
                inner,
            )?,
        });
    }
    let final_norm = norm(&checkpoint, "gpt_neox.final_layer_norm", width)?;
    let unembedding = Mat::new(
        config.vocab_size,
        width,
        tensor(&checkpoint, "embed_out.weight", &[config.vocab_size, width])?,
    );
    let turned = config.rotary_dims();
    let frequencies = (0..turned / 2)
        .map(|pair| {
            1.0 / config
                .rotary_emb_base
                .powf((2 * pair) as f32 / turned as f32)
        })
        .collect();
    Ok(DenseModel {
        spec: Spec {
            architecture: "gpt_neox",
            hidden: width,
            heads: config.num_attention_heads,
            layers: config.num_hidden_layers,
            inner,
            vocabulary: config.vocab_size,
            max_context: config.max_position_embeddings,
            eps: config.layer_norm_eps,
            parallel_residual: config.use_parallel_residual,
            activation: Activation::Gelu,
            eos: config.eos_token_id,
        },
        checkpoint,
        embedding,
        unembedding: Some(unembedding),
        positions: Positions::Rotary { frequencies },
        layers,
        final_norm,
    })
}

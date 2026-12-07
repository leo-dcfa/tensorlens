//! The GPT-NeoX forward pass, with a key/value cache so a new token costs one row.
//!
//! One layer, reading the residual stream `x`:
//!
//! ```text
//! attn_out = dense(attention(layer_norm_1(x)))
//! mlp_out  = down(gelu(up(layer_norm_2(x))))          (layer_norm_2(x + attn_out) without the parallel residual)
//! x        = x + attn_out + mlp_out
//! ```
//!
//! The three sites are `resid_pre` (`x` entering the layer), `attn_out` and `mlp_out`.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;

use crate::inkling::interventions::VisitIntervention;
use crate::inkling::layer::VisitRecord;
use crate::inkling::lens::{self, LensCandidate};
use crate::inkling::model::ForwardOutput;
use crate::ops::{gelu, l2_norm, layer_norm, softmax_in_place, Mat};
use crate::pythia::config::PythiaConfig;
use crate::weights::Checkpoint;

/// A weight matrix with its bias.
#[derive(Debug)]
struct Linear {
    weight: Mat,
    bias: Vec<f32>,
}

impl Linear {
    fn load(checkpoint: &Checkpoint, name: &str, out: usize, inner: usize) -> Result<Self> {
        let weight = tensor(checkpoint, &format!("{name}.weight"), &[out, inner])?;
        let bias = tensor(checkpoint, &format!("{name}.bias"), &[out])?;
        Ok(Self {
            weight: Mat::new(out, inner, weight),
            bias,
        })
    }

    /// `x * weight^T + bias` for `rows` rows.
    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = self.weight.matmul_nt(x, rows);
        for row in out.chunks_exact_mut(self.bias.len()) {
            for (value, bias) in row.iter_mut().zip(&self.bias) {
                *value += bias;
            }
        }
        out
    }
}

/// A layer norm's gain and bias.
#[derive(Debug)]
struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(checkpoint: &Checkpoint, name: &str, width: usize) -> Result<Self> {
        Ok(Self {
            weight: tensor(checkpoint, &format!("{name}.weight"), &[width])?,
            bias: tensor(checkpoint, &format!("{name}.bias"), &[width])?,
        })
    }
}

#[derive(Debug)]
struct Layer {
    attention_norm: Norm,
    mlp_norm: Norm,
    /// One projection to queries, keys and values: per head, `[query | key | value]`.
    query_key_value: Linear,
    attention_out: Linear,
    mlp_up: Linear,
    mlp_down: Linear,
}

/// Decode a tensor and check its shape.
fn tensor(checkpoint: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let meta = checkpoint
        .meta(name)
        .ok_or_else(|| anyhow!("the checkpoint has no tensor {name}"))?;
    if meta.shape != shape {
        bail!("{name} has shape {:?}, expected {shape:?}", meta.shape);
    }
    checkpoint.decode(name)
}

/// The keys and values every layer has seen so far in one sequence.
#[derive(Debug, Clone)]
pub struct PythiaState {
    /// Tokens read so far.
    pub len: usize,
    /// Per layer, `len x hidden`: each position's keys, head after head, rotary already applied.
    keys: Vec<Vec<f32>>,
    /// Per layer, `len x hidden`: each position's values.
    values: Vec<Vec<f32>>,
}

/// A loaded GPT-NeoX model.
pub struct PythiaModel {
    pub config: PythiaConfig,
    checkpoint: Checkpoint,
    /// `vocab x hidden`.
    embedding: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Norm,
    /// `vocab x hidden`, no bias.
    unembedding: Mat,
    /// The rotary frequencies, one per pair of turned dimensions.
    frequencies: Vec<f32>,
}

impl std::fmt::Debug for PythiaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PythiaModel")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl PythiaModel {
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let config = PythiaConfig::load(directory)?;
        let checkpoint = Checkpoint::open(directory)
            .with_context(|| format!("opening the weights in {}", directory.display()))?;
        let width = config.hidden_size;
        let inner = config.intermediate_size;
        let embedding = tensor(
            &checkpoint,
            "gpt_neox.embed_in.weight",
            &[config.vocab_size, width],
        )?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("gpt_neox.layers.{index}");
            layers.push(Layer {
                attention_norm: Norm::load(
                    &checkpoint,
                    &format!("{prefix}.input_layernorm"),
                    width,
                )?,
                mlp_norm: Norm::load(
                    &checkpoint,
                    &format!("{prefix}.post_attention_layernorm"),
                    width,
                )?,
                query_key_value: Linear::load(
                    &checkpoint,
                    &format!("{prefix}.attention.query_key_value"),
                    3 * width,
                    width,
                )?,
                attention_out: Linear::load(
                    &checkpoint,
                    &format!("{prefix}.attention.dense"),
                    width,
                    width,
                )?,
                mlp_up: Linear::load(
                    &checkpoint,
                    &format!("{prefix}.mlp.dense_h_to_4h"),
                    inner,
                    width,
                )?,
                mlp_down: Linear::load(
                    &checkpoint,
                    &format!("{prefix}.mlp.dense_4h_to_h"),
                    width,
                    inner,
                )?,
            });
        }
        let final_norm = Norm::load(&checkpoint, "gpt_neox.final_layer_norm", width)?;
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
        Ok(Self {
            config,
            checkpoint,
            embedding,
            layers,
            final_norm,
            unembedding,
            frequencies,
        })
    }

    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn vocabulary(&self) -> usize {
        self.config.vocab_size
    }

    /// An empty sequence.
    pub fn new_state(&self) -> PythiaState {
        PythiaState {
            len: 0,
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
        }
    }

    /// The output row of a token: the direction that raises its logit.
    pub fn unembedding_row(&self, token: u32) -> Result<Vec<f32>> {
        let width = self.config.hidden_size;
        let start = (token as usize)
            .checked_mul(width)
            .filter(|start| start + width <= self.unembedding.data.len())
            .ok_or_else(|| anyhow!("token {token} is outside the vocabulary"))?;
        Ok(self.unembedding.data[start..start + width].to_vec())
    }

    /// Turn the first `rotary_dims` dimensions of one head's vector by its position's angles.
    ///
    /// With the turned part split into halves `(a, b)`, each pair `(a_i, b_i)` rotates by
    /// `position * frequency_i`.
    fn rotate(&self, head: &mut [f32], position: usize) {
        let half = self.frequencies.len();
        for (pair, frequency) in self.frequencies.iter().enumerate() {
            let angle = position as f32 * frequency;
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (head[pair], head[half + pair]);
            head[pair] = a * cos - b * sin;
            head[half + pair] = b * cos + a * sin;
        }
    }

    /// Self-attention of `rows` new positions over everything read so far, before the output projection.
    fn attend(
        &self,
        layer: usize,
        normed: &[f32],
        rows: usize,
        state: &mut PythiaState,
    ) -> Vec<f32> {
        let width = self.config.hidden_size;
        let heads = self.config.num_attention_heads;
        let head_size = self.config.head_size();
        let offset = state.len;
        let projected = self.layers[layer].query_key_value.apply(normed, rows);
        let mut queries = vec![0.0f32; rows * width];
        let keys = &mut state.keys[layer];
        let values = &mut state.values[layer];
        keys.resize((offset + rows) * width, 0.0);
        values.resize((offset + rows) * width, 0.0);
        for row in 0..rows {
            let position = offset + row;
            for head in 0..heads {
                let source = &projected[row * 3 * width + head * 3 * head_size..][..3 * head_size];
                let slot = head * head_size;
                let query = &mut queries[row * width + slot..][..head_size];
                query.copy_from_slice(&source[..head_size]);
                self.rotate(query, position);
                let key = &mut keys[position * width + slot..][..head_size];
                key.copy_from_slice(&source[head_size..2 * head_size]);
                self.rotate(key, position);
                values[position * width + slot..][..head_size]
                    .copy_from_slice(&source[2 * head_size..]);
            }
        }
        let keys = &state.keys[layer];
        let values = &state.values[layer];
        let scale = 1.0 / (head_size as f32).sqrt();
        let mut mixed = vec![0.0f32; rows * width];
        mixed
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(row, out)| {
                // A position sees itself and everything before it.
                let visible = offset + row + 1;
                let mut weights = vec![0.0f32; visible];
                for head in 0..heads {
                    let slot = head * head_size;
                    let query = &queries[row * width + slot..][..head_size];
                    for (position, weight) in weights.iter_mut().enumerate() {
                        let key = &keys[position * width + slot..][..head_size];
                        *weight = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale;
                    }
                    softmax_in_place(&mut weights);
                    let target = &mut out[slot..slot + head_size];
                    for (position, weight) in weights.iter().enumerate() {
                        let value = &values[position * width + slot..][..head_size];
                        for (sum, v) in target.iter_mut().zip(value) {
                            *sum += weight * v;
                        }
                    }
                }
            });
        mixed
    }

    /// Run `ids` after the tokens `state` has already read.
    ///
    /// `interventions` has one entry per layer (or is empty). With `record`, the output carries every
    /// layer's sites and norms.
    pub fn forward(
        &self,
        ids: &[u32],
        state: &mut PythiaState,
        interventions: &[Option<VisitIntervention>],
        record: bool,
    ) -> Result<ForwardOutput> {
        let rows = ids.len();
        let width = self.config.hidden_size;
        if rows == 0 {
            bail!("forward needs at least one token");
        }
        if state.len + rows > self.config.max_position_embeddings {
            bail!(
                "the sequence would be {} tokens, the model reads at most {}",
                state.len + rows,
                self.config.max_position_embeddings
            );
        }
        let mut x = Vec::with_capacity(rows * width);
        for id in ids {
            let start = *id as usize * width;
            let row = self
                .embedding
                .get(start..start + width)
                .ok_or_else(|| anyhow!("token {id} is outside the vocabulary"))?;
            x.extend_from_slice(row);
        }
        let norms = |values: &[f32]| values.chunks_exact(width).map(l2_norm).collect::<Vec<_>>();
        let mut visits = Vec::with_capacity(if record { self.layers.len() } else { 0 });
        for (index, layer) in self.layers.iter().enumerate() {
            let change = interventions.get(index).and_then(Option::as_ref);
            if let Some(change) = change {
                change.apply_resid(&mut x, rows, width);
            }
            let eps = self.config.layer_norm_eps;
            let normed = layer_norm(
                &x,
                width,
                &layer.attention_norm.weight,
                &layer.attention_norm.bias,
                eps,
            );
            let mixed = self.attend(index, &normed, rows, state);
            let mut attn_out = layer.attention_out.apply(&mixed, rows);
            if let Some(change) = change {
                change.apply_attn(&mut attn_out, rows, width);
            }
            let mlp_input = if self.config.use_parallel_residual {
                layer_norm(&x, width, &layer.mlp_norm.weight, &layer.mlp_norm.bias, eps)
            } else {
                let after: Vec<f32> = x.iter().zip(&attn_out).map(|(a, b)| a + b).collect();
                layer_norm(
                    &after,
                    width,
                    &layer.mlp_norm.weight,
                    &layer.mlp_norm.bias,
                    eps,
                )
            };
            let mut hidden = layer.mlp_up.apply(&mlp_input, rows);
            hidden
                .par_iter_mut()
                .for_each(|value| *value = gelu(*value));
            let mut mlp_out = layer.mlp_down.apply(&hidden, rows);
            if let Some(change) = change {
                change.apply_mlp(&mut mlp_out, rows, width);
            }
            let resid_pre = record.then(|| x.clone());
            for ((value, attn), mlp) in x.iter_mut().zip(&attn_out).zip(&mlp_out) {
                *value += attn + mlp;
            }
            if let Some(resid_pre) = resid_pre {
                visits.push(VisitRecord {
                    resid_norm: norms(&resid_pre),
                    attn_norm: norms(&attn_out),
                    mlp_norm: norms(&mlp_out),
                    resid_pre,
                    attn_out,
                    mlp_out,
                    experts: vec![Vec::new(); rows],
                    intervened: vec![change.is_some_and(|change| change.touched); rows],
                    closed_blocks: 0,
                    sublayers: None,
                });
            }
        }
        state.len += rows;
        let hidden = layer_norm(
            &x,
            width,
            &self.final_norm.weight,
            &self.final_norm.bias,
            self.config.layer_norm_eps,
        );
        let logits = self.unembedding.matmul_nt(&hidden, rows);
        Ok(ForwardOutput {
            hidden,
            logits,
            visits,
        })
    }

    /// The logit lens: the final norm and the unembedding applied to the stream entering each layer.
    ///
    /// `residuals[layer]` is `rows x hidden`; the answer is `[position][layer]` candidates.
    pub fn lens(
        &self,
        residuals: &[Vec<f32>],
        rows: usize,
        top: usize,
    ) -> Vec<Vec<Vec<LensCandidate>>> {
        let width = self.config.hidden_size;
        let vocabulary = self.config.vocab_size;
        let mut out = vec![Vec::with_capacity(residuals.len()); rows];
        for residual in residuals {
            let normed = layer_norm(
                residual,
                width,
                &self.final_norm.weight,
                &self.final_norm.bias,
                self.config.layer_norm_eps,
            );
            let logits = self.unembedding.matmul_nt(&normed, rows);
            let picked: Vec<Vec<LensCandidate>> = logits
                .par_chunks(vocabulary)
                .map(|row| lens::top_k(row, top))
                .collect();
            for (position, candidates) in picked.into_iter().enumerate() {
                out[position].push(candidates);
            }
        }
        out
    }

    /// Greedy decoding without tracing, for tests and tools.
    pub fn greedy(&self, prompt: &[u32], max_new: usize) -> Result<Vec<u32>> {
        let mut state = self.new_state();
        let mut generated = Vec::with_capacity(max_new);
        let mut next: Vec<u32> = prompt.to_vec();
        for _ in 0..max_new {
            let output = self.forward(&next, &mut state, &[], false)?;
            let row = &output.logits[(next.len() - 1) * self.config.vocab_size..];
            let token = lens::top_k_ids(row, 1)
                .first()
                .map(|(id, _)| *id)
                .ok_or_else(|| anyhow!("the model produced no finite logit"))?;
            generated.push(token);
            next = vec![token];
        }
        Ok(generated)
    }
}

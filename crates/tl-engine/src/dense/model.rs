//! The forward pass of a dense decoder-only transformer, with a key/value cache so a new token costs one
//! row. Pythia (GPT-NeoX) and GPT-2 are both this pass; they differ in where positions enter, in the MLP's
//! activation and in whether the MLP reads the stream before or after attention has been added.
//!
//! One layer, reading the residual stream `x`:
//!
//! ```text
//! mix      = attention(layer_norm_1(x))               the heads' outputs, head after head
//! attn_out = out(mix)
//! mlp_out  = down(act(up(layer_norm_2(x + attn_out))))    (layer_norm_2(x) with the parallel residual)
//! x        = x + attn_out + mlp_out
//! ```
//!
//! The three sites are `resid_pre` (`x` entering the layer), `attn_out` and `mlp_out`. Attention also
//! reports its weights (which positions each head read from) and `mix`, where one head can be changed.

use std::path::Path;

use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;

use crate::dense::changes::LayerChange;
use crate::inkling::layer::VisitRecord;
use crate::inkling::lens::{self, LensCandidate};
use crate::inkling::model::ForwardOutput;
use crate::ops::{gelu, gelu_tanh, l2_norm, layer_norm, softmax_in_place, Mat};
use crate::weights::Checkpoint;

/// The MLP's activation function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// The exact GELU.
    Gelu,
    /// GPT-2's tanh approximation of it.
    GeluTanh,
}

/// The shape of a dense model, whatever family it comes from.
#[derive(Debug, Clone)]
pub struct Spec {
    /// The family, as its `config.json` names it: `"gpt_neox"` or `"gpt2"`.
    pub architecture: &'static str,
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    /// Width of the MLP's hidden layer.
    pub inner: usize,
    pub vocabulary: usize,
    pub max_context: usize,
    pub eps: f32,
    /// True when the MLP reads the stream entering the layer; false when it reads it after attention.
    pub parallel_residual: bool,
    pub activation: Activation,
    /// The token that ends a text.
    pub eos: u32,
}

impl Spec {
    /// Dimensions of one attention head.
    pub fn head_size(&self) -> usize {
        self.hidden / self.heads
    }
}

/// A weight matrix with its bias.
#[derive(Debug)]
pub(crate) struct Linear {
    pub weight: Mat,
    pub bias: Vec<f32>,
}

impl Linear {
    /// `x * weight^T + bias` for `rows` rows.
    pub(crate) fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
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
pub(crate) struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// One layer's weights. The query, key and value projections are `hidden x hidden`, head after head: head
/// `h` owns output rows `h * head_size..(h + 1) * head_size` of each.
#[derive(Debug)]
pub(crate) struct Layer {
    pub attention_norm: Norm,
    pub mlp_norm: Norm,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub attention_out: Linear,
    pub mlp_up: Linear,
    pub mlp_down: Linear,
}

/// How the model knows where a token is.
#[derive(Debug)]
pub(crate) enum Positions {
    /// Queries and keys are turned by their position's angles (GPT-NeoX). One frequency per pair of turned
    /// dimensions; the turned dimensions are the first `2 * frequencies.len()` of every head.
    Rotary { frequencies: Vec<f32> },
    /// A learned vector per position, `max_context x hidden`, added to the token embedding (GPT-2).
    Learned(Vec<f32>),
}

/// Decode a tensor and check its shape.
pub(crate) fn tensor(checkpoint: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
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
pub struct DenseState {
    /// Tokens read so far.
    pub len: usize,
    /// Per layer, `len x hidden`: each position's keys, head after head, positions already applied.
    keys: Vec<Vec<f32>>,
    /// Per layer, `len x hidden`: each position's values.
    values: Vec<Vec<f32>>,
}

/// What attention reported besides its contribution, for the positions of one forward.
#[derive(Debug, Clone, Default)]
pub struct AttentionRecord {
    /// For each new position in turn, for each head, the weights over the positions it can see (itself and
    /// everything before it): position `p` takes `heads * (p + 1)` values.
    pub weights: Vec<f32>,
    /// The heads' outputs before the output projection, `rows x hidden`, head after head.
    pub mix: Vec<f32>,
}

/// A forward pass with everything it can report.
#[derive(Debug, Clone)]
pub struct Forward {
    pub output: ForwardOutput,
    /// One entry per layer, when the pass was recorded.
    pub attention: Vec<AttentionRecord>,
}

/// A loaded dense model.
pub struct DenseModel {
    pub spec: Spec,
    pub(crate) checkpoint: Checkpoint,
    /// `vocab x hidden`.
    pub(crate) embedding: Mat,
    /// `vocab x hidden`, no bias; `None` when the model unembeds with its embedding (GPT-2).
    pub(crate) unembedding: Option<Mat>,
    pub(crate) positions: Positions,
    pub(crate) layers: Vec<Layer>,
    pub(crate) final_norm: Norm,
}

impl std::fmt::Debug for DenseModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseModel")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl DenseModel {
    /// Load whichever dense model `directory` holds.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        if crate::pythia::PythiaConfig::matches(directory) {
            crate::pythia::load(directory)
        } else if crate::gpt2::Gpt2Config::matches(directory) {
            crate::gpt2::load(directory)
        } else {
            bail!(
                "{} holds neither a GPT-NeoX nor a GPT-2 checkpoint",
                directory.display()
            )
        }
    }

    /// Whether `directory` holds a model this pass runs.
    pub fn matches(directory: impl AsRef<Path>) -> bool {
        let directory = directory.as_ref();
        crate::pythia::PythiaConfig::matches(directory)
            || crate::gpt2::Gpt2Config::matches(directory)
    }

    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    pub fn hidden_size(&self) -> usize {
        self.spec.hidden
    }

    pub fn vocabulary(&self) -> usize {
        self.spec.vocabulary
    }

    /// An empty sequence.
    pub fn new_state(&self) -> DenseState {
        DenseState {
            len: 0,
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
        }
    }

    /// The matrix that turns the final state into logits.
    pub(crate) fn unembedding(&self) -> &Mat {
        self.unembedding.as_ref().unwrap_or(&self.embedding)
    }

    /// The output row of a token: the direction that raises its logit.
    pub fn unembedding_row(&self, token: u32) -> Result<Vec<f32>> {
        let width = self.spec.hidden;
        let data = &self.unembedding().data;
        let start = (token as usize)
            .checked_mul(width)
            .filter(|start| start + width <= data.len())
            .ok_or_else(|| anyhow!("token {token} is outside the vocabulary"))?;
        Ok(data[start..start + width].to_vec())
    }

    /// The logits of `tokens` for one final (normalised) state.
    pub fn logits_of(&self, hidden: &[f32], tokens: &[u32]) -> Result<Vec<f32>> {
        let width = self.spec.hidden;
        let data = &self.unembedding().data;
        tokens
            .iter()
            .map(|token| {
                let start = *token as usize * width;
                let row = data
                    .get(start..start + width)
                    .ok_or_else(|| anyhow!("token {token} is outside the vocabulary"))?;
                Ok(row.iter().zip(hidden).map(|(w, h)| w * h).sum())
            })
            .collect()
    }

    /// Turn the rotary dimensions of one head's vector by its position's angles.
    ///
    /// With the turned part split into halves `(a, b)`, each pair `(a_i, b_i)` rotates by
    /// `position * frequency_i`.
    fn rotate(frequencies: &[f32], head: &mut [f32], position: usize) {
        Self::turn(frequencies, head, position as f32);
    }

    /// [`Self::rotate`] for any multiple of the frequencies: a negative `position` turns back.
    pub(crate) fn turn(frequencies: &[f32], head: &mut [f32], position: f32) {
        let half = frequencies.len();
        for (pair, frequency) in frequencies.iter().enumerate() {
            let angle = position * frequency;
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (head[pair], head[half + pair]);
            head[pair] = a * cos - b * sin;
            head[half + pair] = b * cos + a * sin;
        }
    }

    /// Self-attention of `rows` new positions over everything read so far: the heads' outputs before the
    /// output projection and, with `record`, the weights.
    fn attend(
        &self,
        layer: usize,
        normed: &[f32],
        rows: usize,
        state: &mut DenseState,
        record: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let width = self.spec.hidden;
        let heads = self.spec.heads;
        let head_size = self.spec.head_size();
        let offset = state.len;
        let weights = &self.layers[layer];
        let mut queries = weights.query.apply(normed, rows);
        let mut new_keys = weights.key.apply(normed, rows);
        let new_values = weights.value.apply(normed, rows);
        if let Positions::Rotary { frequencies } = &self.positions {
            for row in 0..rows {
                for head in 0..heads {
                    let slot = row * width + head * head_size;
                    Self::rotate(
                        frequencies,
                        &mut queries[slot..slot + head_size],
                        offset + row,
                    );
                    Self::rotate(
                        frequencies,
                        &mut new_keys[slot..slot + head_size],
                        offset + row,
                    );
                }
            }
        }
        state.keys[layer].truncate(offset * width);
        state.keys[layer].extend_from_slice(&new_keys);
        state.values[layer].truncate(offset * width);
        state.values[layer].extend_from_slice(&new_values);
        let keys = &state.keys[layer];
        let values = &state.values[layer];
        let scale = 1.0 / (head_size as f32).sqrt();
        let per_row: Vec<(Vec<f32>, Vec<f32>)> = (0..rows)
            .into_par_iter()
            .map(|row| {
                // A position sees itself and everything before it.
                let visible = offset + row + 1;
                let mut out = vec![0.0f32; width];
                let mut kept = Vec::with_capacity(if record { heads * visible } else { 0 });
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
                    if record {
                        kept.extend_from_slice(&weights);
                    }
                }
                (out, kept)
            })
            .collect();
        let mut mix = Vec::with_capacity(rows * width);
        let mut kept = Vec::new();
        for (out, weights) in per_row {
            mix.extend_from_slice(&out);
            kept.extend_from_slice(&weights);
        }
        (mix, kept)
    }

    /// The token embeddings of `ids` at sequence positions `offset..`, with the learned positions added
    /// when the model has them.
    fn embed(&self, ids: &[u32], offset: usize) -> Result<Vec<f32>> {
        let width = self.spec.hidden;
        let mut x = Vec::with_capacity(ids.len() * width);
        for id in ids {
            let start = *id as usize * width;
            let row = self
                .embedding
                .data
                .get(start..start + width)
                .ok_or_else(|| anyhow!("token {id} is outside the vocabulary"))?;
            x.extend_from_slice(row);
        }
        if let Positions::Learned(table) = &self.positions {
            let learned = &table[offset * width..(offset + ids.len()) * width];
            for (value, position) in x.iter_mut().zip(learned) {
                *value += position;
            }
        }
        Ok(x)
    }

    /// Run layers `first..` on `x`, the stream entering layer `first` for `rows` new positions, and leave
    /// the stream after the last layer in `x`. `state` gains the new positions' keys and values (its
    /// length is the caller's to advance).
    ///
    /// `changes` has one entry per layer (or is empty). With `record`, every layer run reports its sites,
    /// its norms and its attention.
    pub(crate) fn run_layers(
        &self,
        first: usize,
        x: &mut [f32],
        rows: usize,
        state: &mut DenseState,
        changes: &[Option<LayerChange>],
        record: bool,
    ) -> (Vec<VisitRecord>, Vec<AttentionRecord>) {
        let width = self.spec.hidden;
        let offset = state.len;
        let eps = self.spec.eps;
        let norms = |values: &[f32]| values.chunks_exact(width).map(l2_norm).collect::<Vec<_>>();
        let mut visits = Vec::new();
        let mut attention = Vec::new();
        for (index, layer) in self.layers.iter().enumerate().skip(first) {
            let change = changes.get(index).and_then(Option::as_ref);
            if let Some(change) = change {
                change.apply_resid(x, rows, width, offset);
            }
            let normed = layer_norm(
                x,
                width,
                &layer.attention_norm.weight,
                &layer.attention_norm.bias,
                eps,
            );
            let (mut mix, weights) = self.attend(index, &normed, rows, state, record);
            if let Some(change) = change {
                change.apply_mix(&mut mix, rows, width, offset);
            }
            let mut attn_out = layer.attention_out.apply(&mix, rows);
            if let Some(change) = change {
                change.apply_attn(&mut attn_out, rows, width, offset);
            }
            let mlp_input = if self.spec.parallel_residual {
                layer_norm(x, width, &layer.mlp_norm.weight, &layer.mlp_norm.bias, eps)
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
            let activation = match self.spec.activation {
                Activation::Gelu => gelu,
                Activation::GeluTanh => gelu_tanh,
            };
            hidden
                .par_iter_mut()
                .for_each(|value| *value = activation(*value));
            let mut mlp_out = layer.mlp_down.apply(&hidden, rows);
            if let Some(change) = change {
                change.apply_mlp(&mut mlp_out, rows, width, offset);
            }
            let resid_pre = record.then(|| x.to_vec());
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
                    intervened: (0..rows)
                        .map(|row| change.is_some_and(|change| change.touches(offset + row)))
                        .collect(),
                    closed_blocks: 0,
                    sublayers: None,
                });
                attention.push(AttentionRecord { weights, mix });
            }
        }
        (visits, attention)
    }

    /// What the heads of `layer` write (before the output projection) when the layer reads the stream
    /// `x` for a whole sequence of `rows` positions.
    pub(crate) fn head_outputs(&self, layer: usize, x: &[f32], rows: usize) -> Vec<f32> {
        let norm = &self.layers[layer].attention_norm;
        let normed = layer_norm(x, self.spec.hidden, &norm.weight, &norm.bias, self.spec.eps);
        self.attend(layer, &normed, rows, &mut self.new_state(), false)
            .0
    }

    /// The final layer norm of a stream, `rows x hidden`.
    pub(crate) fn final_state(&self, x: &[f32]) -> Vec<f32> {
        layer_norm(
            x,
            self.spec.hidden,
            &self.final_norm.weight,
            &self.final_norm.bias,
            self.spec.eps,
        )
    }

    fn check_room(&self, ids: &[u32], state: &DenseState) -> Result<()> {
        if ids.is_empty() {
            bail!("forward needs at least one token");
        }
        if state.len + ids.len() > self.spec.max_context {
            bail!(
                "the sequence would be {} tokens, the model reads at most {}",
                state.len + ids.len(),
                self.spec.max_context
            );
        }
        Ok(())
    }

    /// Run `ids` after the tokens `state` has already read, reporting everything when `record` is set.
    pub fn forward_with(
        &self,
        ids: &[u32],
        state: &mut DenseState,
        changes: &[Option<LayerChange>],
        record: bool,
    ) -> Result<Forward> {
        self.check_room(ids, state)?;
        let rows = ids.len();
        let mut x = self.embed(ids, state.len)?;
        let (visits, attention) = self.run_layers(0, &mut x, rows, state, changes, record);
        state.len += rows;
        let hidden = self.final_state(&x);
        let logits = self.unembedding().matmul_nt(&hidden, rows);
        Ok(Forward {
            output: ForwardOutput {
                hidden,
                logits,
                visits,
            },
            attention,
        })
    }

    /// Run `ids` after the tokens `state` has already read.
    ///
    /// `changes` has one entry per layer (or is empty). With `record`, the output carries every layer's
    /// sites and norms.
    pub fn forward(
        &self,
        ids: &[u32],
        state: &mut DenseState,
        changes: &[Option<LayerChange>],
        record: bool,
    ) -> Result<ForwardOutput> {
        Ok(self.forward_with(ids, state, changes, record)?.output)
    }

    /// The stream entering layer 0 for a whole sequence read at once.
    pub(crate) fn embed_sequence(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.check_room(ids, &self.new_state())?;
        self.embed(ids, 0)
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
        let vocabulary = self.spec.vocabulary;
        let mut out = vec![Vec::with_capacity(residuals.len()); rows];
        for residual in residuals {
            let logits = self
                .unembedding()
                .matmul_nt(&self.final_state(residual), rows);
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
            let row = &output.logits[(next.len() - 1) * self.spec.vocabulary..];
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

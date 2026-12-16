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

/// How many rows of the write lens share one vocabulary product.
const WRITE_PANEL_ROWS: usize = 96;

/// What each layer's attention and MLP write whatever the token: their mean contribution over some
/// texts. A sublayer writes much the same large vector on every token, and read as tokens that vector
/// drowns what the sublayer wrote for this token in particular; the write lens reads a write over it.
#[derive(Debug, Clone)]
pub struct WriteBaseline {
    /// Per layer, the mean attention write and the mean MLP write, each `hidden` long.
    pub layers: Vec<[Vec<f32>; 2]>,
    /// How many tokens the means are over.
    pub tokens: usize,
}

/// A token of the write lens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrittenToken {
    pub id: u32,
    /// What the write adds to the token's logit, over what it adds to the average token.
    pub logit: f32,
    /// `logit` in units of the spread of what the write adds across the vocabulary: how far this
    /// token stands out from the rest. A write that is about a few tokens scores high; one that moves
    /// every logit a little does not.
    pub standout: f32,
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

    /// One position's two writes at one recorded layer as the final norm would hand them to the
    /// unembedding: `2 x hidden`, attention's row then the MLP's.
    ///
    /// The final norm centres the stream, divides it by its spread and multiplies by a gain. A write is
    /// read the same way, with the spread of the stream leaving the layer (the stream plus both writes):
    /// its centred values times the gain, over that spread. Only the division depends on the rest of the
    /// stream, so the two writes of a layer add up to the logit lens leaving the layer minus the lens
    /// entering it, taken at the leaving stream's spread.
    ///
    /// With a `usual` write (see [`WriteBaseline`]) each row is the write minus the usual one.
    fn write_rows(
        &self,
        record: &VisitRecord,
        usual: Option<&[Vec<f32>; 2]>,
        position: usize,
        rows: &mut Vec<f32>,
    ) {
        let width = self.spec.hidden;
        let at = position * width..(position + 1) * width;
        let stream = &record.resid_pre[at.clone()];
        let writes = [&record.attn_out[at.clone()], &record.mlp_out[at]];
        let mean = |values: &mut dyn Iterator<Item = f32>| values.sum::<f32>() / width as f32;
        let leaving = |index: usize| stream[index] + writes[0][index] + writes[1][index];
        let centre = mean(&mut (0..width).map(leaving));
        let variance = mean(&mut (0..width).map(|index| (leaving(index) - centre).powi(2)));
        let scale = 1.0 / (variance + self.spec.eps).sqrt();
        for (part, write) in writes.into_iter().enumerate() {
            // A sublayer that wrote nothing here (switched off, say) reads as nothing, not as the
            // absence of its usual write.
            let usual = usual
                .map(|usual| usual[part].as_slice())
                .filter(|_| write.iter().any(|value| *value != 0.0));
            let value = |index: usize| write[index] - usual.map_or(0.0, |usual| usual[index]);
            let centre = mean(&mut (0..width).map(value));
            let gain = &self.final_norm.weight;
            rows.extend((0..width).map(|index| (value(index) - centre) * gain[index] * scale));
        }
    }

    /// Rows for the unembedding (`count x hidden`) to logits, each row centred over the vocabulary: a
    /// shift of every logit alike changes no probability.
    fn centred_logits(&self, rows: &[f32], count: usize) -> Vec<f32> {
        let mut logits = self.unembedding().matmul_nt(rows, count);
        logits
            .par_chunks_mut(self.spec.vocabulary)
            .for_each(|logits| {
                let centre = logits.iter().sum::<f32>() / logits.len() as f32;
                for value in logits.iter_mut() {
                    *value -= centre;
                }
            });
        logits
    }

    /// What the attention and the MLP of one recorded layer add to every logit at one position:
    /// `2 x vocabulary`, attention's row first (see [`Self::write_rows`]).
    pub fn write_logits(
        &self,
        record: &VisitRecord,
        usual: Option<&[Vec<f32>; 2]>,
        position: usize,
    ) -> Vec<f32> {
        let mut rows = Vec::with_capacity(2 * self.spec.hidden);
        self.write_rows(record, usual, position, &mut rows);
        self.centred_logits(&rows, 2)
    }

    /// The write lens: the `top` tokens each layer's attention and MLP raise most at each of `rows`
    /// positions, with what they add to each token's logit. The answer is `[position][layer]`,
    /// attention's tokens then the MLP's; a sublayer that wrote nothing has none.
    ///
    /// With a `baseline`, a write is read as what it adds over the layer's usual write.
    pub fn write_lens(
        &self,
        visits: &[VisitRecord],
        baseline: Option<&WriteBaseline>,
        rows: usize,
        top: usize,
    ) -> Vec<Vec<[Vec<WrittenToken>; 2]>> {
        let width = self.spec.hidden;
        let vocabulary = self.spec.vocabulary;
        let per_position = 2 * visits.len();
        if per_position == 0 {
            return vec![Vec::new(); rows];
        }
        // One vocabulary product for all the layers of a few positions: the blocked product is many
        // times faster on a wide panel than on two rows at a time.
        let step = (WRITE_PANEL_ROWS / per_position).max(1);
        let mut out = Vec::with_capacity(rows);
        for first in (0..rows).step_by(step) {
            let positions = step.min(rows - first);
            let mut panel = Vec::with_capacity(positions * per_position * width);
            for position in first..first + positions {
                for (layer, record) in visits.iter().enumerate() {
                    let usual = baseline.and_then(|baseline| baseline.layers.get(layer));
                    self.write_rows(record, usual, position, &mut panel);
                }
            }
            let logits = self.centred_logits(&panel, positions * per_position);
            let mut picked = logits
                .par_chunks(vocabulary)
                .map(|row| {
                    // The row is centred, so its root mean square is its spread over the vocabulary.
                    let spread = (row.iter().map(|value| value * value).sum::<f32>()
                        / row.len() as f32)
                        .sqrt();
                    if spread == 0.0 {
                        // Nothing was written (a sublayer switched off, say).
                        return Vec::new();
                    }
                    lens::top_k_ids(row, top)
                        .into_iter()
                        .map(|(id, logit)| WrittenToken {
                            id,
                            logit,
                            standout: logit / spread,
                        })
                        .collect()
                })
                .collect::<Vec<Vec<WrittenToken>>>()
                .into_iter();
            for _ in 0..positions {
                out.push(
                    (0..visits.len())
                        .map(|_| [picked.next().unwrap(), picked.next().unwrap()])
                        .collect(),
                );
            }
        }
        out
    }

    /// What every layer's attention and MLP write on average over `texts`, leaving out each text's
    /// first token (whose stream is unlike any other's).
    pub fn write_baseline(&self, texts: &[Vec<u32>]) -> Result<WriteBaseline> {
        let width = self.spec.hidden;
        let layers = self.layers.len();
        let sums: Vec<(Vec<f64>, usize)> = texts
            .par_iter()
            .filter(|tokens| tokens.len() > 1)
            .map(|tokens| -> Result<(Vec<f64>, usize)> {
                let mut x = self.embed_sequence(tokens)?;
                let mut state = self.new_state();
                let (visits, _) = self.run_layers(0, &mut x, tokens.len(), &mut state, &[], true);
                let mut sum = vec![0.0f64; layers * 2 * width];
                for (layer, record) in visits.iter().enumerate() {
                    for (part, write) in [&record.attn_out, &record.mlp_out].into_iter().enumerate()
                    {
                        let total = &mut sum[(layer * 2 + part) * width..][..width];
                        for row in write.chunks_exact(width).skip(1) {
                            for (total, value) in total.iter_mut().zip(row) {
                                *total += f64::from(*value);
                            }
                        }
                    }
                }
                Ok((sum, tokens.len() - 1))
            })
            .collect::<Result<_>>()?;
        let tokens: usize = sums.iter().map(|(_, count)| count).sum();
        if tokens == 0 {
            bail!("a write baseline needs at least one text of two tokens");
        }
        let mut total = vec![0.0f64; layers * 2 * width];
        for (sum, _) in &sums {
            for (total, value) in total.iter_mut().zip(sum) {
                *total += value;
            }
        }
        let mean = |layer: usize, part: usize| -> Vec<f32> {
            total[(layer * 2 + part) * width..][..width]
                .iter()
                .map(|value| (value / tokens as f64) as f32)
                .collect()
        };
        Ok(WriteBaseline {
            layers: (0..layers)
                .map(|layer| [mean(layer, 0), mean(layer, 1)])
                .collect(),
            tokens,
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The small GPT-2 with random weights that lives in the fixtures.
    fn tiny() -> DenseModel {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gpt2-tiny");
        DenseModel::load(folder).expect("the tiny GPT-2 loads")
    }

    fn centred(mut row: Vec<f32>) -> Vec<f32> {
        let centre = row.iter().sum::<f32>() / row.len() as f32;
        for value in &mut row {
            *value -= centre;
        }
        row
    }

    #[test]
    fn the_two_writes_of_a_layer_add_up_to_the_change_in_the_lens() {
        let model = tiny();
        let width = model.spec.hidden;
        let ids = [5u32, 17, 3, 200, 41, 9];
        let forward = model
            .forward_with(&ids, &mut model.new_state(), &[], true)
            .unwrap();
        for record in &forward.output.visits {
            for position in 0..ids.len() {
                let at = position * width..(position + 1) * width;
                let entering = &record.resid_pre[at.clone()];
                let leaving: Vec<f32> = entering
                    .iter()
                    .zip(&record.attn_out[at.clone()])
                    .zip(&record.mlp_out[at])
                    .map(|((stream, attention), mlp)| stream + attention + mlp)
                    .collect();
                // The lens of the stream leaving the layer, and of the stream entering it read at the
                // leaving stream's spread: centred, times the gain, over that spread.
                let mean = leaving.iter().sum::<f32>() / width as f32;
                let variance =
                    leaving.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
                let scale = 1.0 / (variance + model.spec.eps).sqrt();
                let entering_mean = entering.iter().sum::<f32>() / width as f32;
                let rescaled: Vec<f32> = entering
                    .iter()
                    .zip(model.final_norm.weight.iter().zip(&model.final_norm.bias))
                    .map(|(value, (gain, bias))| (value - entering_mean) * scale * gain + bias)
                    .collect();
                let after = centred(
                    model
                        .unembedding()
                        .matmul_nt(&model.final_state(&leaving), 1),
                );
                let before = centred(model.unembedding().matmul_nt(&rescaled, 1));
                let writes = model.write_logits(record, None, position);
                let (attention, mlp) = writes.split_at(model.spec.vocabulary);
                let size = after.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                for token in 0..model.spec.vocabulary {
                    let change = after[token] - before[token];
                    let written = attention[token] + mlp[token];
                    assert!(
                        (change - written).abs() <= 1e-4 * size.max(1.0),
                        "token {token} at position {position}: the lens moved {change}, the writes \
                         add {written}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_write_lens_is_the_same_read_one_position_or_many_at_a_time() {
        let model = tiny();
        // More positions than one panel holds, so the panels' bookkeeping is exercised.
        let ids: Vec<u32> = (0..40u32).map(|index| (index * 37 + 11) % 211).collect();
        let forward = model
            .forward_with(&ids, &mut model.new_state(), &[], true)
            .unwrap();
        let visits = &forward.output.visits;
        let lens = model.write_lens(visits, None, ids.len(), 3);
        assert_eq!(lens.len(), ids.len());
        for (position, layers) in lens.iter().enumerate() {
            assert_eq!(layers.len(), model.spec.layers);
            for (layer, parts) in layers.iter().enumerate() {
                let logits = model.write_logits(&visits[layer], None, position);
                for (part, written) in parts.iter().enumerate() {
                    let row = &logits[part * model.spec.vocabulary..][..model.spec.vocabulary];
                    let spread = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32).sqrt();
                    assert_eq!(written.len(), 3);
                    // Strongest first, each with the logit of its own token and how far it stands out.
                    let largest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    assert!((written[0].logit - largest).abs() <= 1e-5 * largest.abs().max(1.0));
                    for pair in written.windows(2) {
                        assert!(pair[0].logit >= pair[1].logit);
                    }
                    for token in written {
                        let expected = row[token.id as usize];
                        assert!((token.logit - expected).abs() <= 1e-5 * expected.abs().max(1.0));
                        assert!(token.logit > 0.0);
                        assert!((token.standout - token.logit / spread).abs() < 1e-3);
                    }
                }
            }
        }
    }

    #[test]
    fn a_write_is_read_over_the_usual_write_and_nothing_written_reads_as_nothing() {
        let model = tiny();
        let width = model.spec.hidden;
        let text: Vec<u32> = vec![210, 5, 17, 3, 200];
        let baseline = model
            .write_baseline(&[text.clone(), vec![210, 9, 9, 41]])
            .unwrap();
        assert_eq!(baseline.tokens, 4 + 3);
        assert_eq!(baseline.layers.len(), model.spec.layers);

        // The usual write is the mean over the texts' tokens after their first.
        let forward = |ids: &[u32]| {
            model
                .forward_with(ids, &mut model.new_state(), &[], true)
                .unwrap()
                .output
                .visits
        };
        let (first, second) = (forward(&text), forward(&[210, 9, 9, 41]));
        for layer in 0..model.spec.layers {
            for dim in [0, width / 2, width - 1] {
                let sum: f32 = (1..5)
                    .map(|row| first[layer].mlp_out[row * width + dim])
                    .chain((1..4).map(|row| second[layer].mlp_out[row * width + dim]))
                    .sum();
                let mean = baseline.layers[layer][1][dim];
                assert!((sum / 7.0 - mean).abs() <= 1e-5 * mean.abs().max(1.0));
            }
        }

        // Reading a write over itself leaves nothing, and so does a sublayer that wrote nothing: it is
        // not read as the absence of its usual write.
        let mut record = first[1].clone();
        let itself = [
            record.attn_out[2 * width..3 * width].to_vec(),
            record.mlp_out[2 * width..3 * width].to_vec(),
        ];
        let over_itself = model.write_logits(&record, Some(&itself), 2);
        assert!(over_itself.iter().all(|value| value.abs() < 1e-4));
        record.mlp_out.fill(0.0);
        let lens = model.write_lens(&[record], Some(&baseline), text.len(), 2);
        for parts in lens.iter().map(|layers| &layers[0]) {
            assert_eq!(parts[0].len(), 2);
            assert!(parts[1].is_empty());
        }
        assert!(model.write_baseline(&[vec![210]]).is_err());
    }
}

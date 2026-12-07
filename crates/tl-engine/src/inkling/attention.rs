//! Relative attention with a query-dependent sink, over a per-visit key/value cache.
//!
//! Each query row scores the cached keys by `q . k / sqrt(head_dim)` plus a relative-position bias read
//! from a per-head profile, plus one extra logit (the sink) for a key whose vectors are zero. Causal
//! masking and the sliding window are applied as negative infinities before the softmax.

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::inkling::config::TextConfig;
use crate::inkling::sconv::{convolve, ConvState, ConvWeights};
use crate::ops::{rms_norm, sigmoid, softmax_in_place, Mat};

/// The attention projections of one layer, in `f32`.
#[derive(Debug)]
pub struct AttentionWeights {
    /// Query projection, `[heads * head_dim, hidden]`.
    pub wq: Mat,
    /// Key projection, `[kv heads * head_dim, hidden]`.
    pub wk: Mat,
    /// Value projection, `[kv heads * head_dim, hidden]`.
    pub wv: Mat,
    /// Relative-profile projection, `[heads * d_rel, hidden]`.
    pub wr: Mat,
    /// Sink logits, `[heads, hidden]`.
    pub sink: Mat,
    /// Output gate, `[heads * head_dim, hidden]`.
    pub gate: Mat,
    /// Output projection, `[hidden, heads * head_dim]`.
    pub out: Mat,
    /// Per-head, per-dimension query scale.
    pub q_scale: Vec<f32>,
    /// Per-head, per-dimension relative scale.
    pub r_scale: Vec<f32>,
    /// Relative distance to profile projection, `[d_rel, rel_extent]`.
    pub rel_basis: Mat,
    /// Whether the layer visits a sliding window only.
    pub is_local: bool,
}

/// The key/value state one layer visit keeps for every token it has read.
#[derive(Debug, Clone)]
pub struct KvState {
    /// Number of heads of the stored keys and values.
    pub heads: usize,
    /// Width of one head.
    pub dim: usize,
    /// Keys, one `Vec` per head, each `len * dim` row major.
    pub keys: Vec<Vec<f32>>,
    /// Values, one `Vec` per head, each `len * dim` row major.
    pub values: Vec<Vec<f32>>,
    /// Number of rows stored.
    pub len: usize,
}

impl KvState {
    /// Empty state for `heads` heads of width `dim`.
    pub fn new(heads: usize, dim: usize) -> Self {
        Self {
            heads,
            dim,
            keys: vec![Vec::new(); heads],
            values: vec![Vec::new(); heads],
            len: 0,
        }
    }

    /// Discard every stored row.
    pub fn clear(&mut self) {
        for head in &mut self.keys {
            head.clear();
        }
        for head in &mut self.values {
            head.clear();
        }
        self.len = 0;
    }

    /// Append `rows` new rows, given in `[row][head][dim]` layout.
    fn append(&mut self, keys: &[f32], values: &[f32], rows: usize) {
        let width = self.heads * self.dim;
        for head in 0..self.heads {
            let k = &mut self.keys[head];
            let v = &mut self.values[head];
            k.reserve(rows * self.dim);
            v.reserve(rows * self.dim);
            for row in 0..rows {
                let base = row * width + head * self.dim;
                k.extend_from_slice(&keys[base..base + self.dim]);
                v.extend_from_slice(&values[base..base + self.dim]);
            }
        }
        self.len += rows;
    }
}

/// Clip each row of `x` (laid out `[rows][groups][width]`) to an L2 norm of at most `limit`, after
/// multiplying by an optional per-group, per-width scale.
fn clip_heads(
    x: &[f32],
    rows: usize,
    groups: usize,
    width: usize,
    limit: f32,
    scale: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * groups * width];
    for row in 0..rows {
        for group in 0..groups {
            let src = &x[(row * groups + group) * width..(row * groups + group + 1) * width];
            let dst = &mut out[(row * groups + group) * width..(row * groups + group + 1) * width];
            let mut sum = 0.0f32;
            for i in 0..width {
                let value = match scale {
                    Some(scale) => src[i] * scale[group * width + i],
                    None => src[i],
                };
                dst[i] = value;
                sum += value * value;
            }
            let norm = sum.sqrt();
            let factor = (limit / (norm + 1e-6)).min(1.0);
            for value in dst.iter_mut() {
                *value *= factor;
            }
        }
    }
    out
}

/// The per-row position scale a global visit applies to queries and profiles.
fn position_scale(cfg: &TextConfig, position: usize) -> f32 {
    1.0 + cfg.log_scaling_alpha * (position as f32 / cfg.log_scaling_n_floor).max(1.0).ln()
}

/// Run one layer visit's attention.
///
/// The three inputs are the normalised (and, on looped passes, message-blended) sources of the query,
/// key and value branches. `offset` is the number of tokens the visit read before this call.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    cfg: &TextConfig,
    weights: &AttentionWeights,
    k_conv: &ConvWeights,
    v_conv: &ConvWeights,
    kv: &mut KvState,
    k_tail: &mut ConvState,
    v_tail: &mut ConvState,
    q_input: &[f32],
    k_input: &[f32],
    v_input: &[f32],
    rows: usize,
    offset: usize,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let heads = cfg.num_attention_heads;
    let kv_heads = cfg.num_key_value_heads;
    let dim = cfg.head_dim;
    let d_rel = cfg.d_rel;
    let extent = cfg.rel_extent;
    if q_input.len() != rows * hidden
        || k_input.len() != rows * hidden
        || v_input.len() != rows * hidden
    {
        bail!("attention inputs do not have {rows} rows of width {hidden}");
    }
    let q_lin = weights.wq.matmul_nt(q_input, rows);
    let r_lin = weights.wr.matmul_nt(q_input, rows);
    let sink_lin = weights.sink.matmul_nt(q_input, rows);
    let gate_lin = weights.gate.matmul_nt(q_input, rows);
    let k_lin = weights.wk.matmul_nt(k_input, rows);
    let v_lin = weights.wv.matmul_nt(v_input, rows);

    let k_conv_out = convolve(k_conv, k_tail, &k_lin, rows, Some(k_input));
    let v_conv_out = convolve(v_conv, v_tail, &v_lin, rows, Some(v_input));

    let mut q = clip_heads(
        &q_lin,
        rows,
        heads,
        dim,
        cfg.qk_l2_clip_threshold,
        Some(&weights.q_scale),
    );
    let mut rel = clip_heads(
        &r_lin,
        rows,
        heads,
        d_rel,
        cfg.rel_l2_clip_threshold,
        Some(&weights.r_scale),
    );
    let k = clip_heads(
        &k_conv_out,
        rows,
        kv_heads,
        dim,
        cfg.qk_l2_clip_threshold,
        None,
    );
    let mut v = v_conv_out;
    if cfg.use_value_norm_no_gamma {
        v = rms_norm(&v, rows * kv_heads, dim, None, cfg.rms_norm_eps);
    }
    let sliding = weights.is_local;
    if !sliding {
        for row in 0..rows {
            let tau = position_scale(cfg, offset + row + 1);
            for head in 0..heads {
                let q_base = (row * heads + head) * dim;
                for d in 0..dim {
                    q[q_base + d] *= tau;
                }
                let r_base = (row * heads + head) * d_rel;
                for d in 0..d_rel {
                    rel[r_base + d] *= tau;
                }
            }
        }
    }
    // Profiles: one bias profile of `extent` values per (row, head).
    let mut profiles = vec![0.0f32; rows * heads * extent];
    let basis = &weights.rel_basis;
    for row in 0..rows {
        for head in 0..heads {
            let src = &rel[(row * heads + head) * d_rel..(row * heads + head + 1) * d_rel];
            let dst =
                &mut profiles[(row * heads + head) * extent..(row * heads + head + 1) * extent];
            for (i, value) in src.iter().enumerate() {
                if *value == 0.0 {
                    continue;
                }
                let w = &basis.data[i * basis.cols..(i + 1) * basis.cols];
                for d in 0..extent {
                    dst[d] += value * w[d];
                }
            }
        }
    }

    kv.append(&k, &v, rows);
    let keys_len = kv.len;
    let window = if sliding { cfg.sliding_window_size } else { 0 };
    let group = cfg.query_heads_per_kv();
    let scale = 1.0 / (dim as f32).sqrt();

    // One output row of one head, over the whole cached history.
    let outputs: Vec<f32> = (0..rows * heads)
        .into_par_iter()
        .map(|flat| {
            let row = flat / heads;
            let head = flat % heads;
            let kv_head = head / group;
            let absolute = offset + row;
            let keys = &kv.keys[kv_head];
            let values = &kv.values[kv_head];
            let q_row = &q[(row * heads + head) * dim..(row * heads + head + 1) * dim];
            let profile =
                &profiles[(row * heads + head) * extent..(row * heads + head + 1) * extent];
            let sink = sink_lin[row * heads + head];
            let mut scores = vec![f32::NEG_INFINITY; keys_len + 1];
            for index in 0..keys_len {
                if index > absolute {
                    continue;
                }
                let distance = absolute - index;
                if window != 0 && distance >= window {
                    continue;
                }
                let mut dot = 0.0f32;
                let key = &keys[index * dim..(index + 1) * dim];
                for d in 0..dim {
                    dot += q_row[d] * key[d];
                }
                let bias = if distance >= extent {
                    0.0
                } else {
                    profile[distance]
                };
                scores[index] = dot * scale + bias;
            }
            scores[keys_len] = sink;
            softmax_in_place(&mut scores);
            let mut out = vec![0.0f32; dim];
            for index in 0..keys_len {
                let p = scores[index];
                if p == 0.0 {
                    continue;
                }
                let value = &values[index * dim..(index + 1) * dim];
                for d in 0..dim {
                    out[d] += p * value[d];
                }
            }
            out
        })
        .flatten()
        .collect();

    // Gated head concatenation, then the output projection.
    let width = heads * dim;
    let mut gated = vec![0.0f32; rows * width];
    for row in 0..rows {
        for i in 0..width {
            let gate = sigmoid(gate_lin[row * width + i]);
            gated[row * width + i] = outputs[row * width + i] * gate;
        }
    }
    Ok(weights.out.matmul_nt(&gated, rows))
}

//! The routed mixture of experts: sigmoid routing with a bias, a gated/up projection, an activation and
//! the down projection, over expert weights decoded on demand.
//!
//! Expert matrices are stored quantised (NVFP4 or MXFP8). They are decoded per expert into `f32`, kept
//! in a bounded cache and multiplied with the model's own quantised activations, which is what the
//! checkpoint was trained with.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::inkling::config::TextConfig;
use crate::inkling::model::expect_shape;
use crate::inkling::profile::{self, Stage};
use crate::ops::{matmul_nt_bf16, sigmoid, Mat};
use crate::quant;
use crate::quant::{decode_mxfp8_bf16, decode_nvfp4_bf16, quantize_activations, ExpertFormat};
use crate::weights::{Checkpoint, ExpertKey, ExpertProjection, SharedExpertCache};
use std::sync::atomic::{AtomicU8, Ordering};

/// `expert_decode` indices: the fused product, the decoded `bf16` cache (the default), and decoding on every
/// use.
const FUSED: u8 = 0;
const CACHED: u8 = 1;
const DIRECT: u8 = 2;

/// Which `expert_decode` implementation is active.
///
/// The default is the decoded `bf16` cache: measured against the fused product on this machine, the cache
/// hits often enough that its larger reads beat the fused path's per-element decode (2.8-3.1 tok/s against
/// 1.7; see done-3.md). `fused` is selectable and keeps no decoded matrix at all.
static EXPERT_DECODE_IMPL: AtomicU8 = AtomicU8::new(CACHED);

/// The names of the available `expert_decode` implementations, in registry order.
///
/// * `fused`: the stored 4- or 8-bit weights are decoded one row at a time inside the product, into a
///   per-thread `bf16` buffer. Nothing decoded is kept, so the working set is the checkpoint's own expert
///   bytes (~14 GB) and the host page cache holds them; the results are identical to `direct`.
/// * `cached` (default): decoded `bf16` matrices in a bounded LRU.
/// * `direct`: decode a whole matrix on every use, no cache.
pub const EXPERT_DECODE_IMPLEMENTATIONS: [&str; 3] = ["fused", "cached", "direct"];

/// The name of the active `expert_decode` implementation.
pub fn expert_decode_implementation() -> &'static str {
    EXPERT_DECODE_IMPLEMENTATIONS[usize::from(EXPERT_DECODE_IMPL.load(Ordering::Relaxed).min(2))]
}

/// Select the `expert_decode` implementation by name. Returns false for an unknown name.
pub fn set_expert_decode_implementation(name: &str) -> bool {
    match EXPERT_DECODE_IMPLEMENTATIONS
        .iter()
        .position(|known| *known == name)
    {
        Some(index) => {
            EXPERT_DECODE_IMPL.store(index as u8, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

/// The routed experts' output for one layer visit.
#[derive(Debug, Clone)]
pub struct MoeOutput {
    /// The weighted sum of the experts, `rows x hidden`.
    pub values: Vec<f32>,
    /// Per position, the routed experts with their normalised routing weights, strongest first.
    pub routed: Vec<Vec<(u16, f32)>>,
}

/// The names of one expert projection's stored code and scale tensors.
#[derive(Debug, Clone)]
pub struct TensorPair {
    /// The packed codes (or `e4m3` values).
    pub codes: String,
    /// The block scales.
    pub scales: String,
}

/// The weights and routing constants of one layer's experts.
#[derive(Debug)]
pub struct MoeWeights {
    /// Routing matrix, `[experts, hidden]`.
    pub router: Mat,
    /// Routing bias, `[experts]`.
    pub gate_bias: Option<Vec<f32>>,
    /// The fused gate/up projection.
    pub gate_up: TensorPair,
    /// The down projection.
    pub down: TensorPair,
    /// Storage and activation format of this layer's experts.
    pub format: ExpertFormat,
    /// Per-expert outer scale of the gate/up projection.
    pub gate_up_outer: Vec<f32>,
    /// Per-expert outer scale of the down projection.
    pub down_outer: Vec<f32>,
    /// Width of the residual stream.
    pub hidden: usize,
    /// Width of one expert's hidden layer.
    pub intermediate: usize,
    /// Experts each token is routed to.
    pub top_k: usize,
    /// Scale applied to the normalised routing probabilities.
    pub route_scale: f32,
    /// Soft cap of the gate branch.
    pub gate_cap: f32,
    /// Soft cap of the up branch.
    pub up_cap: f32,
}

/// Read the per-expert outer scale of an `NVFP4` projection (`amax / denominator`).
fn load_outer(checkpoint: &Checkpoint, prefix: &str, experts: usize) -> Result<Vec<f32>> {
    let amax = checkpoint
        .decode(&format!("{prefix}_amax"))
        .with_context(|| format!("reading {prefix}_amax"))?;
    let denominator = checkpoint
        .decode(&format!("{prefix}_outer_scale_denominator"))
        .with_context(|| format!("reading {prefix}_outer_scale_denominator"))?;
    let Some(scale) = denominator.first().copied() else {
        bail!("{prefix}_outer_scale_denominator is empty");
    };
    if amax.len() != experts {
        bail!(
            "{prefix}_amax has {} entries, expected {experts}",
            amax.len()
        );
    }
    if scale == 0.0 {
        bail!("{prefix}_outer_scale_denominator is zero");
    }
    Ok(amax.iter().map(|value| value / scale).collect())
}

impl MoeWeights {
    /// Load one layer's experts from the checkpoint.
    pub fn load(
        checkpoint: &Checkpoint,
        text: &TextConfig,
        layer: usize,
        format: ExpertFormat,
    ) -> Result<Self> {
        let prefix = format!("model.llm.layers.{layer}.mlp");
        let experts = text.n_routed_experts;
        let hidden = text.hidden_size;
        let intermediate = text.intermediate_size;
        expect_shape(
            checkpoint,
            &format!("{prefix}.gate.weight"),
            &[experts, hidden],
        )?;
        let router = checkpoint.decode(&format!("{prefix}.gate.weight"))?;
        let gate_bias = if checkpoint.contains(&format!("{prefix}.gate.bias")) {
            let name = format!("{prefix}.gate.bias");
            expect_shape(checkpoint, &name, &[experts])?;
            Some(checkpoint.decode(&name)?)
        } else {
            None
        };
        let gate_up = TensorPair {
            codes: format!("{prefix}.experts.w13_weight"),
            scales: format!("{prefix}.experts.w13_weight_scale"),
        };
        let down = TensorPair {
            codes: format!("{prefix}.experts.w2_weight"),
            scales: format!("{prefix}.experts.w2_weight_scale"),
        };
        // The stored shapes are the *packed* shapes: two 4-bit values per byte for NVFP4, one byte per
        // e4m3 value for MXFP8, and one block scale per `format.block()` input columns.
        let pack = if format == ExpertFormat::NvFp4 { 2 } else { 1 };
        let block = format.block();
        expect_shape(
            checkpoint,
            &gate_up.codes,
            &[experts, 2 * intermediate, hidden / pack],
        )?;
        expect_shape(
            checkpoint,
            &gate_up.scales,
            &[experts, 2 * intermediate, hidden / block],
        )?;
        expect_shape(
            checkpoint,
            &down.codes,
            &[experts, hidden, intermediate / pack],
        )?;
        expect_shape(
            checkpoint,
            &down.scales,
            &[experts, hidden, intermediate / block],
        )?;
        let gate_up_outer = if format == ExpertFormat::NvFp4 {
            load_outer(checkpoint, &format!("{prefix}.experts.w13_weight"), experts)?
        } else {
            vec![1.0; experts]
        };
        let down_outer = if format == ExpertFormat::NvFp4 {
            load_outer(checkpoint, &format!("{prefix}.experts.w2_weight"), experts)?
        } else {
            vec![1.0; experts]
        };
        Ok(Self {
            router: Mat::new(experts, hidden, router),
            gate_bias,
            gate_up,
            down,
            format,
            gate_up_outer,
            down_outer,
            hidden,
            intermediate,
            top_k: text.num_experts_per_tok,
            route_scale: text.route_scale,
            gate_cap: text.mlp_gate_softcap,
            up_cap: text.mlp_up_softcap,
        })
    }

    /// Decode one expert matrix to `bf16` bit patterns, `[rows, cols]` row major, without the
    /// per-expert outer scale: that scale is applied to the product, as the reference does, and keeps the
    /// stored matrix exactly representable in `bf16`.
    fn decode(
        &self,
        checkpoint: &Checkpoint,
        pair: &TensorPair,
        _projection: ExpertProjection,
        expert: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<u16>> {
        let codes_meta = checkpoint
            .meta(&pair.codes)
            .with_context(|| format!("looking up {}", pair.codes))?;
        let scales_meta = checkpoint
            .meta(&pair.scales)
            .with_context(|| format!("looking up {}", pair.scales))?;
        let experts = self.gate_up_outer.len();
        if codes_meta.shape.first() != Some(&experts) || scales_meta.shape.first() != Some(&experts)
        {
            bail!(
                "{} and {} do not hold {experts} experts",
                pair.codes,
                pair.scales
            );
        }
        let code_stride = if self.format == ExpertFormat::NvFp4 {
            rows * cols / 2
        } else {
            rows * cols
        };
        let scale_stride = rows * (cols / self.format.block());
        let codes = checkpoint.bytes(&pair.codes)?;
        let scales = checkpoint.bytes(&pair.scales)?;
        let start = expert * code_stride;
        let scale_start = expert * scale_stride;
        if start + code_stride > codes.len() || scale_start + scale_stride > scales.len() {
            bail!(
                "expert {expert} of {} is past the end of its tensor",
                pair.codes
            );
        }
        match self.format {
            ExpertFormat::NvFp4 => decode_nvfp4_bf16(
                &codes[start..start + code_stride],
                &scales[scale_start..scale_start + scale_stride],
                rows,
                cols,
            ),
            ExpertFormat::MxFp8 => decode_mxfp8_bf16(
                &codes[start..start + code_stride],
                &scales[scale_start..scale_start + scale_stride],
                rows,
                cols,
            ),
        }
        .with_context(|| format!("decoding expert {expert} of {}", pair.codes))
    }

    /// One expert matrix's stored bytes: `(codes, scales)`, sliced for that expert.
    #[allow(clippy::too_many_arguments)]
    fn slices<'a>(
        &self,
        checkpoint: &'a Checkpoint,
        pair: &TensorPair,
        expert: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(&'a [u8], &'a [u8])> {
        let code_stride = if self.format == ExpertFormat::NvFp4 {
            rows * cols / 2
        } else {
            rows * cols
        };
        let scale_stride = rows * (cols / self.format.block());
        let codes = checkpoint.bytes(&pair.codes)?;
        let scales = checkpoint.bytes(&pair.scales)?;
        let start = expert * code_stride;
        let scale_start = expert * scale_stride;
        if start + code_stride > codes.len() || scale_start + scale_stride > scales.len() {
            bail!(
                "expert {expert} of {} is past the end of its tensor",
                pair.codes
            );
        }
        Ok((
            &codes[start..start + code_stride],
            &scales[scale_start..scale_start + scale_stride],
        ))
    }

    /// One expert projection's product through the active `expert_decode` implementation.
    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        checkpoint: &Checkpoint,
        cache: &SharedExpertCache,
        layer: usize,
        projection: ExpertProjection,
        expert: usize,
        x: &[f32],
        rows: usize,
        out: usize,
        inner: usize,
    ) -> Result<Vec<f32>> {
        match EXPERT_DECODE_IMPL.load(Ordering::Relaxed) {
            FUSED => {
                // Fused: expand one stored row at a time inside the product.
                let pair = match projection {
                    ExpertProjection::GateUp => &self.gate_up,
                    ExpertProjection::Down => &self.down,
                };
                let (codes, scales) = self.slices(checkpoint, pair, expert, out, inner)?;
                let format = self.format;
                let code_pack = if format == ExpertFormat::NvFp4 { 2 } else { 1 };
                let block = format.block();
                let codes_per_row = inner / code_pack;
                let scales_per_row = inner / block;
                Ok(crate::ops::matmul_nt_expanded(
                    x,
                    rows,
                    inner,
                    out,
                    |row, buffer| {
                        quant::decode_row_bf16(
                            format,
                            &codes[row * codes_per_row..(row + 1) * codes_per_row],
                            &scales[row * scales_per_row..(row + 1) * scales_per_row],
                            inner,
                            buffer,
                        );
                    },
                ))
            }
            _ => {
                let matrix =
                    self.matrix(checkpoint, cache, layer, projection, expert, out, inner)?;
                Ok(matmul_nt_bf16(x, rows, inner, &matrix, out))
            }
        }
    }

    /// Look a decoded matrix up, or decode and cache it.
    #[allow(clippy::too_many_arguments)]
    fn matrix(
        &self,
        checkpoint: &Checkpoint,
        cache: &SharedExpertCache,
        layer: usize,
        projection: ExpertProjection,
        expert: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Arc<Vec<u16>>> {
        let key = ExpertKey {
            layer: layer as u16,
            projection,
            expert: expert as u16,
        };
        // `direct` decodes on every use and keeps nothing; `fused` never reaches here.
        let direct = EXPERT_DECODE_IMPL.load(Ordering::Relaxed) == DIRECT;
        if !direct {
            if let Some(data) = cache.lock().get(key) {
                return Ok(data);
            }
        }
        let pair = match projection {
            ExpertProjection::GateUp => &self.gate_up,
            ExpertProjection::Down => &self.down,
        };
        let started = std::time::Instant::now();
        let decoded = self.decode(checkpoint, pair, projection, expert, rows, cols)?;
        profile::add(Stage::Decode, started);
        let decoded = Arc::new(decoded);
        if direct {
            return Ok(decoded);
        }
        Ok(cache.lock().insert(key, decoded))
    }

    /// Run the routed experts on `rows` rows of `x`.
    ///
    /// `ablated` lists experts the router may not pick at this visit (an `AblateExpert` intervention).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        checkpoint: &Checkpoint,
        cache: &SharedExpertCache,
        layer: usize,
        x: &[f32],
        rows: usize,
        ablated: &[u16],
    ) -> Result<MoeOutput> {
        self.run(checkpoint, cache, layer, x, rows, ablated)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        checkpoint: &Checkpoint,
        cache: &SharedExpertCache,
        layer: usize,
        x: &[f32],
        rows: usize,
        ablated: &[u16],
    ) -> Result<MoeOutput> {
        let hidden = self.hidden;
        if x.len() != rows * hidden {
            bail!("expert input does not have {rows} rows of width {hidden}");
        }
        let mut scores = self.router.matmul_nt(x, rows);
        for score in scores.iter_mut() {
            *score = sigmoid(*score);
        }
        let experts = self.router.rows;
        let mut out = vec![0.0f32; rows * hidden];
        let mut routed: Vec<Vec<(u16, f32)>> = Vec::with_capacity(rows);
        // Group the selected experts' rows so each expert's matrix is read once.
        let mut groups: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        for row in 0..rows {
            let mut ranking: Vec<(f32, usize)> = (0..experts)
                .filter(|e| !ablated.contains(&(*e as u16)))
                .map(|e| {
                    let bias = self
                        .gate_bias
                        .as_ref()
                        .map_or(0.0, |bias| bias.get(e).copied().unwrap_or(0.0));
                    (scores[row * experts + e] + bias, e)
                })
                .collect();
            ranking.sort_by(|a, b| b.0.total_cmp(&a.0));
            let chosen = &ranking[..self.top_k.min(ranking.len())];
            let sum: f32 = chosen
                .iter()
                .map(|(_, e)| scores[row * experts + e])
                .sum::<f32>();
            let normaliser = if sum != 0.0 { sum } else { 1.0 };
            let mut hits = Vec::with_capacity(chosen.len());
            for (_, expert) in chosen {
                let probability = scores[row * experts + expert] / normaliser * self.route_scale;
                groups.entry(*expert).or_default().push((row, probability));
                hits.push((*expert as u16, probability));
            }
            routed.push(hits);
        }
        let mut experts_seen: Vec<usize> = groups.keys().copied().collect();
        experts_seen.sort_unstable();
        let contrib = |expert: usize| -> Result<Vec<(usize, Vec<f32>)>> {
            self.expert_output(
                checkpoint,
                cache,
                layer,
                expert,
                &groups[&expert],
                x,
                hidden,
            )
        };
        // The experts are independent, but each product already runs across every thread; running them
        // in parallel as well measured slower (nested teams fight over the same cores), so they run in
        // order and the threads are used inside each product.
        let mut contributions: Vec<(usize, Vec<f32>)> = Vec::new();
        for expert in experts_seen {
            contributions.extend(contrib(expert)?);
        }
        for (token, values) in contributions {
            let dst = &mut out[token * hidden..(token + 1) * hidden];
            for i in 0..hidden {
                dst[i] += values[i];
            }
        }
        Ok(MoeOutput {
            values: out,
            routed,
        })
    }

    /// One expert's weighted contribution for the rows assigned to it: `(token, contribution)`.
    #[allow(clippy::too_many_arguments)]
    fn expert_output(
        &self,
        checkpoint: &Checkpoint,
        cache: &SharedExpertCache,
        layer: usize,
        expert: usize,
        assigned: &[(usize, f32)],
        x: &[f32],
        hidden: usize,
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        let count = assigned.len();
        let mut gathered = Vec::with_capacity(count * hidden);
        for (row, _) in assigned {
            gathered.extend_from_slice(&x[row * hidden..(row + 1) * hidden]);
        }
        let (quantised, outer) = quantize_activations(&gathered, count, hidden, self.format);
        let mut pairs = self.project(
            checkpoint,
            cache,
            layer,
            ExpertProjection::GateUp,
            expert,
            &quantised,
            count,
            2 * self.intermediate,
            hidden,
        )?;
        let gate_outer = self.gate_up_outer[expert];
        for (row, _) in assigned.iter().enumerate() {
            let scale = outer[row] * gate_outer;
            for value in &mut pairs[row * 2 * self.intermediate..(row + 1) * 2 * self.intermediate]
            {
                *value *= scale;
            }
        }
        // The gate and up branches are interleaved along the projection's output axis.
        let mut activated = vec![0.0f32; count * self.intermediate];
        for row in 0..count {
            for i in 0..self.intermediate {
                let gate = pairs[row * 2 * self.intermediate + 2 * i];
                let up = pairs[row * 2 * self.intermediate + 2 * i + 1];
                activated[row * self.intermediate + i] = self.gate_cap
                    * (gate / self.gate_cap).tanh()
                    * sigmoid(gate)
                    * (self.up_cap * (up / self.up_cap).tanh());
            }
        }
        let (quantised_mid, outer_mid) =
            quantize_activations(&activated, count, self.intermediate, self.format);
        let mut projected = self.project(
            checkpoint,
            cache,
            layer,
            ExpertProjection::Down,
            expert,
            &quantised_mid,
            count,
            hidden,
            self.intermediate,
        )?;
        let down_outer = self.down_outer[expert];
        let mut out = Vec::with_capacity(count);
        for (row, (token, probability)) in assigned.iter().enumerate() {
            let scale = outer_mid[row] * down_outer * probability;
            let mut values = projected[row * hidden..(row + 1) * hidden].to_vec();
            for value in values.iter_mut() {
                *value *= scale;
            }
            out.push((*token, values));
        }
        let _ = &mut projected;
        Ok(out)
    }
}

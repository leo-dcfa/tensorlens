//! One layer's weights and one layer visit's forward pass.
//!
//! A visit reads its attention input from the residual stream's block list, runs four short
//! convolutions (keys, values, attention output, expert output), relative attention with a sink,
//! the routed experts, and on looped passes blends a loop message into each sublayer input.

use anyhow::{bail, Context, Result};

use crate::inkling::attention::{attention, AttentionWeights};
use crate::inkling::attn_res;
use crate::inkling::config::TextConfig;
use crate::inkling::interventions::VisitIntervention;
use crate::inkling::loop_messages::{message_stream, Controller};
use crate::inkling::moe::MoeWeights;
use crate::inkling::profile::{self, Stage};
use crate::inkling::sconv::{convolve, ConvWeights};
use crate::inkling::state::VisitState;
use crate::ops::{rms_norm, Mat};
use crate::quant::ExpertFormat;
use crate::weights::{Checkpoint, SharedExpertCache};

/// One visit's four oracle-comparable sublayer outputs, per position, in `f32`.
///
/// These are the values the traced oracle dumps (`capital.sub.*.npy`), kept only when a caller asks for
/// them: they are not needed to run the model.
#[derive(Debug, Clone)]
pub struct VisitSublayers {
    /// The attention sublayer's output, before the attention short convolution.
    pub attn: Vec<f32>,
    /// The residual stream after the attention short convolution and the residual join.
    pub resid_mid: Vec<f32>,
    /// The normalised input handed to the routed experts.
    pub mlp_in: Vec<f32>,
    /// The routed experts' output, before the expert short convolution.
    pub mlp: Vec<f32>,
}

/// Everything a traced visit produced, per position.
#[derive(Debug, Clone)]
pub struct VisitRecord {
    /// L2 norm of the residual stream entering the visit (after any `ResidPre` change).
    pub resid_norm: Vec<f32>,
    /// L2 norm of the attention sublayer's contribution to the stream.
    pub attn_norm: Vec<f32>,
    /// L2 norm of the expert sublayer's contribution to the stream.
    pub mlp_norm: Vec<f32>,
    /// The stream entering the visit, `positions x hidden`.
    pub resid_pre: Vec<f32>,
    /// The attention contribution that was added, `positions x hidden`.
    pub attn_out: Vec<f32>,
    /// The expert contribution that was added, `positions x hidden`.
    pub mlp_out: Vec<f32>,
    /// Per position, the routed experts with their normalised weights, strongest first.
    pub experts: Vec<Vec<(u16, f32)>>,
    /// Per position, whether an intervention changed something in this visit.
    pub intervened: Vec<bool>,
    /// How many closed AttnRes blocks the expert read saw at this visit (including the block this visit
    /// closes, if it is a boundary). A diagnostic for the tests and for anyone checking the block list.
    pub closed_blocks: usize,
    /// The oracle-comparable sublayers, when asked for.
    pub sublayers: Option<VisitSublayers>,
}

/// What one visit returns.
#[derive(Debug, Clone)]
pub struct LayerOutput {
    /// The residual stream leaving the visit.
    pub x: Vec<f32>,
    /// The trace, when the caller asked for one.
    pub record: Option<VisitRecord>,
}

/// What a caller wants from one visit.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LayerPlan<'a> {
    /// The changes to apply at this visit.
    pub intervention: Option<&'a VisitIntervention>,
    /// Record norms, sites and routing.
    pub record: bool,
    /// Additionally record the four oracle-comparable sublayer outputs.
    pub record_sublayers: bool,
}

/// The weights of one layer, all decoded to `f32` except the routed experts.
#[derive(Debug)]
pub struct LayerWeights {
    /// The layer index.
    pub index: usize,
    /// Whether the layer attends over a sliding window only.
    pub is_local: bool,
    /// Whether the layer closes an AttnRes block.
    pub is_boundary: bool,
    /// The query, key and value input norms (one shared norm on a local layer).
    pub qkv_norm: [Vec<f32>; 3],
    /// The expert input norm.
    pub ffn_norm: Vec<f32>,
    /// The attention projections and constants.
    pub attention: AttentionWeights,
    /// The key short convolution.
    pub k_conv: ConvWeights,
    /// The value short convolution.
    pub v_conv: ConvWeights,
    /// The attention output short convolution.
    pub attn_conv: ConvWeights,
    /// The expert output short convolution.
    pub mlp_conv: ConvWeights,
    /// The routed experts.
    pub moe: MoeWeights,
    /// Loop-message controllers, present only on core layers.
    pub controllers: Option<[Controller; 4]>,
    /// The AttnRes query that reads this visit's attention input.
    pub attn_query: Option<(usize, Vec<f32>)>,
    /// The AttnRes query that reads this visit's expert input.
    pub mlp_query: Vec<f32>,
}

fn tensor(checkpoint: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    checkpoint
        .decode(name)
        .with_context(|| format!("reading {name}"))
}

fn mat(checkpoint: &Checkpoint, name: &str, rows: usize, cols: usize) -> Result<Mat> {
    let data = tensor(checkpoint, name)?;
    if data.len() != rows * cols {
        bail!(
            "{name} has {} values, expected {rows} by {cols}",
            data.len()
        );
    }
    Ok(Mat::new(rows, cols, data))
}

/// Load a depthwise convolution stored as `[dim, 1, taps]`.
fn load_static_conv(
    checkpoint: &Checkpoint,
    name: &str,
    taps: usize,
    dim: usize,
) -> Result<ConvWeights> {
    let raw = tensor(checkpoint, name)?;
    if raw.len() != dim * taps {
        bail!(
            "{name} has {} values, expected {dim} channels of {taps} taps",
            raw.len()
        );
    }
    let mut weight = vec![0.0f32; taps * dim];
    for channel in 0..dim {
        for tap in 0..taps {
            weight[tap * dim + channel] = raw[channel * taps + tap];
        }
    }
    Ok(ConvWeights::static_only(taps, dim, weight))
}

/// Load a dynamic (per-token offset) convolution stored as `[taps, dim]` plus a projection.
fn load_dynamic_conv(
    checkpoint: &Checkpoint,
    static_name: &str,
    projection_name: &str,
    taps: usize,
    dim: usize,
    heads: usize,
    input: usize,
) -> Result<ConvWeights> {
    let weight = tensor(checkpoint, static_name)?;
    if weight.len() != taps * dim {
        bail!(
            "{static_name} has {} values, expected {taps} taps of {dim}",
            weight.len()
        );
    }
    let projection = mat(checkpoint, projection_name, heads * taps, input)?;
    Ok(ConvWeights {
        taps,
        dim,
        weight,
        dynamic: Some(projection),
        heads,
    })
}

fn load_controller(
    checkpoint: &Checkpoint,
    prefix: &str,
    rank: usize,
    dim: usize,
) -> Result<Controller> {
    Ok(Controller {
        down: mat(checkpoint, &format!("{prefix}.down_weight"), rank, 2 * dim)?,
        forget: mat(checkpoint, &format!("{prefix}.forget_weight"), dim, rank)?,
        gain: mat(checkpoint, &format!("{prefix}.gain_weight"), dim, rank)?,
    })
}

impl LayerWeights {
    /// Load one layer's weights from the checkpoint.
    pub fn load(
        checkpoint: &Checkpoint,
        cfg: &TextConfig,
        layer: usize,
        format: ExpertFormat,
    ) -> Result<Self> {
        let prefix = format!("model.llm.layers.{layer}");
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let dim = cfg.head_dim;
        let d_rel = cfg.d_rel;
        let is_local = cfg.is_local(layer);
        let taps = cfg.sconv_kernel_size;
        let query_width = heads * dim;
        let kv_width = kv_heads * dim;

        let qkv_norm = if is_local {
            let norm = tensor(checkpoint, &format!("{prefix}.attn_norm.weight"))?;
            [norm.clone(), norm.clone(), norm]
        } else {
            [
                tensor(checkpoint, &format!("{prefix}.q_input_norm.weight"))?,
                tensor(checkpoint, &format!("{prefix}.k_input_norm.weight"))?,
                tensor(checkpoint, &format!("{prefix}.v_input_norm.weight"))?,
            ]
        };
        for (i, norm) in qkv_norm.iter().enumerate() {
            if norm.len() != hidden {
                bail!("layer {layer}'s input norm {i} is not {hidden} wide");
            }
        }
        let ffn_norm = tensor(checkpoint, &format!("{prefix}.mlp_norm.weight"))?;
        if ffn_norm.len() != hidden {
            bail!(
                "layer {layer}'s expert norm is {} wide, expected {hidden}",
                ffn_norm.len()
            );
        }
        let q_scale = tensor(checkpoint, &format!("{prefix}.attn.q_l2_clip.scale"))?;
        if q_scale.len() != query_width {
            bail!(
                "layer {layer}'s query clip scale has {} values, expected {heads} heads of {dim}",
                q_scale.len()
            );
        }
        let r_scale = tensor(checkpoint, &format!("{prefix}.attn.rel_l2_clip.scale"))?;
        if r_scale.len() != heads * d_rel {
            bail!(
                "layer {layer}'s relative clip scale has {} values, expected {heads} heads of {d_rel}",
                r_scale.len()
            );
        }
        let attention = AttentionWeights {
            wq: mat(
                checkpoint,
                &format!("{prefix}.attn.wq_du.weight"),
                query_width,
                hidden,
            )?,
            wk: mat(
                checkpoint,
                &format!("{prefix}.attn.wk_dv.weight"),
                kv_width,
                hidden,
            )?,
            wv: mat(
                checkpoint,
                &format!("{prefix}.attn.wv_dv.weight"),
                kv_width,
                hidden,
            )?,
            wr: mat(
                checkpoint,
                &format!("{prefix}.attn.wr_du.weight"),
                heads * d_rel,
                hidden,
            )?,
            sink: mat(
                checkpoint,
                &format!("{prefix}.attn.attn_sink_proj.weight"),
                heads,
                hidden,
            )?,
            gate: mat(
                checkpoint,
                &format!("{prefix}.attn.gate_attn.weight"),
                query_width,
                hidden,
            )?,
            out: mat(
                checkpoint,
                &format!("{prefix}.attn.wo_ud.weight"),
                hidden,
                query_width,
            )?,
            q_scale,
            r_scale,
            rel_basis: mat(
                checkpoint,
                &format!("{prefix}.attn.rel_logits_proj.proj"),
                d_rel,
                cfg.rel_extent,
            )?,
            is_local,
        };
        let (k_conv, v_conv) = if is_local {
            (
                load_static_conv(
                    checkpoint,
                    &format!("{prefix}.attn.k_sconv.weight"),
                    taps,
                    kv_width,
                )?,
                load_static_conv(
                    checkpoint,
                    &format!("{prefix}.attn.v_sconv.weight"),
                    taps,
                    kv_width,
                )?,
            )
        } else {
            (
                load_dynamic_conv(
                    checkpoint,
                    &format!("{prefix}.attn.k_sconv.static_w"),
                    &format!("{prefix}.attn.k_sconv.weight_proj"),
                    taps,
                    kv_width,
                    kv_heads,
                    hidden,
                )?,
                load_dynamic_conv(
                    checkpoint,
                    &format!("{prefix}.attn.v_sconv.static_w"),
                    &format!("{prefix}.attn.v_sconv.weight_proj"),
                    taps,
                    kv_width,
                    kv_heads,
                    hidden,
                )?,
            )
        };
        let attn_conv = load_static_conv(
            checkpoint,
            &format!("{prefix}.attn_sconv.weight"),
            taps,
            hidden,
        )?;
        let mlp_conv = load_static_conv(
            checkpoint,
            &format!("{prefix}.mlp_sconv.weight"),
            taps,
            hidden,
        )?;
        let controllers = if checkpoint.contains(&format!("{prefix}.controllers.attn.down_weight"))
        {
            let rank = cfg.loop_config.gate_rank;
            let stream = |name: &str| {
                load_controller(
                    checkpoint,
                    &format!("{prefix}.controllers.{name}"),
                    rank,
                    hidden,
                )
            };
            Some([stream("attn")?, stream("k")?, stream("v")?, stream("mlp")?])
        } else {
            None
        };
        let attn_query = if layer == 0 {
            None
        } else {
            let name = format!("model.llm.attn_res.attn_queries.{}", layer - 1);
            let meta = checkpoint
                .meta(&name)
                .with_context(|| format!("looking up {name}"))?;
            let count = if meta.shape.len() > 1 {
                meta.shape[0]
            } else {
                1
            };
            let data = tensor(checkpoint, &name)?;
            if data.len() != count * hidden {
                bail!("{name} is not {count} queries of width {hidden}");
            }
            Some((count, data))
        };
        let mlp_query = tensor(
            checkpoint,
            &format!("model.llm.attn_res.mlp_queries.{layer}"),
        )?;
        if mlp_query.len() != hidden {
            bail!("layer {layer}'s expert-input query is not {hidden} wide");
        }
        Ok(Self {
            index: layer,
            is_local,
            is_boundary: cfg.is_boundary(layer),
            qkv_norm,
            ffn_norm,
            attention,
            k_conv,
            v_conv,
            attn_conv,
            mlp_conv,
            moe: MoeWeights::load(checkpoint, cfg, layer, format)?,
            controllers,
            attn_query,
            mlp_query,
        })
    }

    /// Run one visit of this layer on `rows` new rows of the residual stream.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        cfg: &TextConfig,
        checkpoint: &Checkpoint,
        cache: &SharedExpertCache,
        state: &mut VisitState,
        x: &[f32],
        closed: &mut Vec<Vec<f32>>,
        message: Option<&[f32]>,
        rows: usize,
        offset: usize,
        plan: LayerPlan<'_>,
    ) -> Result<LayerOutput> {
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        if x.len() != rows * hidden {
            bail!(
                "layer {}'s input does not have {rows} rows of width {hidden}",
                self.index
            );
        }
        let started = std::time::Instant::now();
        // The residual stream entering the visit, after any `ResidPre` change.
        let stream = match plan.intervention {
            Some(intervention) if !intervention.resid.is_empty() => {
                let mut stream = x.to_vec();
                intervention.apply_resid(&mut stream, rows, hidden);
                stream
            }
            _ => x.to_vec(),
        };
        let touched = plan
            .intervention
            .map(|intervention| intervention.touched)
            .unwrap_or(false);
        // The attention input: an AttnRes read, or the stream itself on the first layer.
        let read = match &self.attn_query {
            Some((count, query)) => attn_res::read(
                closed,
                &stream,
                query,
                *count,
                rows,
                hidden,
                eps,
                cfg.attn_res_normalize_values,
            ),
            None => stream.clone(),
        };
        let count = self.attn_query.as_ref().map_or(1, |(count, _)| *count);
        let after_read = started;
        profile::add(Stage::Reads, after_read);
        let started = std::time::Instant::now();
        let stream_slice = |i: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(rows * hidden);
            for row in 0..rows {
                let base = (row * count + i) * hidden;
                out.extend_from_slice(&read[base..base + hidden]);
            }
            out
        };
        let mix = |index: usize, source: Vec<f32>| -> Vec<f32> {
            match (message, &self.controllers) {
                (Some(message), Some(controllers)) => controllers[index].apply(
                    &source,
                    &message_stream(message, rows, hidden, index),
                    rows,
                    hidden,
                    eps,
                ),
                _ => source,
            }
        };
        // A local layer reads one source and normalises all three branches with the same gain.
        let (k_index, v_index) = if self.is_local { (0, 0) } else { (1, 2) };
        let k_norm = &self.qkv_norm[if self.is_local { 0 } else { 1 }];
        let v_norm = &self.qkv_norm[if self.is_local { 0 } else { 2 }];
        let q_in = rms_norm(
            &mix(0, stream_slice(0)),
            rows,
            hidden,
            Some(&self.qkv_norm[0]),
            eps,
        );
        let k_in = rms_norm(
            &mix(1, stream_slice(k_index)),
            rows,
            hidden,
            Some(k_norm),
            eps,
        );
        let v_in = rms_norm(
            &mix(2, stream_slice(v_index)),
            rows,
            hidden,
            Some(v_norm),
            eps,
        );
        let kv = &mut state.kv;
        let [k_tail, v_tail, attn_tail, mlp_tail] = &mut state.conv;
        let attn = attention(
            cfg,
            &self.attention,
            &self.k_conv,
            &self.v_conv,
            kv,
            k_tail,
            v_tail,
            &q_in,
            &k_in,
            &v_in,
            rows,
            offset,
        )?;
        profile::add(Stage::Attention, started);
        let started = std::time::Instant::now();
        let mut attn_out = convolve(&self.attn_conv, attn_tail, &attn, rows, None);
        // The attention step's contribution is `conv(attn)`, and `AttnOut` interventions act on exactly that:
        //
        // * on an ordinary visit the stream stays and `conv(attn)` is added to it, so `attn_out` is the
        //   addition and the visit's stream is `stream + attn_out`;
        // * on a **boundary** visit the stream is closed into the block list and `conv(attn)` *becomes* the
        //   new partial stream. `attn_out` is then that new partial, not a delta: a factor of zero leaves an
        //   empty partial (attention removed), a single dimension can be zeroed, and the block list gets the
        //   incoming stream appended exactly once either way. Never is the old stream left in both places.
        if let Some(intervention) = plan.intervention {
            if !intervention.attn.is_empty() {
                intervention.apply_attn(&mut attn_out, rows, hidden);
            }
        }
        let residual = if self.is_boundary {
            attn_out.clone()
        } else {
            let mut residual = stream.clone();
            for i in 0..rows * hidden {
                residual[i] += attn_out[i];
            }
            residual
        };
        if self.is_boundary {
            // The block that closes here is the stream as it entered the visit; the partial restarts from
            // the attention output above.
            closed.push(stream.clone());
        }
        profile::add(Stage::Convolutions, started);
        let started = std::time::Instant::now();
        // The expert input: an AttnRes read over `closed + residual`, then the expert norm.
        let read = attn_res::read(
            closed,
            &residual,
            &self.mlp_query,
            1,
            rows,
            hidden,
            eps,
            cfg.attn_res_normalize_values,
        );
        let mixed = mix(3, read);
        let ffn_in = rms_norm(&mixed, rows, hidden, Some(&self.ffn_norm), eps);
        profile::add(Stage::Reads, started);
        let started = std::time::Instant::now();
        let ablated = plan
            .intervention
            .map(|intervention| intervention.ablate.as_slice())
            .unwrap_or(&[]);
        let routed = self
            .moe
            .forward(checkpoint, cache, self.index, &ffn_in, rows, ablated)
            .with_context(|| format!("layer {}'s experts", self.index))?;
        profile::add(Stage::Experts, started);
        let started = std::time::Instant::now();
        let mut mlp_delta = convolve(&self.mlp_conv, mlp_tail, &routed.values, rows, None);
        if let Some(intervention) = plan.intervention {
            if !intervention.mlp.is_empty() {
                intervention.apply_mlp(&mut mlp_delta, rows, hidden);
            }
        }
        let mut out = residual.clone();
        for i in 0..rows * hidden {
            out[i] += mlp_delta[i];
        }
        profile::add(Stage::Convolutions, started);
        let record = if plan.record {
            let norm = |values: &[f32]| -> Vec<f32> {
                (0..rows)
                    .map(|row| crate::ops::l2_norm(&values[row * hidden..(row + 1) * hidden]))
                    .collect()
            };
            let sublayers = plan.record_sublayers.then(|| VisitSublayers {
                attn: attn.clone(),
                resid_mid: residual.clone(),
                mlp_in: ffn_in.clone(),
                mlp: routed.values.clone(),
            });
            Some(VisitRecord {
                resid_norm: norm(&stream),
                attn_norm: norm(&attn_out),
                mlp_norm: norm(&mlp_delta),
                resid_pre: stream,
                attn_out,
                mlp_out: mlp_delta,
                experts: routed.routed,
                intervened: vec![touched; rows],
                closed_blocks: closed.len(),
                sublayers,
            })
        } else {
            None
        };
        Ok(LayerOutput { x: out, record })
    }
}

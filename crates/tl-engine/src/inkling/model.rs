//! The whole text model: loading, the visit loop, the AttnRes block list, the loop messages, the final
//! read and the vocabulary head.

use anyhow::{bail, Context, Result};

use crate::inkling::attn_res;
use crate::inkling::config::ModelConfig;
use crate::inkling::interventions::VisitIntervention;
use crate::inkling::layer::{LayerPlan, LayerWeights, VisitRecord};
use crate::inkling::loop_messages;
use crate::inkling::moe::ExpertContribution;
use crate::inkling::profile::{self, Stage};
use crate::inkling::schedule::Schedule;
use crate::inkling::state::RunState;
use crate::ops::{rms_norm, Mat};
use crate::quant::{decode_dense, Format};
use crate::weights::{Checkpoint, ExpertCache, SharedExpertCache};

/// The default budget of the decoded expert cache, in bytes of `f32` weights (24 GiB).
pub const DEFAULT_EXPERT_CACHE_BYTES: usize = 24 * 1024 * 1024 * 1024;

/// The largest budget `TL_EXPERT_CACHE_GIB` may ask for (1 TiB), so a typo cannot unbound the cache.
pub const MAX_EXPERT_CACHE_BYTES: usize = 1024 * 1024 * 1024 * 1024;

/// The result of one forward pass.
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    /// The final normalised hidden state, `rows x hidden`.
    pub hidden: Vec<f32>,
    /// The vocabulary logits, `rows x unpadded_vocab`.
    pub logits: Vec<f32>,
    /// One record per visit, when the caller asked for them.
    pub visits: Vec<VisitRecord>,
}

/// What a caller wants from one forward pass.
#[derive(Debug, Clone, Copy)]
pub struct ForwardPlan<'a> {
    /// The visit schedule to run.
    pub schedule: &'a Schedule,
    /// One compiled intervention per visit, parallel to the schedule (empty means none).
    pub interventions: &'a [Option<VisitIntervention>],
    /// Record per-visit norms, sites and routing.
    pub record: bool,
    /// Also record the four oracle-comparable sublayer outputs.
    pub record_sublayers: bool,
}

impl<'a> ForwardPlan<'a> {
    /// A plan that runs `schedule` with no interventions and no tracing.
    pub fn plain(schedule: &'a Schedule) -> Self {
        Self {
            schedule,
            interventions: &[],
            record: false,
            record_sublayers: false,
        }
    }

    /// The intervention for one visit, if any.
    fn intervention(&self, visit: usize) -> Option<&VisitIntervention> {
        self.interventions
            .get(visit)
            .and_then(|entry| entry.as_ref())
    }
}

/// The loaded text model.
pub struct Model {
    /// The model's dimensions and schedule.
    pub config: ModelConfig,
    checkpoint: Checkpoint,
    layers: Vec<LayerWeights>,
    embed_norm: Vec<f32>,
    final_norm: Vec<f32>,
    unembed: Mat,
    message_queries: Vec<f32>,
    output_query: Vec<f32>,
    visit_order: Vec<usize>,
    experts: SharedExpertCache,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("hidden", &self.config.text.hidden_size)
            .field("layers", &self.layers.len())
            .field("visits", &self.visit_order.len())
            .finish()
    }
}

/// Check that a tensor exists with exactly `shape`, naming it in the error otherwise.
pub(crate) fn expect_shape(checkpoint: &Checkpoint, name: &str, shape: &[usize]) -> Result<()> {
    let meta = checkpoint
        .meta(name)
        .ok_or_else(|| anyhow::anyhow!("the checkpoint has no tensor named {name}"))?;
    if meta.shape != shape {
        bail!("{name} has shape {:?}, expected {shape:?}", meta.shape);
    }
    Ok(())
}

impl Model {
    /// Load the text model from a checkpoint directory.
    ///
    /// The budget of the decoded expert cache comes from `TL_EXPERT_CACHE_GIB` and defaults to 24 GiB.
    pub fn load(directory: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::load_with_cache(directory, None)
    }

    /// Load the text model with an explicit cache budget in bytes (`None`: the environment, else 24 GiB).
    pub fn load_with_cache(
        directory: impl AsRef<std::path::Path>,
        cache_bytes: Option<usize>,
    ) -> Result<Self> {
        let directory = directory.as_ref();
        let config = ModelConfig::load(directory)?;
        let checkpoint = Checkpoint::open(directory)?;
        if let Some(bytes) = cache_bytes {
            return Self::finish_load(
                directory,
                config,
                checkpoint,
                bytes.min(MAX_EXPERT_CACHE_BYTES),
            );
        }
        let budget = match std::env::var("TL_EXPERT_CACHE_GIB") {
            Ok(value) => {
                let gib: f64 = value
                    .parse()
                    .with_context(|| format!("TL_EXPERT_CACHE_GIB={value:?} is not a number"))?;
                // `"inf"` parses as f64 and `usize::MAX` would silently remove the memory bound; NaN
                // casts to 0. Both are refused. The upper clamp keeps a typo from asking for terabytes.
                if !gib.is_finite() || gib <= 0.0 {
                    bail!("TL_EXPERT_CACHE_GIB must be a finite positive number of GiB, got {value:?}");
                }
                let bytes = (gib * 1024.0 * 1024.0 * 1024.0).min(MAX_EXPERT_CACHE_BYTES as f64);
                bytes as usize
            }
            Err(_) => DEFAULT_EXPERT_CACHE_BYTES,
        };
        Self::finish_load(directory, config, checkpoint, budget)
    }

    /// Validate the checkpoint against the config and build the model.
    fn finish_load(
        directory: &std::path::Path,
        config: ModelConfig,
        checkpoint: Checkpoint,
        budget: usize,
    ) -> Result<Self> {
        let _ = directory;
        let text = &config.text;
        let width = text.hidden_size;
        if text.unpadded_vocab_size > text.vocab_size {
            bail!(
                "config says the head keeps {} vocabulary rows but the embedding table has {}",
                text.unpadded_vocab_size,
                text.vocab_size
            );
        }
        expect_shape(
            &checkpoint,
            "model.llm.embed.weight",
            &[text.vocab_size, width],
        )?;
        expect_shape(
            &checkpoint,
            "model.llm.unembed.weight",
            &[text.vocab_size, width],
        )?;
        expect_shape(&checkpoint, "model.llm.embed_norm.weight", &[width])?;
        expect_shape(&checkpoint, "model.llm.norm.weight", &[width])?;
        expect_shape(&checkpoint, "model.llm.attn_res.output_query", &[width])?;
        let embed_norm = checkpoint.decode("model.llm.embed_norm.weight")?;
        let final_norm = checkpoint.decode("model.llm.norm.weight")?;
        // Only the rows the head can emit are decoded; the padded tail is never read.
        let vocab = text.unpadded_vocab_size;
        let unembed_bytes = checkpoint.bytes("model.llm.unembed.weight")?;
        let unembed = decode_dense(
            &unembed_bytes[..vocab * width * Format::Bf16.size()],
            Format::Bf16,
            vocab * width,
        )
        .context("decoding model.llm.unembed.weight")?;
        // The head keeps a bf16 copy for one-row products: the checkpoint stores it in bf16, so the
        // copy is exact and a decoding step reads half the bytes.
        let unembed_bits: Vec<u16> = unembed_bytes[..vocab * width * Format::Bf16.size()]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| u16::from_le_bytes(*chunk))
            .collect();
        let unembed = Mat::with_bf16(vocab, width, unembed, unembed_bits);

        let loop_config = &text.loop_config;
        let core = loop_config.core_end - loop_config.core_start;
        expect_shape(
            &checkpoint,
            "model.llm.middle_cycle_cross_pass_queries",
            &[2 * core, width],
        )?;
        expect_shape(
            &checkpoint,
            "model.llm.middle_cycle_cross_pass_kv_queries",
            &[2 * core, width],
        )?;
        let main = checkpoint.decode("model.llm.middle_cycle_cross_pass_queries")?;
        let kv = checkpoint.decode("model.llm.middle_cycle_cross_pass_kv_queries")?;
        // The four pseudo-queries are the attention and expert queries plus the key and value queries.
        let mut message_queries = vec![0.0f32; core * 4 * width];
        for layer in 0..core {
            for (slot, values, index) in [
                (0usize, &main, 2 * layer),
                (1, &kv, 2 * layer),
                (2, &kv, 2 * layer + 1),
                (3, &main, 2 * layer + 1),
            ] {
                let base = (layer * 4 + slot) * width;
                let src = index * width;
                message_queries[base..base + width].copy_from_slice(&values[src..src + width]);
            }
        }
        let output_query = checkpoint.decode("model.llm.attn_res.output_query")?;
        let layers = (0..text.num_hidden_layers)
            .map(|layer| {
                LayerWeights::load(&checkpoint, text, layer, config.expert_formats[layer])
                    .with_context(|| format!("loading layer {layer}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let visit_order = config.visit_order();
        let experts: SharedExpertCache =
            std::sync::Arc::new(parking_lot::Mutex::new(ExpertCache::new(budget)));
        Ok(Self {
            config,
            checkpoint,
            layers,
            embed_norm,
            final_norm,
            unembed,
            message_queries,
            output_query,
            visit_order,
            experts,
        })
    }

    /// The layer weights, for inspection.
    pub fn layers(&self) -> &[LayerWeights] {
        &self.layers
    }

    /// The checkpoint the model reads its experts from.
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    /// The shared cache of decoded experts.
    pub fn expert_cache(&self) -> &SharedExpertCache {
        &self.experts
    }

    /// The order in which layers run for one token.
    pub fn visit_order(&self) -> &[usize] {
        &self.visit_order
    }

    /// Fresh state for this model's own schedule.
    pub fn new_state(&self) -> RunState {
        self.new_state_for(self.visit_order.len())
    }

    /// Fresh state for a schedule with `visits` visits.
    pub fn new_state_for(&self, visits: usize) -> RunState {
        RunState::new(&self.config.text, visits)
    }

    /// The model's own schedule.
    pub fn schedule(&self) -> Schedule {
        Schedule::model_default(&self.config.text)
    }

    /// The residual-stream width.
    pub fn hidden_size(&self) -> usize {
        self.config.text.hidden_size
    }

    /// One row of the vocabulary unembedding, used to turn a steering token into a direction.
    pub fn unembedding_row(&self, token: u32) -> Result<Vec<f32>> {
        let row = token as usize;
        if row >= self.unembed.rows {
            bail!(
                "token {token} is outside the unembedding table ({} rows)",
                self.unembed.rows
            );
        }
        Ok(self.unembed.data[row * self.unembed.cols..(row + 1) * self.unembed.cols].to_vec())
    }

    /// The final RMS norm applied to the last read.
    pub fn final_norm_weight(&self) -> &[f32] {
        &self.final_norm
    }

    /// The vocabulary size the head keeps.
    pub fn vocabulary(&self) -> usize {
        self.unembed.rows
    }

    /// The decoded vocabulary unembedding, `[vocabulary, hidden]`.
    pub fn unembed(&self) -> &Mat {
        &self.unembed
    }

    /// The RMS normalisation epsilon.
    pub fn rms_norm_eps(&self) -> f32 {
        self.config.text.rms_norm_eps
    }

    /// Apply the final logit soft cap in place.
    pub fn apply_soft_cap(&self, logits: &mut [f32]) {
        let cap = self.config.text.final_logit_softcapping;
        if cap != 0.0 {
            for value in logits.iter_mut() {
                *value = (*value / cap).tanh() * cap;
            }
        }
    }

    /// The budget of the decoded expert cache, in bytes.
    pub fn expert_cache_budget(&self) -> usize {
        self.experts.lock().budget()
    }

    /// How many bytes of decoded expert weights the cache holds.
    pub fn expert_cache_used(&self) -> usize {
        self.experts.lock().used()
    }

    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let width = self.config.text.hidden_size;
        let bytes = self.checkpoint.bytes("model.llm.embed.weight")?;
        let rows = self
            .checkpoint
            .meta("model.llm.embed.weight")
            .map(|meta| meta.shape.first().copied().unwrap_or(0))
            .unwrap_or(0);
        let vocab = rows.min(self.config.text.vocab_size);
        let mut out = Vec::with_capacity(ids.len() * width);
        for id in ids {
            let row = *id as usize;
            if row >= vocab {
                bail!("token id {id} is outside the embedding table");
            }
            let start = row * width * Format::Bf16.size();
            out.extend(decode_dense(
                &bytes[start..start + width * Format::Bf16.size()],
                Format::Bf16,
                width,
            )?);
        }
        Ok(out)
    }

    /// The vocabulary logits for `rows` hidden states, with the final soft cap applied.
    pub fn head(&self, hidden: &[f32], rows: usize) -> Vec<f32> {
        let mut logits = self.unembed.matmul_nt(hidden, rows);
        self.apply_soft_cap(&mut logits);
        logits
    }

    /// Run `ids` through the model, continuing the sequence `state` already holds.
    pub fn forward(
        &self,
        ids: &[u32],
        state: &mut RunState,
        plan: &ForwardPlan<'_>,
    ) -> Result<ForwardOutput> {
        let text = &self.config.text;
        let rows = ids.len();
        if rows == 0 {
            bail!("forward needs at least one token");
        }
        let visits = plan.schedule.len();
        if state.visits.len() != visits {
            bail!(
                "state has {} visits, this schedule runs {visits}",
                state.visits.len()
            );
        }
        let width = text.hidden_size;
        let eps = text.rms_norm_eps;
        let offset = state.len;
        let started = std::time::Instant::now();
        let embedded = self.embed(ids)?;
        let mut x = rms_norm(&embedded, rows, width, Some(&self.embed_norm), eps);
        profile::add(Stage::Other, started);
        let mut closed: Vec<Vec<f32>> = Vec::new();
        let mut records: Vec<VisitRecord> = Vec::new();
        let mut entry: Option<Vec<f32>> = None;
        let mut entry_blocks: Option<Vec<Vec<f32>>> = None;
        let mut messages: Option<Vec<f32>> = None;
        let start = text.loop_config.core_start;
        let end = text.loop_config.core_end;
        for (visit, &layer) in plan.schedule.layers.iter().enumerate() {
            if layer == start {
                if visit == start {
                    entry = Some(x.clone());
                    entry_blocks = Some(closed.clone());
                    messages = None;
                } else {
                    let blocks = entry_blocks
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("the prelude stream was not recorded"))?;
                    let keep = blocks.len() + 1;
                    if keep > closed.len() {
                        bail!("the loop restart at visit {visit} has no blocks to restore");
                    }
                    let prior = closed[keep..].to_vec();
                    messages = Some(loop_messages::build(&prior, &x, rows, width, eps));
                    x = entry
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("the prelude stream was not recorded"))?;
                    closed = blocks;
                }
            }
            let message = match (&messages, layer >= start && layer < end) {
                (Some(bank), true) => {
                    let sources = bank.len() / (rows * width).max(1);
                    let queries = &self.message_queries
                        [(layer - start) * 4 * width..(layer - start + 1) * 4 * width];
                    Some(loop_messages::stock_messages(
                        queries, bank, rows, sources, width,
                    ))
                }
                _ => None,
            };
            let layer_plan = LayerPlan {
                intervention: plan.intervention(visit),
                record: plan.record,
                record_sublayers: plan.record_sublayers,
            };
            let output = self.layers[layer].forward(
                text,
                &self.checkpoint,
                &self.experts,
                &mut state.visits[visit],
                &x,
                &mut closed,
                message.as_deref(),
                rows,
                offset,
                layer_plan,
            )?;
            profile::count_visit(rows);
            x = output.x;
            if let Some(record) = output.record {
                records.push(record);
            }
        }
        // The final read over the closed blocks and the last stream, then the final norm.
        let started = std::time::Instant::now();
        let read = attn_res::read(
            &closed,
            &x,
            &self.output_query,
            1,
            rows,
            width,
            eps,
            text.attn_res_normalize_values,
        );
        let hidden = rms_norm(&read, rows, width, Some(&self.final_norm), eps);
        profile::add(Stage::Reads, started);
        let started = std::time::Instant::now();
        let logits = self.head(&hidden, rows);
        profile::add(Stage::Head, started);
        state.len += rows;
        Ok(ForwardOutput {
            hidden,
            logits,
            visits: records,
        })
    }

    /// Run `ids` with the model's own schedule, no interventions, and optionally record the sublayers.
    pub fn forward_plain(
        &self,
        ids: &[u32],
        state: &mut RunState,
        capture: bool,
    ) -> Result<ForwardOutput> {
        let schedule = self.schedule();
        let plan = ForwardPlan {
            schedule: &schedule,
            interventions: &[],
            record: capture,
            record_sublayers: capture,
        };
        self.forward(ids, state, &plan)
    }
    /// The routed experts' output for `rows` rows of `x`, without a conv or a residual.
    ///
    /// This is the substitution seam a checker uses: give it the reference's expert input and compare the
    /// result with the reference's expert output, one mechanism at a time.
    pub fn experts_output(&self, layer: usize, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let weights = self
            .layers
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} does not exist"))?;
        let output = weights
            .moe
            .forward(&self.checkpoint, &self.experts, layer, x, rows, &[])?;
        Ok(output.values)
    }

    /// The weighted output of every routed expert of one layer, for inspection.
    ///
    /// Each entry is `(token, expert, routing probability, weighted expert output)`.
    pub fn expert_contributions(
        &self,
        layer: usize,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<ExpertContribution>> {
        let weights = self
            .layers
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} does not exist"))?;
        weights
            .moe
            .contributions(&self.checkpoint, &self.experts, layer, x, rows)
    }

    /// The index of the highest logit in the last row of `logits`.
    pub fn argmax_last(logits: &[f32], rows: usize) -> Result<u32> {
        let vocabulary = logits.len() / rows;
        let last = &logits[(rows - 1) * vocabulary..];
        let mut best = (f32::NEG_INFINITY, 0usize);
        for (index, value) in last.iter().enumerate() {
            if *value > best.0 {
                best = (*value, index);
            }
        }
        Ok(best.1 as u32)
    }

    /// Continue a prompt greedily, one token at a time, for at most `max_new` tokens.
    pub fn greedy(&self, prompt: &[u32], max_new: usize, state: &mut RunState) -> Result<Vec<u32>> {
        let mut generated = Vec::with_capacity(max_new);
        if prompt.is_empty() {
            return Ok(generated);
        }
        let mut next = prompt.to_vec();
        for step in 0..=max_new {
            let output = self.forward_plain(&next, state, false)?;
            let token = Self::argmax_last(&output.logits, next.len())?;
            if step == max_new {
                break;
            }
            generated.push(token);
            next = vec![token];
        }
        Ok(generated)
    }
}

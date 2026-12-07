//! `InklingEngine`: the real model behind the [`tl_api::Engine`] trait.
//!
//! One request runs at a time and owns the engine's scratch state (the server queues requests), while the
//! weights and the decoded-expert cache are shared. Requests snapshot the active interventions when they
//! start, so a change made while a request runs affects the next one.

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result as AnyResult};
use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tl_api::{
    ActiveIntervention, Candidate, ChatMessage, Engine, EngineError, ExpertHit, FinishReason,
    GenerateRequest, GenerateSummary, Intervention, KernelSlot, LensEvent, ModelInfo, PassFilter,
    Result, Sampling, Site, TensorInfo, TensorStats, TokenInfo, TokenPhase, VisitInfo, VisitTrace,
};

use crate::chat::ChatRenderer;
use crate::inkling::browser;
use crate::inkling::config::ModelConfig;
use crate::inkling::interventions;
use crate::inkling::lens;
use crate::inkling::model::{ForwardOutput, ForwardPlan, Model};
use crate::inkling::moe::{self, EXPERT_DECODE_IMPLEMENTATIONS};
use crate::inkling::profile;
use crate::inkling::schedule::Schedule;
use crate::ops::{self, MATMUL_IMPLEMENTATIONS};
use crate::tokenizer::TokenizerFile;

/// The largest prompt read in one forward pass. Longer prompts are read in chunks of this many tokens.
pub const PROMPT_CHUNK: usize = 256;

/// The context limit this engine reports and enforces.
pub const MAX_CONTEXT: u32 = 8192;

/// The most token positions whose site activations are kept for `read_activation`.
pub const MAX_STORED_POSITIONS: u32 = 4096;

/// The most bytes of stored site activations (4 GiB).
pub const MAX_STORED_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// How to load the engine.
#[derive(Debug, Clone, Default)]
pub struct EngineOptions {
    /// Budget of the decoded-expert cache, in GiB (`None`: `TL_EXPERT_CACHE_GIB`, else 24).
    pub expert_cache_gib: Option<f64>,
    /// Worker threads for the matrix products (`None`, or an already-initialised pool: unchanged).
    pub threads: Option<usize>,
}

/// The three site activations of one visit, stored as `f16` bit patterns to halve their size.
type StoredSites = [Vec<u16>; 3];

/// What the last request left behind for `read_activation`.
struct LastRequest {
    positions: u32,
    visits: usize,
    width: usize,
    sites: Vec<StoredSites>,
}

/// Request-independent state behind the engine's mutex.
#[derive(Default)]
struct EngineState {
    interventions: Vec<ActiveIntervention>,
    last: Option<LastRequest>,
}

/// The real Inkling 2 Mini engine on the CPU.
pub struct InklingEngine {
    model: Model,
    tokenizer: TokenizerFile,
    chat: ChatRenderer,
    stop_ids: Vec<u32>,
    name: String,
    state: Mutex<EngineState>,
    next_id: AtomicU64,
}

impl std::fmt::Debug for InklingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InklingEngine")
            .field("name", &self.name)
            .field("stop_ids", &self.stop_ids)
            .finish_non_exhaustive()
    }
}

impl InklingEngine {
    /// Load the engine from a checkpoint directory.
    pub fn load(directory: impl AsRef<Path>, options: EngineOptions) -> AnyResult<Self> {
        let directory = directory.as_ref();
        // A private pool keeps the engine's thread choice out of every other rayon user in the process.
        if let Some(threads) = options.threads {
            if threads == 0 {
                bail!("threads must be positive");
            }
            if let Err(error) = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()
            {
                tracing::debug!("keeping the existing rayon pool: {error}");
            }
        }
        let cache_bytes = match options.expert_cache_gib {
            Some(gib) => {
                if !gib.is_finite() || gib <= 0.0 {
                    bail!("expert_cache_gib must be a finite positive number, got {gib}");
                }
                Some(
                    (gib * 1024.0 * 1024.0 * 1024.0)
                        .min(crate::inkling::model::MAX_EXPERT_CACHE_BYTES as f64)
                        as usize,
                )
            }
            None => None,
        };
        let config = ModelConfig::load(directory)?;
        let model = Model::load_with_cache(directory, cache_bytes)?;
        let tokenizer = TokenizerFile::load(directory)?;
        let chat = ChatRenderer::load(directory)?;
        let mut stop_ids = vec![config.eos_token_id];
        // The template's end-of-turn marker is the model's EOS, but a checkpoint may also list the
        // plain end-of-text token; stop on both.
        if let Some(id) = tokenizer.piece_id("<|endoftext|>") {
            stop_ids.push(id);
        }
        if let Some(id) = tokenizer.piece_id("<|content_model_end_sampling|>") {
            stop_ids.push(id);
        }
        stop_ids.sort_unstable();
        stop_ids.dedup();
        let name = directory
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "inkling-2-mini".to_string());
        Ok(Self {
            model,
            tokenizer,
            chat,
            stop_ids,
            name,
            state: Mutex::new(EngineState::default()),
            next_id: AtomicU64::new(1),
        })
    }

    /// The model behind the engine, for tests and tools.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The tokenizer behind the engine.
    pub fn tokenizer(&self) -> &TokenizerFile {
        &self.tokenizer
    }

    /// The schedule the next request will run (following any active `LoopPasses`).
    pub fn schedule(&self) -> Schedule {
        let passes = {
            let state = self.state.lock();
            interventions::requested_passes(&state.interventions)
        };
        let own = self.model.config.text.loop_config.num_passes as u8;
        Schedule::build(&self.model.config.text, passes.unwrap_or(own))
            .unwrap_or_else(|_| self.model.schedule())
    }
}

impl Engine for InklingEngine {
    fn info(&self) -> ModelInfo {
        let schedule = self.schedule();
        ModelInfo {
            name: self.name.clone(),
            architecture: "inkling2_loop".to_string(),
            backend: "cpu-reference".to_string(),
            hidden_size: self.model.hidden_size() as u32,
            vocab_size: self.model.vocabulary() as u32,
            num_layers: self.model.config.text.num_hidden_layers as u16,
            visits: schedule.infos,
            num_experts: self.model.config.text.n_routed_experts as u16,
            experts_per_token: self.model.config.text.num_experts_per_tok as u16,
            attention_heads: self.model.config.text.num_attention_heads as u16,
            max_context: MAX_CONTEXT,
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<TokenInfo>> {
        let ids = self
            .tokenizer
            .encode(text)
            .map_err(|error| EngineError::Internal(format!("tokenizing: {error:#}")))?;
        Ok(ids
            .into_iter()
            .map(|id| TokenInfo {
                id,
                text: self
                    .tokenizer
                    .piece(id)
                    .unwrap_or_else(|| format!("<{id}>")),
            })
            .collect())
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids)
            .map_err(|error| EngineError::Internal(format!("detokenizing: {error:#}")))
    }

    fn render_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        self.chat
            .render(messages)
            .map_err(|error| EngineError::Invalid(format!("{error:#}")))
    }

    fn stop_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(LensEvent) -> ControlFlow<()>,
    ) -> Result<GenerateSummary> {
        if request.prompt.is_empty() {
            return Err(EngineError::Invalid(
                "the prompt must not be empty".to_string(),
            ));
        }
        let prompt_len = request.prompt.len();
        let max_new = request.max_new_tokens as usize;
        if prompt_len + max_new > MAX_CONTEXT as usize {
            return Err(EngineError::Invalid(format!(
                "the request needs {} tokens but the context limit is {MAX_CONTEXT}",
                prompt_len + max_new
            )));
        }
        // Snapshot the interventions and build this request's schedule and plan.
        let (active, schedule) = {
            let state = self.state.lock();
            let passes = interventions::requested_passes(&state.interventions);
            let own = self.model.config.text.loop_config.num_passes as u8;
            let schedule = Schedule::build(&self.model.config.text, passes.unwrap_or(own))
                .map_err(|error| EngineError::Internal(format!("{error:#}")))?;
            (state.interventions.clone(), schedule)
        };
        let compiled =
            interventions::compile(&active, &self.model, &schedule.layers, &schedule.passes)
                .map_err(|error| EngineError::Internal(format!("{error:#}")))?;
        let plan = ForwardPlan {
            schedule: &schedule,
            interventions: &compiled,
            record: true,
            record_sublayers: false,
        };
        let mut state = self.model.new_state_for(schedule.len());
        let mut storage = SiteStorage::new(schedule.len(), self.model.hidden_size());
        self.state.lock().last = None;

        let prompt_tokens: Vec<TokenInfo> = request
            .prompt
            .iter()
            .map(|id| TokenInfo {
                id: *id,
                text: self
                    .tokenizer
                    .piece(*id)
                    .unwrap_or_else(|| format!("<{id}>")),
            })
            .collect();
        if sink(LensEvent::RequestStart {
            request_id: request.request_id.clone(),
            prompt: prompt_tokens.clone(),
        })
        .is_break()
        {
            return Ok(GenerateSummary {
                generated: Vec::new(),
                text: String::new(),
                prompt_tokens: prompt_len as u32,
                finish_reason: FinishReason::Cancelled,
            });
        }

        let mut sampler = Sampler::new(&request.sampling);
        let tracing_prompt = request.lens.trace_prompt;
        let lens_top = request.lens.logit_lens_top_k as usize;
        let next_top = request.lens.next_top_k as usize;
        let started = std::time::Instant::now();
        // 1. Read the prompt, in chunks, emitting a traced position when asked for prompt tracing.
        let mut logits: Option<Vec<f32>> = None;
        let mut read = 0usize;
        while read < prompt_len {
            let end = (read + PROMPT_CHUNK).min(prompt_len);
            let chunk = &request.prompt[read..end];
            let output = self
                .model
                .forward(chunk, &mut state, &plan)
                .map_err(internal)?;
            let rows = chunk.len();
            if tracing_prompt {
                let traces = self.traces(&output, rows, &schedule.infos, lens_top);
                for position in 0..rows {
                    let event = LensEvent::Token {
                        request_id: request.request_id.clone(),
                        position: (read + position) as u32,
                        phase: TokenPhase::Prompt,
                        token: prompt_tokens[read + position].clone(),
                        visits: traces[position].clone(),
                        next: candidates(
                            &output.logits[position * self.model.vocabulary()
                                ..(position + 1) * self.model.vocabulary()],
                            next_top,
                            &self.tokenizer,
                        ),
                    };
                    if sink(event).is_break() {
                        return Ok(GenerateSummary {
                            generated: Vec::new(),
                            text: String::new(),
                            prompt_tokens: prompt_len as u32,
                            finish_reason: FinishReason::Cancelled,
                        });
                    }
                }
            }
            storage.push(&output, read)?;
            logits = Some(output.logits[(rows - 1) * self.model.vocabulary()..].to_vec());
            read = end;
        }
        let prompt_seconds = started.elapsed().as_secs_f32();
        let generation_started = std::time::Instant::now();

        // 2. Generate, one token at a time, with the cached state.
        let mut generated: Vec<u32> = Vec::new();
        let mut finish = FinishReason::Length;
        let mut next = sampler.pick(logits.as_ref().expect("the prompt was read"));
        for (position, step) in (prompt_len..).zip(0..max_new) {
            if request.stop_ids.contains(&next) || self.stop_ids.contains(&next) {
                finish = FinishReason::Stop;
                break;
            }
            let output = self
                .model
                .forward(&[next], &mut state, &plan)
                .map_err(internal)?;
            generated.push(next);
            storage.push(&output, position)?;
            let row = &output.logits[..self.model.vocabulary()];
            let traces = self.traces(&output, 1, &schedule.infos, lens_top);
            let event = LensEvent::Token {
                request_id: request.request_id.clone(),
                position: position as u32,
                phase: TokenPhase::Generated,
                token: TokenInfo {
                    id: next,
                    text: self
                        .tokenizer
                        .piece(next)
                        .unwrap_or_else(|| format!("<{next}>")),
                },
                visits: traces.into_iter().next().unwrap_or_default(),
                next: candidates(row, next_top, &self.tokenizer),
            };
            let outcome = sink(event);
            let sampled = sampler.pick(row);
            if outcome.is_break() {
                finish = FinishReason::Cancelled;
                break;
            }
            next = sampled;
            if step + 1 == max_new {
                finish = FinishReason::Length;
                break;
            }
        }
        let generation_seconds = generation_started.elapsed().as_secs_f32();
        let text = self
            .tokenizer
            .decode(&generated)
            .unwrap_or_else(|_| String::new());
        let summary = GenerateSummary {
            generated,
            text,
            prompt_tokens: prompt_len as u32,
            finish_reason: finish,
        };
        self.state.lock().last = storage.finish();
        if profile::enabled() {
            eprintln!("{}", profile::report());
        }
        let _ = sink(LensEvent::RequestEnd {
            request_id: request.request_id.clone(),
            prompt_tokens: prompt_len as u32,
            generated_tokens: summary.generated.len() as u32,
            prompt_seconds,
            generation_seconds,
            finish_reason: finish,
        });
        Ok(summary)
    }

    fn interventions(&self) -> Vec<ActiveIntervention> {
        self.state.lock().interventions.clone()
    }

    fn add_intervention(&self, intervention: Intervention) -> Result<u64> {
        validate(&intervention, &self.model.config)?;
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.state
            .lock()
            .interventions
            .push(ActiveIntervention { id, intervention });
        Ok(id)
    }

    fn remove_intervention(&self, id: u64) -> bool {
        let mut state = self.state.lock();
        let before = state.interventions.len();
        state.interventions.retain(|entry| entry.id != id);
        state.interventions.len() != before
    }

    fn clear_interventions(&self) {
        self.state.lock().interventions.clear();
    }

    fn read_activation(&self, visit: u16, site: Site, position: u32) -> Result<Vec<f32>> {
        let state = self.state.lock();
        let last = state.last.as_ref().ok_or_else(|| {
            EngineError::Invalid("no request has run yet, so there is nothing to read".to_string())
        })?;
        if visit as usize >= last.visits {
            return Err(EngineError::Invalid(format!(
                "visit {visit} is out of range, the last request had {} visits",
                last.visits
            )));
        }
        if position >= last.positions {
            return Err(EngineError::Invalid(format!(
                "position {position} is out of range, the last request had {} positions ({} visits, width {}, stored {} values)",
                last.positions,
                last.visits,
                last.width,
                last.sites.first().map(|s| s[0].len()).unwrap_or(0)
            )));
        }
        let index = match site {
            Site::ResidPre => 0,
            Site::AttnOut => 1,
            Site::MlpOut => 2,
        };
        let stored = &last.sites[visit as usize][index];
        if stored.is_empty() {
            return Err(EngineError::Invalid(
                "this request's activations were too large to keep".to_string(),
            ));
        }
        let start = position as usize * last.width;
        Ok(stored[start..start + last.width]
            .iter()
            .map(|bits| half::f16::from_bits(*bits).to_f32())
            .collect())
    }

    fn kernels(&self) -> Vec<KernelSlot> {
        vec![
            KernelSlot {
                op: "matmul".to_string(),
                active: ops::matmul_implementation().to_string(),
                available: MATMUL_IMPLEMENTATIONS
                    .iter()
                    .map(|name| name.to_string())
                    .collect(),
            },
            KernelSlot {
                op: "expert_decode".to_string(),
                active: moe::expert_decode_implementation().to_string(),
                available: EXPERT_DECODE_IMPLEMENTATIONS
                    .iter()
                    .map(|name| name.to_string())
                    .collect(),
            },
        ]
    }

    fn set_kernel(&self, op: &str, implementation: &str) -> Result<()> {
        let known = match op {
            "matmul" => ops::set_matmul_implementation(implementation),
            "expert_decode" => moe::set_expert_decode_implementation(implementation),
            other => return Err(EngineError::Invalid(format!("unknown kernel op {other:?}"))),
        };
        if !known {
            return Err(EngineError::Invalid(format!(
                "kernel {op:?} has no implementation {implementation:?}"
            )));
        }
        Ok(())
    }

    fn tensors(&self) -> Vec<TensorInfo> {
        browser::tensors(self.model.checkpoint(), &self.model.config)
    }

    fn tensor_stats(&self, name: &str) -> Result<TensorStats> {
        browser::tensor_stats(self.model.checkpoint(), &self.model.config, name)
            .map_err(|error| EngineError::Invalid(format!("{error:#}")))
    }
}

impl InklingEngine {
    /// The per-visit traces of the `rows` positions a forward produced.
    fn traces(
        &self,
        output: &ForwardOutput,
        rows: usize,
        infos: &[VisitInfo],
        lens_top: usize,
    ) -> Vec<Vec<VisitTrace>> {
        let residuals: Vec<Vec<f32>> = output
            .visits
            .iter()
            .map(|record| record.resid_pre.clone())
            .collect();
        let lens_candidates = if lens_top > 0 {
            lens::lens(&self.model, &residuals, rows, lens_top).unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut traces = vec![Vec::with_capacity(output.visits.len()); rows];
        for (position, row_traces) in traces.iter_mut().enumerate() {
            for (visit, record) in output.visits.iter().enumerate() {
                let lens = lens_candidates
                    .get(position)
                    .and_then(|visits| visits.get(visit))
                    .map(|candidates| {
                        candidates
                            .iter()
                            .map(|(id, prob)| Candidate {
                                token: TokenInfo {
                                    id: *id,
                                    text: self
                                        .tokenizer
                                        .piece(*id)
                                        .unwrap_or_else(|| format!("<{id}>")),
                                },
                                prob: *prob,
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                row_traces.push(VisitTrace {
                    visit: infos
                        .get(visit)
                        .map(|info| info.visit)
                        .unwrap_or(visit as u16),
                    resid_norm: record.resid_norm.get(position).copied().unwrap_or(0.0),
                    attn_norm: record.attn_norm.get(position).copied().unwrap_or(0.0),
                    mlp_norm: record.mlp_norm.get(position).copied().unwrap_or(0.0),
                    experts: record
                        .experts
                        .get(position)
                        .map(|hits| {
                            let mut hits: Vec<ExpertHit> = hits
                                .iter()
                                .map(|(expert, weight)| ExpertHit {
                                    expert: *expert,
                                    weight: *weight,
                                })
                                .collect();
                            hits.sort_by(|a, b| b.weight.total_cmp(&a.weight));
                            hits
                        })
                        .unwrap_or_default(),
                    lens,
                    intervened: record.intervened.get(position).copied().unwrap_or(false),
                });
            }
        }
        traces
    }
}

/// The site activations of the last request, kept as `f16` and bounded in size.
struct SiteStorage {
    visits: usize,
    width: usize,
    positions: usize,
    resid: Vec<Vec<u16>>,
    attn: Vec<Vec<u16>>,
    mlp: Vec<Vec<u16>>,
    bytes: usize,
    too_large: bool,
}

impl SiteStorage {
    fn new(visits: usize, width: usize) -> Self {
        Self {
            visits,
            width,
            positions: 0,
            resid: vec![Vec::new(); visits],
            attn: vec![Vec::new(); visits],
            mlp: vec![Vec::new(); visits],
            bytes: 0,
            too_large: false,
        }
    }

    /// Append one forward's site activations, starting at sequence position `offset`.
    fn push(&mut self, output: &ForwardOutput, offset: usize) -> Result<()> {
        let rows = output
            .visits
            .first()
            .map(|record| record.resid_norm.len())
            .unwrap_or(0);
        let added = self.visits * rows * self.width * 3 * std::mem::size_of::<u16>();
        if self.too_large
            || offset + rows > MAX_STORED_POSITIONS as usize
            || self.bytes + added > MAX_STORED_BYTES
        {
            self.too_large = true;
            self.clear();
            return Ok(());
        }
        if offset != 0 && offset != self.positions {
            return Err(EngineError::Invalid(
                "site storage received positions out of order".to_string(),
            ));
        }
        for (visit, record) in output.visits.iter().enumerate() {
            for (slot, values) in [
                (&mut self.resid, &record.resid_pre),
                (&mut self.attn, &record.attn_out),
                (&mut self.mlp, &record.mlp_out),
            ] {
                slot[visit].extend(
                    values
                        .iter()
                        .map(|value| half::f16::from_f32(*value).to_bits()),
                );
            }
        }
        self.positions = offset + rows;
        self.bytes += added;
        Ok(())
    }

    fn clear(&mut self) {
        for slot in [&mut self.resid, &mut self.attn, &mut self.mlp] {
            for values in slot.iter_mut() {
                values.clear();
            }
        }
        self.bytes = 0;
        self.positions = 0;
    }

    fn finish(self) -> Option<LastRequest> {
        if self.too_large {
            return None;
        }
        let mut resid = self.resid.into_iter();
        let mut attn = self.attn.into_iter();
        let mut mlp = self.mlp.into_iter();
        let sites: Vec<StoredSites> = (0..self.visits)
            .map(|_| {
                [
                    resid.next().unwrap_or_default(),
                    attn.next().unwrap_or_default(),
                    mlp.next().unwrap_or_default(),
                ]
            })
            .collect();
        Some(LastRequest {
            positions: self.positions as u32,
            visits: self.visits,
            width: self.width,
            sites,
        })
    }
}

/// The top-`k` next-token candidates of one logit row, softmax probabilities, strongest first.
fn candidates(logits: &[f32], k: usize, tokenizer: &TokenizerFile) -> Vec<Candidate> {
    if k == 0 || logits.is_empty() {
        return Vec::new();
    }
    let top = lens::top_k_ids(logits, k);
    let max = top.first().map(|(_, value)| *value).unwrap_or(0.0);
    let mass: f32 = logits.iter().map(|value| (*value - max).exp()).sum();
    top.into_iter()
        .map(|(id, value)| Candidate {
            token: TokenInfo {
                id,
                text: tokenizer.piece(id).unwrap_or_else(|| format!("<{id}>")),
            },
            prob: (value - max).exp() / mass,
        })
        .collect()
}

/// Sampling from a soft-capped logit row.
struct Sampler {
    temperature: f32,
    top_p: f32,
    rng: Option<StdRng>,
}

impl Sampler {
    fn new(sampling: &Sampling) -> Self {
        let temperature = if sampling.temperature.is_finite() && sampling.temperature > 0.0 {
            sampling.temperature
        } else {
            0.0
        };
        let top_p = if sampling.top_p.is_finite() && sampling.top_p > 0.0 {
            sampling.top_p.min(1.0)
        } else {
            1.0
        };
        Self {
            temperature,
            top_p,
            rng: (temperature > 0.0)
                .then(|| StdRng::seed_from_u64(sampling.seed.unwrap_or(0x5EED_1234))),
        }
    }

    /// The next token id.
    fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            let mut best = (f32::NEG_INFINITY, 0u32);
            for (index, value) in logits.iter().enumerate() {
                if *value > best.0 {
                    best = (*value, index as u32);
                }
            }
            return best.1;
        }
        // Temperature, then top-p on the sorted distribution, then one draw.
        let scale = 1.0 / self.temperature;
        let scaled: Vec<f32> = logits.iter().map(|value| value * scale).collect();
        let max = scaled.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
        let exps: Vec<f32> = scaled.iter().map(|value| (value - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let mut order: Vec<u32> = (0..exps.len() as u32).collect();
        order.sort_unstable_by(|a, b| exps[*b as usize].total_cmp(&exps[*a as usize]));
        let mut kept = 0usize;
        let mut mass = 0.0f32;
        for id in &order {
            mass += exps[*id as usize] / total;
            kept += 1;
            if mass >= self.top_p {
                break;
            }
        }
        order.truncate(kept.max(1));
        let nucleus: Vec<f32> = order.iter().map(|id| exps[*id as usize]).collect();
        let nucleus_mass: f32 = nucleus.iter().sum();
        let rng = self
            .rng
            .get_or_insert_with(|| StdRng::seed_from_u64(0x5EED_1234));
        let draw = rng.random::<f32>() * nucleus_mass;
        let mut running = 0.0f32;
        for (index, weight) in nucleus.iter().enumerate() {
            running += *weight;
            if running >= draw {
                return order[index];
            }
        }
        *order.last().unwrap_or(&0)
    }
}

fn internal(error: anyhow::Error) -> EngineError {
    EngineError::Internal(format!("{error:#}"))
}

/// Reject interventions this model could never apply.
fn validate(intervention: &Intervention, config: &ModelConfig) -> Result<()> {
    let text = &config.text;
    let layers = text.num_hidden_layers as u16;
    let width = text.hidden_size as u32;
    let experts = text.n_routed_experts as u16;
    let passes = text.loop_config.num_passes as u8;
    let check_layer = |layer: u16| -> Result<()> {
        if layer >= layers {
            return Err(EngineError::Invalid(format!(
                "layer {layer} is out of range, the model has {layers} layers"
            )));
        }
        Ok(())
    };
    let check_passes = |filter: &PassFilter| -> Result<()> {
        if let PassFilter::Only(list) = filter {
            if list.is_empty() {
                return Err(EngineError::Invalid(
                    "a pass filter must name at least one pass".to_string(),
                ));
            }
            if let Some(pass) = list.iter().find(|pass| **pass >= passes) {
                return Err(EngineError::Invalid(format!(
                    "pass {pass} is out of range, the core runs {passes} passes"
                )));
            }
        }
        Ok(())
    };
    let check_finite = |factor: f32, what: &str| -> Result<()> {
        if !factor.is_finite() {
            return Err(EngineError::Invalid(format!(
                "{what} must be a finite number"
            )));
        }
        Ok(())
    };
    match intervention {
        Intervention::AblateExpert {
            layer,
            expert,
            passes,
        } => {
            check_layer(*layer)?;
            check_passes(passes)?;
            if *expert >= experts {
                return Err(EngineError::Invalid(format!(
                    "expert {expert} is out of range, layer {layer} has {experts} experts"
                )));
            }
        }
        Intervention::ScaleDim {
            layer,
            dim,
            factor,
            passes,
            ..
        } => {
            check_layer(*layer)?;
            check_passes(passes)?;
            check_finite(*factor, "a scale factor")?;
            if *dim >= width {
                return Err(EngineError::Invalid(format!(
                    "dim {dim} is out of range, the residual stream is {width} wide"
                )));
            }
        }
        Intervention::ScaleSublayer {
            layer,
            site,
            factor,
            passes,
        } => {
            check_layer(*layer)?;
            check_passes(passes)?;
            check_finite(*factor, "a scale factor")?;
            if *site == Site::ResidPre {
                return Err(EngineError::Invalid(
                    "ScaleSublayer applies to attn_out or mlp_out, not resid_pre".to_string(),
                ));
            }
        }
        Intervention::Steer {
            layer,
            direction,
            scale,
            passes,
            ..
        } => {
            check_layer(*layer)?;
            check_passes(passes)?;
            check_finite(*scale, "a steering scale")?;
            match direction {
                tl_api::SteerDirection::Token(id) => {
                    if *id as usize >= text.unpadded_vocab_size {
                        return Err(EngineError::Invalid(format!(
                            "token {id} is out of range, the vocabulary has {} entries",
                            text.unpadded_vocab_size
                        )));
                    }
                }
                tl_api::SteerDirection::Vector(vector) => {
                    if vector.len() != width as usize {
                        return Err(EngineError::Invalid(format!(
                            "a steering vector has {} entries, the residual stream is {width} wide",
                            vector.len()
                        )));
                    }
                    if vector.iter().any(|value| !value.is_finite()) {
                        return Err(EngineError::Invalid(
                            "a steering vector must be finite".to_string(),
                        ));
                    }
                }
            }
        }
        Intervention::LoopPasses { passes: requested } => {
            if *requested == 0 || *requested > passes {
                return Err(EngineError::Invalid(format!(
                    "loop passes must be 1..={passes}, got {requested}"
                )));
            }
        }
    }
    Ok(())
}

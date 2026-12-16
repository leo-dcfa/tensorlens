//! `DenseEngine`: a dense transformer (Pythia, GPT-2) behind the [`tl_api::Engine`] trait, on the CPU
//! reference backend.

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use anyhow::Result as AnyResult;
use parking_lot::Mutex;
use tl_api::{
    ActiveIntervention, AttentionPattern, AttributeRequest, Attribution, Capture, CaptureRequest,
    ChatMessage, Engine, EngineError, FeatureDetail, FeatureHit, FeatureReading, GenerateRequest,
    GenerateSummary, Intervention, KernelSlot, LensEvent, ModelInfo, PassFilter, PatchRequest,
    PatchResult, PathRequest, PathResult, Result, Site, SteerDirection, TensorInfo, TensorStats,
    TokenInfo, VisitInfo, VisitStage,
};

use crate::dense::attribute;
use crate::dense::capture;
use crate::dense::changes::{self, LayerChange, Sizes};
use crate::dense::dictionary::{self, Dictionary};
use crate::dense::grad;
use crate::dense::model::{DenseModel, DenseState, Forward, WriteBaseline, WrittenToken};
use crate::dense::patch;
use crate::dense::path;
use crate::engine::{EngineOptions, MAX_STORED_POSITIONS};
use crate::inkling::browser::dense_stats;
use crate::inkling::lens::LensCandidate;
use crate::inkling::model::ForwardOutput;
use crate::ops::{self, MATMUL_IMPLEMENTATIONS};
use crate::request::{self, internal, Driver, LastRequest, Shape};
use crate::tokenizer::TokenizerFile;

/// The most bytes of attention weights kept from one request (256 MiB). Weights grow with the square of
/// the length, so a long request keeps the weights of its first positions only.
pub const MAX_ATTENTION_BYTES: usize = 256 * 1024 * 1024;

/// The most attention weights handed over in one read (a whole pattern of 1024 positions and 16 heads).
pub const MAX_PATTERN_VALUES: usize = 16 * 1024 * 1024;

/// How many tokens of the built-in corpus the write lens's baseline is measured on.
const WRITE_BASELINE_TOKENS: usize = 400;

/// What a request leaves readable besides its sites: its attention weights and its final states.
struct Extras {
    heads: usize,
    width: usize,
    /// Per layer, the weights of query positions `0..queries` as `f16` bit patterns: for each position in
    /// turn, for each head, one weight per position it can see.
    attention: Vec<Vec<u16>>,
    /// Query positions whose weights were kept.
    queries: usize,
    /// The final normalised state of positions `0..positions`, `positions x width`.
    hidden: Vec<f32>,
    positions: usize,
    /// Positions received so far.
    received: usize,
    /// How many positions may keep their final state.
    cap: usize,
    attention_bytes: usize,
    attention_full: bool,
}

impl Extras {
    fn new(layers: usize, heads: usize, width: usize, cap: usize) -> Self {
        Self {
            heads,
            width,
            attention: vec![Vec::new(); layers],
            queries: 0,
            hidden: Vec::new(),
            positions: 0,
            received: 0,
            cap,
            attention_bytes: 0,
            attention_full: false,
        }
    }

    /// Append what one forward of `rows` new positions reported.
    fn push(&mut self, forward: &Forward, rows: usize) {
        let keep = rows.min(self.cap.saturating_sub(self.positions));
        self.hidden
            .extend_from_slice(&forward.output.hidden[..keep * self.width]);
        self.positions += keep;
        let layers = self.attention.len();
        let mut start = 0usize;
        for row in 0..rows {
            let len = self.heads * (self.received + row + 1);
            let bytes = layers * len * std::mem::size_of::<u16>();
            if self.attention_full || self.attention_bytes + bytes > MAX_ATTENTION_BYTES {
                self.attention_full = true;
                break;
            }
            for (kept, record) in self.attention.iter_mut().zip(&forward.attention) {
                kept.extend(
                    record.weights[start..start + len]
                        .iter()
                        .map(|weight| half::f16::from_f32(*weight).to_bits()),
                );
            }
            self.attention_bytes += bytes;
            self.queries += 1;
            start += len;
        }
        self.received += rows;
    }
}

#[derive(Default)]
struct EngineState {
    interventions: Vec<ActiveIntervention>,
    last: Option<LastRequest>,
    extras: Option<Extras>,
}

/// A dense transformer (Pythia, GPT-2) that can be watched and changed.
pub struct DenseEngine {
    model: DenseModel,
    tokenizer: TokenizerFile,
    name: String,
    stop_ids: Vec<u32>,
    stored_positions: usize,
    /// The sparse autoencoders found under `sae/` in the model's folder.
    dictionaries: Vec<Dictionary>,
    /// What each sublayer writes on average, measured on the built-in corpus the first time the write
    /// lens is asked for. `None` when it could not be measured.
    write_baseline: OnceLock<Option<WriteBaseline>>,
    state: Mutex<EngineState>,
    next_id: AtomicU64,
}

impl std::fmt::Debug for DenseEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseEngine")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl DenseEngine {
    /// Load the engine from a checkpoint directory (`config.json`, `model.safetensors`, `tokenizer.json`).
    pub fn load(directory: impl AsRef<Path>, options: EngineOptions) -> AnyResult<Self> {
        let directory = directory.as_ref();
        if let Some(threads) = options.threads {
            if threads == 0 {
                anyhow::bail!("threads must be positive");
            }
            if let Err(error) = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()
            {
                tracing::debug!("keeping the existing rayon pool: {error}");
            }
        }
        let stored_positions = match options.stored_positions {
            Some(0) => anyhow::bail!("stored_positions must be positive"),
            Some(cap) => cap as usize,
            None => MAX_STORED_POSITIONS as usize,
        };
        let model = DenseModel::load(directory)?;
        let tokenizer = TokenizerFile::load(directory)?;
        let name = directory
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| model.spec.architecture.to_string());
        let dictionaries = dictionary::load_all(directory, model.spec.layers, model.spec.hidden);
        Ok(Self {
            stop_ids: vec![model.spec.eos],
            dictionaries,
            model,
            tokenizer,
            name,
            stored_positions,
            write_baseline: OnceLock::new(),
            state: Mutex::new(EngineState::default()),
            next_id: AtomicU64::new(1),
        })
    }

    /// The model behind the engine, for tests and tools.
    pub fn model(&self) -> &DenseModel {
        &self.model
    }

    pub fn tokenizer(&self) -> &TokenizerFile {
        &self.tokenizer
    }

    /// What each sublayer writes on average over the built-in corpus, measured on first use.
    fn write_baseline(&self) -> Option<&WriteBaseline> {
        self.write_baseline
            .get_or_init(|| {
                let started = std::time::Instant::now();
                let texts = dictionary::corpus_texts(
                    &self.tokenizer,
                    self.model.spec.eos,
                    WRITE_BASELINE_TOKENS,
                );
                match texts.and_then(|texts| self.model.write_baseline(&texts)) {
                    Ok(baseline) => {
                        tracing::info!(
                            "measured what each sublayer usually writes on {} tokens in {:.1} s",
                            baseline.tokens,
                            started.elapsed().as_secs_f32()
                        );
                        Some(baseline)
                    }
                    Err(error) => {
                        tracing::warn!(
                            "the write lens reads whole writes: no baseline ({error:#})"
                        );
                        None
                    }
                }
            })
            .as_ref()
    }

    /// One visit per layer, in order.
    fn visits(&self) -> Vec<VisitInfo> {
        (0..self.model.spec.layers as u16)
            .map(|layer| VisitInfo {
                visit: layer,
                layer,
                pass: 0,
                stage: VisitStage::Plain,
                local_attention: false,
            })
            .collect()
    }

    fn dictionary(&self, name: &str) -> Result<&Dictionary> {
        self.dictionaries
            .iter()
            .find(|dictionary| dictionary.name == name)
            .ok_or_else(|| {
                let known: Vec<&str> = self
                    .dictionaries
                    .iter()
                    .map(|dictionary| dictionary.name.as_str())
                    .collect();
                EngineError::Invalid(if known.is_empty() {
                    format!(
                        "{} has no sparse autoencoders: put one under sae/ in its folder",
                        self.name
                    )
                } else {
                    format!(
                        "no dictionary is called {name:?}; there is {}",
                        known.join(", ")
                    )
                })
            })
    }

    /// Reject interventions this model could never apply.
    fn validate(&self, intervention: &Intervention) -> Result<()> {
        let spec = &self.model.spec;
        let invalid = |message: String| Err(EngineError::Invalid(message));
        let (layer, passes) = match intervention {
            Intervention::ScaleFeature {
                dictionary,
                feature,
                factor: amount,
            }
            | Intervention::SteerFeature {
                dictionary,
                feature,
                scale: amount,
            } => {
                if !amount.is_finite() {
                    return invalid(
                        "a feature's factor or scale must be a finite number".to_string(),
                    );
                }
                self.dictionary(dictionary)?
                    .part(*feature)
                    .map_err(|error| EngineError::Invalid(error.to_string()))?;
                return Ok(());
            }
            Intervention::AblateExpert { .. } => {
                return Err(EngineError::Unsupported(
                    "this model has no routed experts to ablate".to_string(),
                ))
            }
            Intervention::LoopPasses { .. } => {
                return Err(EngineError::Unsupported(
                    "this model has no loop: every layer runs once".to_string(),
                ))
            }
            Intervention::ScaleDim { layer, passes, .. }
            | Intervention::ScaleSublayer { layer, passes, .. }
            | Intervention::Steer { layer, passes, .. }
            | Intervention::ScaleHead { layer, passes, .. }
            | Intervention::Patch { layer, passes, .. } => (*layer, passes),
        };
        if layer as usize >= spec.layers {
            return invalid(format!(
                "layer {layer} is out of range, the model has {} layers",
                spec.layers
            ));
        }
        // Every layer runs once, as pass 0.
        if let PassFilter::Only(list) = passes {
            if !list.contains(&0) {
                return invalid(format!(
                    "layer {layer} runs only in pass 0, so a filter of passes {list:?} selects no visit"
                ));
            }
            if let Some(pass) = list.iter().find(|pass| **pass != 0) {
                return invalid(format!(
                    "pass {pass} is out of range, every layer runs once"
                ));
            }
        }
        let finite = |value: f32, what: &str| {
            if value.is_finite() {
                Ok(())
            } else {
                Err(EngineError::Invalid(format!(
                    "{what} must be a finite number"
                )))
            }
        };
        match intervention {
            Intervention::ScaleDim { dim, factor, .. } => {
                finite(*factor, "a scale factor")?;
                if *dim as usize >= spec.hidden {
                    return invalid(format!(
                        "dim {dim} is out of range, the residual stream is {} wide",
                        spec.hidden
                    ));
                }
            }
            Intervention::ScaleSublayer { site, factor, .. } => {
                finite(*factor, "a scale factor")?;
                if *site == Site::ResidPre {
                    return invalid(
                        "ScaleSublayer applies to attn_out or mlp_out, not resid_pre".to_string(),
                    );
                }
            }
            Intervention::Steer {
                direction, scale, ..
            } => {
                finite(*scale, "a steering scale")?;
                match direction {
                    SteerDirection::Token(id) => {
                        if *id as usize >= spec.vocabulary {
                            return invalid(format!(
                                "token {id} is out of range, the vocabulary has {} entries",
                                spec.vocabulary
                            ));
                        }
                    }
                    SteerDirection::Vector(vector) => {
                        if vector.len() != spec.hidden {
                            return invalid(format!(
                                "a steering vector has {} entries, the residual stream is {} wide",
                                vector.len(),
                                spec.hidden
                            ));
                        }
                        if vector.iter().any(|value| !value.is_finite()) {
                            return invalid(
                                "a steering vector must hold finite numbers".to_string(),
                            );
                        }
                    }
                }
            }
            Intervention::ScaleHead { head, factor, .. } => {
                finite(*factor, "a scale factor")?;
                if *head as usize >= spec.heads {
                    return invalid(format!(
                        "head {head} is out of range, a layer has {} heads",
                        spec.heads
                    ));
                }
            }
            Intervention::Patch {
                position, values, ..
            } => {
                if *position as usize >= spec.max_context {
                    return invalid(format!(
                        "position {position} is out of range, the model reads at most {} tokens",
                        spec.max_context
                    ));
                }
                if values.len() != spec.hidden {
                    return invalid(format!(
                        "a patch has {} entries, the residual stream is {} wide",
                        values.len(),
                        spec.hidden
                    ));
                }
                if values.iter().any(|value| !value.is_finite()) {
                    return invalid("a patch must hold finite numbers".to_string());
                }
            }
            Intervention::AblateExpert { .. }
            | Intervention::LoopPasses { .. }
            | Intervention::ScaleFeature { .. }
            | Intervention::SteerFeature { .. } => {}
        }
        Ok(())
    }

    /// The active interventions, compiled for one run.
    fn compiled(&self) -> Result<Vec<Option<LayerChange>>> {
        let active = self.state.lock().interventions.clone();
        let spec = &self.model.spec;
        changes::compile(
            &active,
            Sizes {
                layers: spec.layers,
                width: spec.hidden,
                head_size: spec.head_size(),
            },
            &|id| self.model.unembedding_row(id),
            &|name, feature| {
                self.dictionary(name)
                    .map_err(|error| anyhow::anyhow!("{error}"))?
                    .part(feature)
            },
        )
        .map_err(internal)
    }
}

/// One request on the model: its cache and its compiled interventions.
struct DenseDriver<'a> {
    engine: &'a DenseEngine,
    state: DenseState,
    changes: Vec<Option<LayerChange>>,
    extras: Option<Extras>,
}

impl Driver for DenseDriver<'_> {
    fn forward(&mut self, ids: &[u32]) -> AnyResult<ForwardOutput> {
        let forward = self
            .engine
            .model
            .forward_with(ids, &mut self.state, &self.changes, true)?;
        if let Some(extras) = self.extras.as_mut() {
            extras.push(&forward, ids.len());
        }
        Ok(forward.output)
    }

    fn lens(
        &mut self,
        residuals: &[Vec<f32>],
        rows: usize,
        top: usize,
    ) -> Vec<Vec<Vec<LensCandidate>>> {
        self.engine.model.lens(residuals, rows, top)
    }

    fn writes(
        &mut self,
        output: &ForwardOutput,
        rows: usize,
        top: usize,
    ) -> Vec<Vec<[Vec<WrittenToken>; 2]>> {
        let baseline = self.engine.write_baseline();
        self.engine
            .model
            .write_lens(&output.visits, baseline, rows, top)
    }

    fn finished(&mut self, last: Option<LastRequest>) {
        let mut state = self.engine.state.lock();
        state.last = last;
        state.extras = self.extras.take();
    }
}

impl Engine for DenseEngine {
    fn info(&self) -> ModelInfo {
        let spec = &self.model.spec;
        ModelInfo {
            name: self.name.clone(),
            architecture: spec.architecture.to_string(),
            backend: "cpu-reference".to_string(),
            hidden_size: spec.hidden as u32,
            vocab_size: spec.vocabulary as u32,
            num_layers: spec.layers as u16,
            visits: self.visits(),
            num_experts: 0,
            experts_per_token: 0,
            attention_heads: spec.heads as u16,
            max_context: spec.max_context as u32,
            settings: Vec::new(),
            chat: false,
            dictionaries: self.dictionaries.iter().map(Dictionary::info).collect(),
            features: [
                "attention",
                "heads",
                "patch",
                "logits",
                "attribution",
                "capture",
                "patch_estimate",
                "path",
                "writes",
            ]
            .map(str::to_string)
            .to_vec(),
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
                text: self.tokenizer.piece(id),
            })
            .collect())
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids)
            .map_err(|error| EngineError::Internal(format!("detokenizing: {error:#}")))
    }

    /// These are base models with no chat format: the messages' texts are joined by blank lines and the
    /// model simply continues them.
    fn render_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        Ok(messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n"))
    }

    fn stop_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(LensEvent) -> ControlFlow<()>,
    ) -> Result<GenerateSummary> {
        let spec = &self.model.spec;
        request::check(request, spec.max_context)?;
        let compiled = self.compiled()?;
        let visits = self.visits();
        let shape = Shape {
            tokenizer: &self.tokenizer,
            vocabulary: self.model.vocabulary(),
            width: self.model.hidden_size(),
            visits: &visits,
            stop_ids: &self.stop_ids,
            stored_positions: self.stored_positions,
        };
        let mut driver = DenseDriver {
            engine: self,
            state: self.model.new_state(),
            changes: compiled,
            extras: Some(Extras::new(
                spec.layers,
                spec.heads,
                spec.hidden,
                self.stored_positions,
            )),
        };
        request::run(request, sink, &shape, &mut driver)
    }

    fn interventions(&self) -> Vec<ActiveIntervention> {
        self.state.lock().interventions.clone()
    }

    fn add_intervention(&self, intervention: Intervention) -> Result<u64> {
        self.validate(&intervention)?;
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
        request::read_activation(self.state.lock().last.as_ref(), visit, site, position)
    }

    fn read_attention(&self, visit: u16, position: Option<u32>) -> Result<AttentionPattern> {
        let state = self.state.lock();
        let invalid = |message: String| Err(EngineError::Invalid(message));
        let Some(extras) = state.extras.as_ref() else {
            return invalid("no request has run yet, so there is nothing to read".to_string());
        };
        let Some(stored) = extras.attention.get(visit as usize) else {
            return invalid(format!(
                "visit {visit} is out of range, the model has {} layers",
                extras.attention.len()
            ));
        };
        let (first, queries) = match position {
            Some(position) if (position as usize) < extras.queries => (position as usize, 1),
            Some(position) => {
                return invalid(format!(
                "position {position} is out of range, the last request kept the attention of {} \
                     positions",
                extras.queries
            ))
            }
            None => (0, extras.queries),
        };
        let heads = extras.heads;
        let sources = first + queries;
        if heads * queries * sources > MAX_PATTERN_VALUES {
            return invalid(format!(
                "the whole pattern of {queries} positions is too large to hand over at once; ask for one \
                 position at a time"
            ));
        }
        let mut weights = vec![0.0f32; heads * queries * sources];
        for query in first..first + queries {
            // Positions before `query` took `heads * (p + 1)` values each.
            let start = heads * query * (query + 1) / 2;
            for head in 0..heads {
                let row = &stored[start + head * (query + 1)..][..query + 1];
                let out = &mut weights[(head * queries + (query - first)) * sources..][..query + 1];
                for (value, bits) in out.iter_mut().zip(row) {
                    *value = half::f16::from_bits(*bits).to_f32();
                }
            }
        }
        Ok(AttentionPattern {
            visit,
            heads: heads as u16,
            first_query: first as u32,
            queries: queries as u32,
            sources: sources as u32,
            weights,
        })
    }

    fn read_logits(&self, position: u32, tokens: &[u32]) -> Result<Vec<f32>> {
        let state = self.state.lock();
        let invalid = |message: String| Err(EngineError::Invalid(message));
        let Some(extras) = state.extras.as_ref() else {
            return invalid("no request has run yet, so there is nothing to read".to_string());
        };
        if position as usize >= extras.positions {
            return invalid(format!(
                "position {position} is out of range, the last request kept {} positions",
                extras.positions
            ));
        }
        let hidden = &extras.hidden[position as usize * extras.width..][..extras.width];
        self.model
            .logits_of(hidden, tokens)
            .map_err(|error| EngineError::Invalid(format!("{error:#}")))
    }

    fn patch(&self, request: &PatchRequest) -> Result<PatchResult> {
        patch::sweep(&self.model, request, &self.compiled()?)
    }

    fn path_patch(&self, request: &PathRequest) -> Result<PathResult> {
        path::sweep(&self.model, request, &self.compiled()?)
    }

    fn patch_estimate(&self, request: &PatchRequest) -> Result<PatchResult> {
        let scaled = self
            .state
            .lock()
            .interventions
            .iter()
            .any(|entry| matches!(entry.intervention, Intervention::ScaleFeature { .. }));
        if scaled {
            return Err(EngineError::Unsupported(
                "attribution patching cannot go through a scaled feature yet: use the exact sweep, \
                 or remove the feature change"
                    .to_string(),
            ));
        }
        grad::estimate(&self.model, request, &self.compiled()?)
    }

    fn read_features(&self, dictionary: &str, position: u32, top: u32) -> Result<FeatureReading> {
        let found = self.dictionary(dictionary)?;
        let x = self.read_activation(found.layer as u16, found.site, position)?;
        let activations = found.encode(&x, 1);
        let mut hits: Vec<FeatureHit> = activations
            .iter()
            .enumerate()
            .filter(|(_, activation)| **activation > 0.0)
            .map(|(feature, activation)| FeatureHit {
                feature: feature as u32,
                activation: *activation,
            })
            .collect();
        let active = hits.len() as u32;
        hits.sort_by(|a, b| {
            b.activation
                .total_cmp(&a.activation)
                .then(a.feature.cmp(&b.feature))
        });
        hits.truncate(top as usize);
        Ok(FeatureReading {
            dictionary: found.name.clone(),
            position,
            active,
            explained: found.explained(&x, &activations),
            hits,
        })
    }

    fn feature(&self, dictionary: &str, feature: u32, top: u32) -> Result<FeatureDetail> {
        let found = self.dictionary(dictionary)?;
        if feature as usize >= found.features {
            return Err(EngineError::Invalid(format!(
                "feature {feature} is out of range, {} has {} features",
                found.name, found.features
            )));
        }
        // What the decoder direction adds to every logit, read through the final norm's gain (its scale
        // depends on the stream, so the sizes are relative).
        let write = found.write_row(feature as usize);
        let mean = write.iter().sum::<f32>() / write.len() as f32;
        let seen: Vec<f32> = write
            .iter()
            .zip(&self.model.final_norm.weight)
            .map(|(value, gain)| (value - mean) * gain)
            .collect();
        let logits = self.model.unembedding().matmul_nt(&seen, 1);
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        order.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
        let keep = (top as usize).clamp(1, 32).min(order.len());
        let pair = |token: &u32| (*token, logits[*token as usize]);
        let (examples, corpus) = found
            .examples(&self.model, &self.tokenizer, feature as usize, top as usize)
            .map_err(internal)?;
        Ok(FeatureDetail {
            dictionary: found.name.clone(),
            feature,
            promotes: order[..keep].iter().map(pair).collect(),
            suppresses: order[order.len() - keep..].iter().rev().map(pair).collect(),
            examples,
            corpus: corpus as u32,
        })
    }

    fn attribute(&self, request: &AttributeRequest) -> Result<Attribution> {
        attribute::attribute(&self.model, request, &self.compiled()?)
    }

    fn capture(&self, request: &CaptureRequest) -> Result<Capture> {
        capture::capture(&self.model, request, &self.compiled()?)
    }

    fn kernels(&self) -> Vec<KernelSlot> {
        vec![KernelSlot {
            op: "matmul".to_string(),
            active: ops::matmul_implementation().to_string(),
            available: MATMUL_IMPLEMENTATIONS
                .iter()
                .map(|name| name.to_string())
                .collect(),
        }]
    }

    fn set_kernel(&self, op: &str, implementation: &str) -> Result<()> {
        if op != "matmul" {
            return Err(EngineError::Invalid(format!("unknown kernel op {op:?}")));
        }
        if !ops::set_matmul_implementation(implementation) {
            return Err(EngineError::Invalid(format!(
                "kernel {op:?} has no implementation {implementation:?}"
            )));
        }
        Ok(())
    }

    fn tensors(&self) -> Vec<TensorInfo> {
        let checkpoint = self.model.checkpoint();
        let mut tensors: Vec<TensorInfo> = checkpoint
            .names()
            .filter_map(|name| checkpoint.meta(name))
            .map(|meta| TensorInfo {
                name: meta.name.clone(),
                shape: meta.shape.iter().map(|dim| *dim as u64).collect(),
                format: meta.format.name().to_ascii_lowercase(),
                bytes: meta.len as u64,
            })
            .collect();
        tensors.sort_by_key(|tensor| natural_key(&tensor.name));
        tensors
    }

    fn tensor_stats(&self, name: &str) -> Result<TensorStats> {
        let checkpoint = self.model.checkpoint();
        let meta = checkpoint
            .meta(name)
            .ok_or_else(|| EngineError::Invalid(format!("no tensor named {name:?}")))?;
        dense_stats(checkpoint, name, meta.format, meta.elements())
            .map_err(|error| EngineError::Invalid(format!("{error:#}")))
    }
}

/// Sort key that puts `layers.2.` before `layers.10.`.
fn natural_key(name: &str) -> Vec<(u8, u64, String)> {
    name.split('.')
        .map(|part| match part.parse::<u64>() {
            Ok(number) => (0, number, String::new()),
            Err(_) => (1, 0, part.to_string()),
        })
        .collect()
}

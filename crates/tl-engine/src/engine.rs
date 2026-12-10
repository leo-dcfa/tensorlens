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
use tl_api::{
    ActiveIntervention, ChatMessage, ChatSettings, Engine, EngineError, GenerateRequest,
    GenerateSummary, Intervention, KernelSlot, LensEvent, ModelInfo, ModelSetting, PassFilter,
    Result, Site, TensorInfo, TensorStats, TokenInfo,
};

use crate::chat::ChatRenderer;
use crate::cuda::{CudaModel, CudaState};
use crate::inkling::browser;
use crate::inkling::config::ModelConfig;
use crate::inkling::interventions;
use crate::inkling::lens;
use crate::inkling::model::{ForwardOutput, ForwardPlan, Model};
use crate::inkling::moe::{self, EXPERT_DECODE_IMPLEMENTATIONS};
use crate::inkling::profile;
use crate::inkling::schedule::Schedule;
use crate::inkling::state::RunState;
use crate::ops::{self, MATMUL_IMPLEMENTATIONS};
use crate::request::{self, internal, Driver, LastRequest, Shape};
pub use crate::request::{MAX_STORED_BYTES, MAX_STORED_POSITIONS};
use crate::tokenizer::TokenizerFile;

/// The largest prompt read in one forward pass. Longer prompts are read in chunks of this many tokens.
pub const PROMPT_CHUNK: usize = 256;

/// The chat setting that says how much the model should think before it answers.
const EFFORT_SETTING: &str = "reasoning_effort";

/// The context limit this engine reports and enforces.
pub const MAX_CONTEXT: u32 = 8192;

/// Where the forward pass runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Backend {
    /// The GPU when one can be opened, the CPU reference otherwise.
    #[default]
    Auto,
    /// The CPU reference.
    Cpu,
    /// The CUDA backend; loading fails when no GPU can be opened.
    Cuda,
}

impl std::str::FromStr for Backend {
    type Err = String;

    fn from_str(text: &str) -> std::result::Result<Self, String> {
        match text {
            "auto" => Ok(Backend::Auto),
            "cpu" => Ok(Backend::Cpu),
            "cuda" | "gpu" => Ok(Backend::Cuda),
            other => Err(format!("unknown backend {other:?} (auto, cpu or cuda)")),
        }
    }
}

/// The sequence state of one request, on whichever backend runs it.
enum SequenceState {
    Cpu(RunState),
    Cuda(CudaState),
}

/// How to load the engine.
#[derive(Debug, Clone, Default)]
pub struct EngineOptions {
    /// Where the forward pass runs.
    pub backend: Backend,
    /// Which GPU the CUDA backend uses.
    pub gpu: u32,
    /// A folder of replacement CUDA kernels (`<slot>.<variant>.cu`) the kernel slots can switch to.
    pub kernel_dir: Option<std::path::PathBuf>,
    /// Budget of the decoded-expert cache, in GiB (`None`: `TL_EXPERT_CACHE_GIB`, else 24).
    pub expert_cache_gib: Option<f64>,
    /// Worker threads for the matrix products (`None`, or an already-initialised pool: unchanged).
    pub threads: Option<usize>,
    /// How many token positions of the last request keep their site activations readable
    /// (`None`: [`MAX_STORED_POSITIONS`]). Reads beyond it are `Invalid`; the request itself is unaffected.
    pub stored_positions: Option<u32>,
}

/// Request-independent state behind the engine's mutex.
#[derive(Default)]
struct EngineState {
    interventions: Vec<ActiveIntervention>,
    last: Option<LastRequest>,
}

/// The real Inkling 2 Mini engine, on the CPU reference or on a GPU.
pub struct InklingEngine {
    model: Model,
    /// The same model in GPU memory, when the CUDA backend is active.
    cuda: Option<CudaModel>,
    tokenizer: TokenizerFile,
    chat: ChatRenderer,
    stop_ids: Vec<u32>,
    name: String,
    /// How many positions of the last request keep their site activations.
    stored_positions: usize,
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
        let stored_positions = match options.stored_positions {
            Some(0) => bail!("stored_positions must be positive"),
            Some(cap) => cap as usize,
            None => MAX_STORED_POSITIONS as usize,
        };
        let config = ModelConfig::load(directory)?;
        let model = Model::load_with_cache(directory, cache_bytes)?;
        let cuda = match options.backend {
            Backend::Cpu => None,
            Backend::Cuda => Some(CudaModel::load(
                &model,
                options.gpu,
                options.kernel_dir.clone(),
            )?),
            Backend::Auto => match CudaModel::load(&model, options.gpu, options.kernel_dir.clone())
            {
                Ok(cuda) => Some(cuda),
                Err(error) => {
                    tracing::warn!("no CUDA backend, using the CPU reference: {error:#}");
                    None
                }
            },
        };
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
            cuda,
            tokenizer,
            chat,
            stop_ids,
            name,
            stored_positions,
            state: Mutex::new(EngineState::default()),
            next_id: AtomicU64::new(1),
        })
    }

    /// The model behind the engine, for tests and tools.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The GPU copy of the model, when the CUDA backend is active.
    pub fn cuda(&self) -> Option<&CudaModel> {
        self.cuda.as_ref()
    }

    /// One forward pass on the active backend.
    fn forward(
        &self,
        ids: &[u32],
        state: &mut SequenceState,
        plan: &ForwardPlan<'_>,
    ) -> AnyResult<ForwardOutput> {
        match (state, &self.cuda) {
            (SequenceState::Cpu(state), _) => self.model.forward(ids, state, plan),
            (SequenceState::Cuda(state), Some(cuda)) => cuda.forward(&self.model, ids, state, plan),
            (SequenceState::Cuda(_), None) => bail!("a GPU state without a GPU backend"),
        }
    }

    /// The settings the chat template takes: its thinking effort, when it has one.
    fn settings(&self) -> Vec<ModelSetting> {
        let options = self.chat.effort_levels();
        if options.is_empty() {
            return Vec::new();
        }
        // The template's own default is 0.9, which it names "high".
        let default = if options.iter().any(|level| level == "high") {
            "high".to_string()
        } else {
            options[options.len() - 1].clone()
        };
        vec![ModelSetting {
            name: EFFORT_SETTING.to_string(),
            label: "thinking effort".to_string(),
            options,
            default,
        }]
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
            backend: match &self.cuda {
                Some(cuda) => format!("cuda ({})", cuda.device_name()),
                None => "cpu-reference".to_string(),
            },
            hidden_size: self.model.hidden_size() as u32,
            vocab_size: self.model.vocabulary() as u32,
            num_layers: self.model.config.text.num_hidden_layers as u16,
            visits: schedule.infos,
            num_experts: self.model.config.text.n_routed_experts as u16,
            experts_per_token: self.model.config.text.num_experts_per_tok as u16,
            attention_heads: self.model.config.text.num_attention_heads as u16,
            max_context: MAX_CONTEXT,
            settings: self.settings(),
            chat: true,
            dictionaries: Vec::new(),
            features: Vec::new(),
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

    fn render_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        self.chat
            .render(messages)
            .map_err(|error| EngineError::Invalid(format!("{error:#}")))
    }

    fn render_chat_with(
        &self,
        messages: &[ChatMessage],
        settings: &ChatSettings,
    ) -> Result<String> {
        let levels = self.chat.effort_levels();
        let mut effort = None;
        for (name, value) in settings {
            if name != EFFORT_SETTING || levels.is_empty() {
                return Err(EngineError::Unsupported(format!(
                    "this model has no setting {name:?}"
                )));
            }
            let known = match value {
                serde_json::Value::String(level) => levels.contains(level),
                serde_json::Value::Number(number) => number
                    .as_f64()
                    .is_some_and(|number| (0.0..=0.99).contains(&number)),
                _ => false,
            };
            if !known {
                return Err(EngineError::Invalid(format!(
                    "{EFFORT_SETTING} must be one of {} or a number from 0 to 0.99, got {value}",
                    levels.join(", ")
                )));
            }
            effort = Some(value);
        }
        self.chat
            .render_with(messages, effort)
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
        request::check(request, MAX_CONTEXT as usize)?;
        // Snapshot the interventions and build this request's schedule and plan.
        let (active, schedule) = {
            let state = self.state.lock();
            let passes = interventions::requested_passes(&state.interventions);
            let own = self.model.config.text.loop_config.num_passes as u8;
            let schedule = Schedule::build(&self.model.config.text, passes.unwrap_or(own))
                .map_err(|error| EngineError::Internal(format!("{error:#}")))?;
            (state.interventions.clone(), schedule)
        };
        let compiled = interventions::compile(
            &active,
            self.model.hidden_size(),
            &|id| self.model.unembedding_row(id),
            &schedule.layers,
            &schedule.passes,
        )
        .map_err(|error| EngineError::Internal(format!("{error:#}")))?;
        let plan = ForwardPlan {
            schedule: &schedule,
            interventions: &compiled,
            record: true,
            record_sublayers: false,
        };
        let state = match &self.cuda {
            Some(cuda) => {
                SequenceState::Cuda(cuda.new_state_for(schedule.len()).map_err(internal)?)
            }
            None => SequenceState::Cpu(self.model.new_state_for(schedule.len())),
        };
        let shape = Shape {
            tokenizer: &self.tokenizer,
            vocabulary: self.model.vocabulary(),
            width: self.model.hidden_size(),
            visits: &schedule.infos,
            stop_ids: &self.stop_ids,
            stored_positions: self.stored_positions,
        };
        let mut driver = InklingDriver {
            engine: self,
            state,
            plan,
        };
        let summary = request::run(request, sink, &shape, &mut driver)?;
        if profile::enabled() {
            eprintln!("{}", profile::report());
        }
        if let Some(cuda) = &self.cuda {
            let stages = cuda.take_profile();
            if !stages.is_empty() {
                eprintln!("GPU time by stage (the nested experts lines are part of `experts`):");
                for (stage, seconds, count) in stages {
                    eprintln!(
                        "  {stage:28} {:9.1} ms over {count} calls",
                        seconds * 1000.0
                    );
                }
            }
        }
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
        request::read_activation(self.state.lock().last.as_ref(), visit, site, position)
    }

    fn kernels(&self) -> Vec<KernelSlot> {
        if let Some(cuda) = &self.cuda {
            return cuda
                .kernel_slots()
                .into_iter()
                .map(|(op, active, available)| KernelSlot {
                    op,
                    active,
                    available,
                })
                .collect();
        }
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
                op: "expert_matmul".to_string(),
                active: ops::expert_matmul_implementation().to_string(),
                available: ops::EXPERT_MATMUL_IMPLEMENTATIONS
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
        if let Some(cuda) = &self.cuda {
            return cuda
                .set_kernel(op, implementation)
                .map_err(|error| EngineError::Invalid(format!("{error:#}")));
        }
        let known = match op {
            "matmul" => ops::set_matmul_implementation(implementation),
            "expert_matmul" => ops::set_expert_matmul_implementation(implementation),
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
    /// The lens on the GPU, in the CPU lens's shape: `[position][visit]` candidates.
    fn cuda_lens(
        &self,
        cuda: &CudaModel,
        residuals: &[Vec<f32>],
        rows: usize,
        top: usize,
    ) -> AnyResult<Vec<Vec<Vec<lens::LensCandidate>>>> {
        let width = self.model.hidden_size();
        let visits = residuals.len();
        // One row per (position, visit), position major.
        let mut stacked = Vec::with_capacity(rows * visits * width);
        for position in 0..rows {
            for residual in residuals {
                stacked.extend_from_slice(&residual[position * width..(position + 1) * width]);
            }
        }
        let mut flat = cuda.lens(&stacked, rows * visits, top)?.into_iter();
        Ok((0..rows)
            .map(|_| flat.by_ref().take(visits).collect())
            .collect())
    }
}

/// One request on the Inkling model: its sequence state and its plan.
struct InklingDriver<'a> {
    engine: &'a InklingEngine,
    state: SequenceState,
    plan: ForwardPlan<'a>,
}

impl Driver for InklingDriver<'_> {
    fn forward(&mut self, ids: &[u32]) -> AnyResult<ForwardOutput> {
        self.engine.forward(ids, &mut self.state, &self.plan)
    }

    fn lens(
        &mut self,
        residuals: &[Vec<f32>],
        rows: usize,
        top: usize,
    ) -> Vec<Vec<Vec<lens::LensCandidate>>> {
        match &self.engine.cuda {
            Some(cuda) => self
                .engine
                .cuda_lens(cuda, residuals, rows, top)
                .unwrap_or_else(|error| {
                    tracing::warn!("the GPU lens failed: {error:#}");
                    Vec::new()
                }),
            None => lens::lens(&self.engine.model, residuals, rows, top).unwrap_or_default(),
        }
    }

    fn finished(&mut self, last: Option<LastRequest>) {
        self.engine.state.lock().last = last;
    }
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
    let loop_config = &text.loop_config;
    let core = loop_config.core_start..loop_config.core_end;
    // A filter must select at least one visit of its layer: inside the core that means a pass it runs, and
    // outside the core the only pass a visit has is 0.
    let check_passes = |filter: &PassFilter, layer: u16| -> Result<()> {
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
            if !core.contains(&(layer as usize)) && !list.contains(&0) {
                return Err(EngineError::Invalid(format!(
                    "layer {layer} runs only in pass 0, so a filter of passes {list:?} selects no visit"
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
            check_passes(passes, *layer)?;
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
            check_passes(passes, *layer)?;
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
            check_passes(passes, *layer)?;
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
            check_passes(passes, *layer)?;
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
        Intervention::ScaleHead { .. } => {
            return Err(EngineError::Unsupported(
                "scaling one attention head is not available for this model yet".to_string(),
            ))
        }
        Intervention::Patch { .. } => {
            return Err(EngineError::Unsupported(
                "patching an activation is not available for this model yet".to_string(),
            ))
        }
        Intervention::ScaleFeature { .. } | Intervention::SteerFeature { .. } => {
            return Err(EngineError::Unsupported(
                "this model has no sparse autoencoders".to_string(),
            ))
        }
    }
    Ok(())
}

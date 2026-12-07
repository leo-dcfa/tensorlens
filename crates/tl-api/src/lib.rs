//! The seam between an engine and everything that looks at it or changes it.
//!
//! An engine runs a model and, while it runs, reports what happens inside as [`LensEvent`]s. A server, a CLI or a
//! test drives it through the [`Engine`] trait and never touches model code. Every type here is plain data with
//! serde, so the same values travel over HTTP and WebSocket unchanged.
//!
//! Vocabulary:
//! - **layer**: one set of weights (`0..num_layers`).
//! - **visit**: one execution of a layer. A looped model runs some layers several times, so there are more visits
//!   than layers; taps and traces are addressed by visit, weights by layer.
//! - **site**: a named point inside a visit where the engine can report or change the activation.

use serde::{Deserialize, Serialize};
use std::ops::ControlFlow;

/// One vocabulary entry as shown to people.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenInfo {
    pub id: u32,
    /// The token's text, decoded on its own (may be a partial UTF-8 sequence rendered lossily).
    pub text: String,
}

/// Which part of the visit schedule a visit belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisitStage {
    /// Layers before the looped core, run once.
    Prelude,
    /// A looped core layer; `pass` says which repetition.
    Core,
    /// Layers after the looped core, run once.
    Coda,
    /// A model without a loop: every layer runs once.
    Plain,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisitInfo {
    /// Position in execution order, `0..visits.len()`.
    pub visit: u16,
    /// The layer whose weights this visit runs.
    pub layer: u16,
    /// 0 for prelude/coda/plain; `0..num_passes` for core visits.
    pub pass: u8,
    pub stage: VisitStage,
    /// True when the layer attends over a sliding window only.
    pub local_attention: bool,
}

/// A point inside a visit. `Resid*` are the residual stream (width `hidden_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Site {
    /// The residual stream entering the visit.
    ResidPre,
    /// What the attention sublayer adds to the residual stream.
    AttnOut,
    /// What the MLP / mixture-of-experts sublayer adds to the residual stream.
    MlpOut,
}

/// What the engine is and how it is laid out. Constant except `visits`, which follows an active
/// [`Intervention::LoopPasses`]: a request's traces index the schedule in force when it started.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub backend: String,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_layers: u16,
    pub visits: Vec<VisitInfo>,
    /// Routed experts per MoE layer (0 for a dense model).
    pub num_experts: u16,
    /// Experts each token is routed to.
    pub experts_per_token: u16,
    pub attention_heads: u16,
    pub max_context: u32,
    /// Settings this model's chat format takes (thinking effort, say). Empty for a model with none.
    #[serde(default)]
    pub settings: Vec<ModelSetting>,
    /// Whether the model has a chat format. A model without one only continues text: a chat request to it
    /// is its messages joined, nothing more.
    #[serde(default = "yes")]
    pub chat: bool,
}

fn yes() -> bool {
    true
}

/// A setting a chat request may carry for this model, as a top-level field of that name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSetting {
    /// The request field, e.g. `"reasoning_effort"`.
    pub name: String,
    /// What to call it in a user interface.
    pub label: String,
    /// The named values it takes.
    pub options: Vec<String>,
    /// The value in force when a request does not carry the setting.
    pub default: String,
}

/// The settings one chat request carries: setting name to value.
pub type ChatSettings = serde_json::Map<String, serde_json::Value>;

/// One routed expert of one token in one visit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExpertHit {
    pub expert: u16,
    /// The routing weight the model gave it (after the model's own normalisation).
    pub weight: f32,
}

/// A candidate next token with its probability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub token: TokenInfo,
    pub prob: f32,
}

/// What one visit did to one token position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisitTrace {
    pub visit: u16,
    /// L2 norm of the residual stream entering the visit.
    pub resid_norm: f32,
    /// L2 norm of the attention sublayer's contribution.
    pub attn_norm: f32,
    /// L2 norm of the MLP / MoE sublayer's contribution.
    pub mlp_norm: f32,
    /// Routed experts, strongest first. Empty for a dense layer.
    pub experts: Vec<ExpertHit>,
    /// Logit lens: the model's final norm and unembedding applied to the residual stream entering this visit.
    /// Empty unless the request asked for it ([`LensOptions::logit_lens_top_k`]).
    pub lens: Vec<Candidate>,
    /// True when an active intervention changed something in this visit for this token.
    pub intervened: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenPhase {
    /// A prompt token being read.
    Prompt,
    /// A token the model produced.
    Generated,
}

/// Everything the engine reports while it runs. Tagged by `type` on the wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LensEvent {
    RequestStart {
        request_id: String,
        prompt: Vec<TokenInfo>,
    },
    /// One token position passing through the whole model.
    Token {
        request_id: String,
        /// Position in the sequence, counting prompt tokens from 0.
        position: u32,
        phase: TokenPhase,
        /// The token at this position (the input the model read here).
        token: TokenInfo,
        /// One entry per visit, in execution order. Empty when tracing is off for this phase.
        visits: Vec<VisitTrace>,
        /// The model's real next-token distribution at this position, strongest first.
        next: Vec<Candidate>,
    },
    RequestEnd {
        request_id: String,
        prompt_tokens: u32,
        generated_tokens: u32,
        prompt_seconds: f32,
        generation_seconds: f32,
        finish_reason: FinishReason,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

/// How much the engine reports for a request. Reporting costs time; all of it can be switched off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LensOptions {
    /// Trace prompt tokens as well as generated ones.
    pub trace_prompt: bool,
    /// Candidates per visit for the logit lens; 0 turns it off (it is the costly part).
    pub logit_lens_top_k: u8,
    /// Candidates in the real next-token distribution.
    pub next_top_k: u8,
}

impl Default for LensOptions {
    fn default() -> Self {
        Self {
            trace_prompt: true,
            logit_lens_top_k: 3,
            next_top_k: 5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sampling {
    /// 0 means greedy.
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub request_id: String,
    /// Token ids to read, already templated.
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    #[serde(default)]
    pub sampling: Sampling,
    /// Generation stops after producing any of these ids (the id is not emitted as text).
    #[serde(default)]
    pub stop_ids: Vec<u32>,
    #[serde(default)]
    pub lens: LensOptions,
}

/// A role/content chat message, for [`Engine::render_chat`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Which visits of a layer an intervention applies to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PassFilter {
    /// Every visit of the layer.
    #[default]
    All,
    /// Only these passes (0-based) of a looped layer.
    Only(Vec<u8>),
}

/// A change to the running model. Interventions are applied in the order they were added and stay active until
/// removed; they apply to every request that starts after the change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Intervention {
    /// Never route to this expert: the router picks its top-k among the others.
    AblateExpert {
        layer: u16,
        expert: u16,
        #[serde(default)]
        passes: PassFilter,
    },
    /// Multiply one dimension of a site's activation by `factor` (0 switches the "neuron" off).
    ScaleDim {
        layer: u16,
        site: Site,
        dim: u32,
        factor: f32,
        #[serde(default)]
        passes: PassFilter,
    },
    /// Multiply a whole sublayer's contribution by `factor` (0 removes the sublayer). `site` must be
    /// `AttnOut` or `MlpOut`.
    ScaleSublayer {
        layer: u16,
        site: Site,
        factor: f32,
        #[serde(default)]
        passes: PassFilter,
    },
    /// Add `scale * direction` to a site's activation at every position. The direction is the unit vector of
    /// the unembedding row of `token` (steer towards that token) or an explicit vector of length `hidden_size`.
    Steer {
        layer: u16,
        site: Site,
        direction: SteerDirection,
        scale: f32,
        #[serde(default)]
        passes: PassFilter,
    },
    /// Run the looped core this many times instead of the model's own count (1..=num_passes).
    LoopPasses { passes: u8 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteerDirection {
    Token(u32),
    Vector(Vec<f32>),
}

/// An intervention with the handle the engine gave it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveIntervention {
    pub id: u64,
    #[serde(flatten)]
    pub intervention: Intervention,
}

/// One swappable operation and the implementations the backend has for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelSlot {
    /// The operation, e.g. `"matmul"`, `"expert_decode"`.
    pub op: String,
    pub active: String,
    pub available: Vec<String>,
}

/// A weight tensor as stored, for the weight browser.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    /// Storage format, e.g. `"bf16"`, `"nvfp4"`, `"mxfp8"`, `"f32"`.
    pub format: String,
    pub bytes: u64,
}

/// Summary statistics of a tensor or of a slice of it, computed on the decoded values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorStats {
    pub count: u64,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub rms: f32,
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("invalid request: {0}")]
    Invalid(String),
    #[error("not supported by this engine: {0}")]
    Unsupported(String),
    #[error("{0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, EngineError>;

/// What a finished request reports back to the caller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateSummary {
    pub generated: Vec<u32>,
    pub text: String,
    pub prompt_tokens: u32,
    pub finish_reason: FinishReason,
}

/// A running model that can be watched and changed.
///
/// `generate` blocks the calling thread and calls `sink` for every event, in order; returning
/// `ControlFlow::Break` from the sink cancels the request. Everything else is safe to call from other threads
/// while a request runs; changes take effect from the next request.
pub trait Engine: Send + Sync {
    fn info(&self) -> ModelInfo;

    fn tokenize(&self, text: &str) -> Result<Vec<TokenInfo>>;
    fn detokenize(&self, ids: &[u32]) -> Result<String>;
    /// Apply the model's chat template, ending with the assistant turn opened, and return the text to tokenize.
    fn render_chat(&self, messages: &[ChatMessage]) -> Result<String>;
    /// [`Engine::render_chat`] with the request's model settings (see [`ModelInfo::settings`]). A setting the
    /// model does not have is refused.
    fn render_chat_with(
        &self,
        messages: &[ChatMessage],
        settings: &ChatSettings,
    ) -> Result<String> {
        match settings.keys().next() {
            Some(name) => Err(EngineError::Unsupported(format!(
                "this model has no setting {name:?}"
            ))),
            None => self.render_chat(messages),
        }
    }
    /// Token ids that end an assistant turn.
    fn stop_ids(&self) -> Vec<u32>;

    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(LensEvent) -> ControlFlow<()>,
    ) -> Result<GenerateSummary>;

    fn interventions(&self) -> Vec<ActiveIntervention>;
    /// Validate and activate; returns the new intervention's id.
    fn add_intervention(&self, intervention: Intervention) -> Result<u64>;
    /// False when no intervention has that id.
    fn remove_intervention(&self, id: u64) -> bool;
    fn clear_interventions(&self);

    /// The activation at `site` of `visit` for token `position` of the most recent request (length
    /// `hidden_size`). Engines keep this for the last request only.
    fn read_activation(&self, visit: u16, site: Site, position: u32) -> Result<Vec<f32>>;

    fn kernels(&self) -> Vec<KernelSlot>;
    fn set_kernel(&self, op: &str, implementation: &str) -> Result<()>;

    fn tensors(&self) -> Vec<TensorInfo>;
    fn tensor_stats(&self, name: &str) -> Result<TensorStats>;
}

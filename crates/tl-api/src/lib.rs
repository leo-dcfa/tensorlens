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
    /// What this engine can do beyond the three sites: `"attention"` (attention patterns can be read),
    /// `"heads"` (a head can be scaled or ablated), `"patch"` (activations can be patched, and a patching
    /// sweep run between two prompts), `"logits"` (logits of the last request can be read), `"writes"`
    /// (the write lens: what each sublayer wrote, read as tokens).
    #[serde(default)]
    pub features: Vec<String>,
    /// The sparse autoencoders loaded for this model.
    #[serde(default)]
    pub dictionaries: Vec<DictionaryInfo>,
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

/// A token that a write pushes, with how much the write raises it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Written {
    pub token: TokenInfo,
    /// What the write adds to this token's logit, over what it adds to the average token of the
    /// vocabulary (a shift of every logit alike changes no probability).
    pub logit: f32,
    /// `logit` in units of the spread of what the write adds across the vocabulary: how far this token
    /// stands out from the rest. A write that is about a few tokens scores high, one that moves every
    /// logit a little does not, so this is the number to rank the writes of different layers by.
    pub standout: f32,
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
    /// The write lens: the tokens the attention sublayer's contribution raises most, strongest first.
    /// The contribution is read through the final norm's gain and the unembedding, at the scale the
    /// final norm would give the stream leaving this visit, and as what it adds over what this
    /// sublayer writes on an average token (which is large, the same everywhere, and would hide the
    /// rest). Empty unless the request asked for it ([`LensOptions::write_lens_top_k`]) and the engine
    /// lists `"writes"` among its features, and for a sublayer that wrote nothing.
    #[serde(default)]
    pub attn_writes: Vec<Written>,
    /// The same for the MLP sublayer's contribution.
    #[serde(default)]
    pub mlp_writes: Vec<Written>,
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
    /// Tokens per sublayer for the write lens ([`VisitTrace::attn_writes`]); 0 turns it off. It costs
    /// two more vocabulary products per visit.
    pub write_lens_top_k: u8,
}

impl Default for LensOptions {
    fn default() -> Self {
        Self {
            trace_prompt: true,
            logit_lens_top_k: 3,
            next_top_k: 5,
            write_lens_top_k: 0,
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
    /// Multiply one attention head's output by `factor` (0 ablates the head). It applies to what the head
    /// writes before the layer's output projection mixes the heads, at every position.
    ScaleHead {
        layer: u16,
        head: u16,
        factor: f32,
        #[serde(default)]
        passes: PassFilter,
    },
    /// Replace a site's activation at one token position by `values` (length `hidden_size`): an activation
    /// read from another run (activation patching), a mean over runs, or any vector.
    Patch {
        layer: u16,
        site: Site,
        position: u32,
        values: Vec<f32>,
        #[serde(default)]
        passes: PassFilter,
    },
    /// Multiply how strongly one feature of a dictionary (a sparse autoencoder) is present, at every
    /// position: the feature's activation is read off the dictionary's site, and `factor - 1` times that
    /// activation times the feature's decoder direction is added. 0 removes the feature, 1 changes nothing.
    ScaleFeature {
        dictionary: String,
        feature: u32,
        factor: f32,
    },
    /// Add `scale` times a feature's decoder direction (a unit vector) at the dictionary's site, at every
    /// position.
    SteerFeature {
        dictionary: String,
        feature: u32,
        scale: f32,
    },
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

/// The attention weights of one visit of the most recent request: for every head, how much each query
/// position read from each source position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttentionPattern {
    pub visit: u16,
    pub heads: u16,
    /// The query positions covered are `first_query..first_query + queries`.
    pub first_query: u32,
    pub queries: u32,
    /// Every query row covers source positions `0..sources`.
    pub sources: u32,
    /// `[head][query][source]`, row major. A row sums to 1; a source after its query is 0.
    pub weights: Vec<f32>,
}

/// What a patching sweep replaces, one cell at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchSite {
    /// The residual stream entering a layer, at one position: a `layers x positions` grid.
    ResidPre,
    /// What attention adds, at one position: a `layers x positions` grid.
    AttnOut,
    /// What the MLP adds, at one position: a `layers x positions` grid.
    MlpOut,
    /// One head's output, at every position: a `layers x heads` grid.
    Head,
}

/// Activation patching between two prompts.
///
/// The engine runs `source` and `target`, then runs `target` again once per cell with one activation
/// replaced by the one `source` had in the same place, and reports the metric each time. The metric is the
/// logit of `answer` at the last position, minus the logit of `wrong` when one is given. Interventions that
/// are active apply to every run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchRequest {
    /// The tokens of the run activations are taken from.
    pub source: Vec<u32>,
    /// The tokens of the run that is patched; as many as `source`.
    pub target: Vec<u32>,
    pub answer: u32,
    #[serde(default)]
    pub wrong: Option<u32>,
    pub sites: Vec<PatchSite>,
}

/// The metric after patching each cell of one site's grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchGrid {
    pub site: PatchSite,
    /// Layers.
    pub rows: u32,
    /// Positions, or heads for [`PatchSite::Head`].
    pub columns: u32,
    /// `[row][column]`, row major.
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchResult {
    /// The metric of the unpatched `source` run.
    pub source_metric: f32,
    /// The metric of the unpatched `target` run.
    pub target_metric: f32,
    /// One grid per requested site, in the order asked.
    pub grids: Vec<PatchGrid>,
}

/// One attention head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HeadRef {
    pub layer: u16,
    pub head: u16,
}

/// Path patching between two prompts: which heads matter to one later head, or to the output, directly.
///
/// For each sender head in turn, the target prompt is run with the sender's output replaced by the one it
/// had on `source`, but only along the direct path into the receiver: everything between the two is held
/// at what it was on the target run, so the receiver reads the stream as if only the sender had changed.
/// What the receiver then writes is put into an otherwise unchanged target run, and the metric is read as
/// in [`PatchRequest`]. With no receiver, the path is the sender straight to the output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathRequest {
    pub source: Vec<u32>,
    /// As many tokens as `source`.
    pub target: Vec<u32>,
    pub answer: u32,
    #[serde(default)]
    pub wrong: Option<u32>,
    /// The head the paths lead into; the output when absent.
    #[serde(default)]
    pub receiver: Option<HeadRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathResult {
    pub source_metric: f32,
    pub target_metric: f32,
    pub layers: u32,
    pub heads: u32,
    /// `[layer][head]`, row major: the metric with that sender patched along its path into the receiver.
    /// A head at or after the receiver's layer has no path into it and keeps the target's metric.
    pub values: Vec<f32>,
}

/// A direct logit attribution: one prompt, one position, the logit of `answer` minus the logit of `wrong`
/// when one is given. Interventions that are active apply to the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributeRequest {
    pub tokens: Vec<u32>,
    /// The position the logits are read at; the last one when absent.
    #[serde(default)]
    pub position: Option<u32>,
    pub answer: u32,
    #[serde(default)]
    pub wrong: Option<u32>,
}

/// How much each part of the model pushed the metric, directly: what it wrote to the stream, read through
/// the final norm (its scale held at this run's) and the output rows. `embed`, `constant`, every `attn`
/// and `mlp`, and `other` add up to `total`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attribution {
    pub position: u32,
    pub layers: u32,
    pub heads: u32,
    /// The metric as the model computes it.
    pub total: f32,
    /// The token (and position) embedding.
    pub embed: f32,
    /// The final norm's bias: the same whatever the prompt.
    pub constant: f32,
    /// What interventions added to the stream directly; 0 on an untouched model.
    pub other: f32,
    /// What each layer's attention wrote.
    pub attn: Vec<f32>,
    /// What each layer's MLP wrote.
    pub mlp: Vec<f32>,
    /// `[layer][head]`, row major: each head's share of its layer's `attn`.
    pub head: Vec<f32>,
    /// The share of each layer's `attn` that is the output projection's bias, not any head's.
    pub attn_bias: Vec<f32>,
}

/// A batch capture: for each prompt, one site's activation at its last token, at each layer named.
/// Interventions that are active apply to every run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureRequest {
    pub prompts: Vec<Vec<u32>>,
    pub site: Site,
    /// The layers to keep; all of them when empty.
    #[serde(default)]
    pub layers: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Capture {
    pub prompts: u32,
    /// The layers kept, in the order of `values`.
    pub layers: Vec<u16>,
    pub width: u32,
    /// `[prompt][layer][width]`, row major.
    pub values: Vec<f32>,
}

/// A sparse autoencoder (a dictionary of features) loaded for one site of one layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DictionaryInfo {
    pub name: String,
    pub layer: u16,
    pub site: Site,
    pub features: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureHit {
    pub feature: u32,
    pub activation: f32,
}

/// The features of a dictionary that fire on one token of the most recent request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureReading {
    pub dictionary: String,
    pub position: u32,
    /// How many features fire at all.
    pub active: u32,
    /// The share of the activation the dictionary rebuilds: 1 minus the squared error over the squared
    /// length of the (centred) activation.
    pub explained: f32,
    /// The strongest, strongest first.
    pub hits: Vec<FeatureHit>,
}

/// A text of the corpus on which a feature fires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureExample {
    pub tokens: Vec<u32>,
    /// The feature's activation on each token.
    pub activations: Vec<f32>,
}

/// What one feature of a dictionary does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureDetail {
    pub dictionary: String,
    pub feature: u32,
    /// The tokens whose logits the feature's decoder direction raises most, read straight through the
    /// final norm's gain and the output rows, with what it adds to each.
    pub promotes: Vec<(u32, f32)>,
    /// The tokens it lowers most.
    pub suppresses: Vec<(u32, f32)>,
    /// The corpus texts it fires on most, strongest first.
    pub examples: Vec<FeatureExample>,
    /// How many texts the corpus holds.
    pub corpus: u32,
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

    /// The attention weights of `visit` in the most recent request: every query position the engine kept,
    /// or only `position`.
    fn read_attention(&self, visit: u16, position: Option<u32>) -> Result<AttentionPattern> {
        let _ = (visit, position);
        Err(EngineError::Unsupported(
            "this engine does not expose attention patterns".to_string(),
        ))
    }

    /// The logits of `tokens` at `position` of the most recent request (the model's real output there).
    fn read_logits(&self, position: u32, tokens: &[u32]) -> Result<Vec<f32>> {
        let _ = (position, tokens);
        Err(EngineError::Unsupported(
            "this engine does not keep the logits of a request".to_string(),
        ))
    }

    /// Run an activation patching sweep between two prompts. It leaves the last request as it was.
    fn patch(&self, request: &PatchRequest) -> Result<PatchResult> {
        let _ = request;
        Err(EngineError::Unsupported(
            "this engine cannot patch activations between prompts".to_string(),
        ))
    }

    /// Path patching: every earlier head's effect on the metric through one receiver head, or straight
    /// to the output.
    fn path_patch(&self, request: &PathRequest) -> Result<PathResult> {
        let _ = request;
        Err(EngineError::Unsupported(
            "this engine does not support path patching".to_string(),
        ))
    }

    /// Attribution patching: the grids of [`Engine::patch`], estimated to first order from the target
    /// run's gradient (two forward passes and one backward pass, whatever the number of cells).
    fn patch_estimate(&self, request: &PatchRequest) -> Result<PatchResult> {
        let _ = request;
        Err(EngineError::Unsupported(
            "this engine does not support attribution patching".to_string(),
        ))
    }

    /// The features of `dictionary` that fire at `position` of the most recent request, the `top`
    /// strongest.
    fn read_features(&self, dictionary: &str, position: u32, top: u32) -> Result<FeatureReading> {
        let _ = (dictionary, position, top);
        Err(EngineError::Unsupported(
            "this engine has no sparse autoencoders".to_string(),
        ))
    }

    /// What one feature does: the tokens it promotes and suppresses and the `top` corpus texts it fires
    /// on most.
    fn feature(&self, dictionary: &str, feature: u32, top: u32) -> Result<FeatureDetail> {
        let _ = (dictionary, feature, top);
        Err(EngineError::Unsupported(
            "this engine has no sparse autoencoders".to_string(),
        ))
    }

    /// Run many prompts and keep one activation of each. It leaves the last request as it was.
    fn capture(&self, request: &CaptureRequest) -> Result<Capture> {
        let _ = request;
        Err(EngineError::Unsupported(
            "this engine cannot capture activations over a set of prompts".to_string(),
        ))
    }

    /// Split an answer's logit into what each layer and head pushed. It leaves the last request as it was.
    fn attribute(&self, request: &AttributeRequest) -> Result<Attribution> {
        let _ = request;
        Err(EngineError::Unsupported(
            "this engine cannot attribute a logit to its parts".to_string(),
        ))
    }

    fn kernels(&self) -> Vec<KernelSlot>;
    fn set_kernel(&self, op: &str, implementation: &str) -> Result<()>;

    fn tensors(&self) -> Vec<TensorInfo>;
    fn tensor_stats(&self, name: &str) -> Result<TensorStats>;
}

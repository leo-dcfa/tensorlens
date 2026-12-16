//! A deterministic stand-in for the real engine.
//!
//! [`MockEngine`] imitates Inkling 2 Mini's shape (24 layers, a three-pass looped core, 128 experts with 8 routed
//! per token) without any weights. Every number it reports is a seeded pseudo-random value, repeatable for a
//! given `(seed, position, visit)`, so the server, the CLI, the dashboard and the tests all have something stable
//! to watch while `tl-engine` is still being written.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tl_api::{
    ActiveIntervention, Candidate, ChatMessage, Engine, EngineError, ExpertHit, FinishReason,
    GenerateRequest, GenerateSummary, Intervention, KernelSlot, LensEvent, LensOptions, ModelInfo,
    PassFilter, Result, Site, SteerDirection, TensorInfo, TensorStats, TokenInfo, TokenPhase,
    VisitInfo, VisitStage, VisitTrace, Written,
};

/// Width of the residual stream.
pub const HIDDEN_SIZE: u32 = 2304;
/// Vocabulary size of the model the mock imitates.
pub const VOCAB_SIZE: u32 = 200_058;
/// Number of weight layers.
pub const NUM_LAYERS: u16 = 24;
/// Routed experts per MoE layer.
pub const NUM_EXPERTS: u16 = 128;
/// Experts each token is routed to.
pub const EXPERTS_PER_TOKEN: u16 = 8;
/// Attention heads.
pub const ATTENTION_HEADS: u16 = 24;
/// Context limit advertised by the mock.
pub const MAX_CONTEXT: u32 = 8192;
/// First layer of the looped core.
pub const CORE_START: u16 = 6;
/// One past the last layer of the looped core.
pub const CORE_END: u16 = 18;
/// Passes the model's own schedule runs the core.
pub const CORE_PASSES: u8 = 3;
/// Default per-token delay, so streaming is visible in a browser.
pub const DEFAULT_TOKEN_DELAY_MS: u64 = 30;
/// Name the mock reports.
pub const MODEL_NAME: &str = "inkling-2-mini-mock";

const SENTENCE: &str =
    "The quick brown fox jumps over the lazy dog and keeps running until the field ends.";
const EOS: &str = "<eos>";
const DECOYS: [&str; 12] = [
    " the", " and", " of", " to", " a", " in", " that", " it", " was", " for", " with", " on",
];

// ---------------------------------------------------------------------------------------------
// Deterministic noise
// ---------------------------------------------------------------------------------------------

/// SplitMix64. Small, fast and identical on every platform, which matters more here than statistical quality.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % n as u64) as u32
    }
}

/// Fold two values into one seed. Pairs are mixed with the golden ratio so neighbouring inputs differ wildly.
fn mix(a: u64, b: u64) -> u64 {
    let mut z = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(b ^ 0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^ (z >> 29)
}

/// FNV-1a, used to give a piece of text a stable fake token id.
fn hash_text(text: &str) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for byte in text.as_bytes() {
        h ^= *byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Stable fake id for one token piece. Id 0 is reserved, so the range is `1..VOCAB_SIZE`.
fn id_of(piece: &str) -> u32 {
    (hash_text(piece) % (VOCAB_SIZE as u64 - 1)) as u32 + 1
}

fn site_code(site: Site) -> u64 {
    match site {
        Site::ResidPre => 1,
        Site::AttnOut => 2,
        Site::MlpOut => 3,
    }
}

fn pass_matches(filter: &PassFilter, pass: u8) -> bool {
    match filter {
        PassFilter::All => true,
        PassFilter::Only(passes) => passes.contains(&pass),
    }
}

// ---------------------------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------------------------

/// Split text into whitespace-preserving pieces, the way a byte-pair tokenizer does: a word carries the
/// whitespace in front of it, so `"a b"` becomes `"a"` and `" b"`. Trailing whitespace is a piece of its own.
fn pieces(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_whitespace = false;
    for (index, ch) in text.char_indices() {
        if index == 0 {
            in_whitespace = ch.is_whitespace();
            continue;
        }
        if ch.is_whitespace() {
            if !in_whitespace {
                out.push(&text[start..index]);
                start = index;
                in_whitespace = true;
            }
        } else {
            in_whitespace = false;
        }
    }
    if text.len() > start {
        out.push(&text[start..]);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The schedule
// ---------------------------------------------------------------------------------------------

fn push_visit(out: &mut Vec<VisitInfo>, layer: u16, pass: u8, stage: VisitStage) {
    let visit = out.len() as u16;
    out.push(VisitInfo {
        visit,
        layer,
        pass,
        stage,
        // The mock marks every fourth layer as a sliding-window layer so the dashboard has something to show.
        local_attention: layer % 4 == 3,
    });
}

/// Build the visit schedule: prelude layers once, core layers `passes` times, coda layers once.
pub fn build_visits(passes: u8) -> Vec<VisitInfo> {
    let mut out = Vec::with_capacity(
        CORE_START as usize
            + (CORE_END - CORE_START) as usize * passes as usize
            + (NUM_LAYERS - CORE_END) as usize,
    );
    for layer in 0..CORE_START {
        push_visit(&mut out, layer, 0, VisitStage::Prelude);
    }
    for pass in 0..passes {
        for layer in CORE_START..CORE_END {
            push_visit(&mut out, layer, pass, VisitStage::Core);
        }
    }
    for layer in CORE_END..NUM_LAYERS {
        push_visit(&mut out, layer, 0, VisitStage::Coda);
    }
    out
}

fn build_info() -> ModelInfo {
    ModelInfo {
        name: MODEL_NAME.to_string(),
        architecture: "inkling2-mock".to_string(),
        backend: "mock".to_string(),
        hidden_size: HIDDEN_SIZE,
        vocab_size: VOCAB_SIZE,
        num_layers: NUM_LAYERS,
        visits: build_visits(CORE_PASSES),
        num_experts: NUM_EXPERTS,
        experts_per_token: EXPERTS_PER_TOKEN,
        attention_heads: ATTENTION_HEADS,
        max_context: MAX_CONTEXT,
        settings: vec![tl_api::ModelSetting {
            name: "reasoning_effort".to_string(),
            label: "thinking effort".to_string(),
            options: EFFORTS.iter().map(|level| level.to_string()).collect(),
            default: "high".to_string(),
        }],
        chat: true,
        features: vec!["writes".to_string()],
        dictionaries: Vec::new(),
    }
}

/// The mock's one chat setting, so clients can exercise settings without a real model.
const EFFORTS: [&str; 3] = ["low", "medium", "high"];

// ---------------------------------------------------------------------------------------------
// Engine state
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct LastRequest {
    seed: u64,
    positions: u32,
    visits: usize,
}

/// A worked-out trace before it becomes a [`VisitTrace`], so interventions can be applied in one place.
struct TraceParts {
    resid_norm: f32,
    attn_norm: f32,
    mlp_norm: f32,
}

/// Everything a trace needs that is the same for every visit of one token position.
struct TraceContext<'a> {
    seed: u64,
    position: u32,
    visits: &'a [VisitInfo],
    interventions: &'a [ActiveIntervention],
}

/// A deterministic engine with no weights behind it.
pub struct MockEngine {
    token_delay: Duration,
    /// The bytes behind each id. Bytes, not text: a token can be half of a character, and the engine is
    /// allowed to hand out a lossily-rendered partial sequence.
    tokens: Mutex<HashMap<u32, Vec<u8>>>,
    canned: Vec<u32>,
    stop: u32,
    info: ModelInfo,
    interventions: Mutex<Vec<ActiveIntervention>>,
    next_id: AtomicU64,
    kernels: Mutex<Vec<KernelSlot>>,
    last: Mutex<Option<LastRequest>>,
}

impl Default for MockEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MockEngine {
    /// A mock that sleeps [`DEFAULT_TOKEN_DELAY_MS`] per generated token.
    pub fn new() -> Self {
        Self::with_token_delay(DEFAULT_TOKEN_DELAY_MS)
    }

    /// A mock with a caller-chosen per-token delay. Tests use 0.
    pub fn with_token_delay(millis: u64) -> Self {
        let mut tokens: HashMap<u32, Vec<u8>> = HashMap::new();
        let mut canned = Vec::new();
        for piece in pieces(SENTENCE) {
            let id = id_of(piece);
            tokens.insert(id, piece.as_bytes().to_vec());
            canned.push(id);
        }
        let stop = id_of(EOS);
        tokens.insert(stop, EOS.as_bytes().to_vec());
        for piece in pieces(&DECOYS.join("")) {
            tokens.insert(id_of(piece), piece.as_bytes().to_vec());
        }
        Self {
            token_delay: Duration::from_millis(millis),
            tokens: Mutex::new(tokens),
            canned,
            stop,
            info: build_info(),
            interventions: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
            kernels: Mutex::new(vec![
                KernelSlot {
                    op: "matmul".to_string(),
                    active: "reference".to_string(),
                    available: vec!["reference".to_string(), "blocked".to_string()],
                },
                KernelSlot {
                    op: "expert_decode".to_string(),
                    active: "reference".to_string(),
                    available: vec!["reference".to_string()],
                },
            ]),
            last: Mutex::new(None),
        }
    }

    /// A mock whose whole answer is a list of raw byte pieces, so a caller can make a character that is split
    /// across two tokens (the case that used to truncate the stream) or a lone invalid byte.
    pub fn with_generated_bytes(millis: u64, pieces: Vec<Vec<u8>>) -> Self {
        let mut engine = Self::with_token_delay(millis);
        let mut canned = Vec::new();
        for (index, piece) in pieces.into_iter().enumerate() {
            // Ids from the top of the vocabulary, away from the hash-derived ones.
            let id = VOCAB_SIZE - 1 - index as u32;
            engine.register_bytes(id, piece);
            canned.push(id);
        }
        engine.canned = canned;
        engine
    }

    /// The ids of the canned answer, one per token.
    pub fn canned_ids(&self) -> Vec<u32> {
        self.canned.clone()
    }

    /// How many times the looped core runs right now.
    pub fn passes(&self) -> u8 {
        self.interventions
            .lock()
            .iter()
            .rev()
            .find_map(|active| match &active.intervention {
                Intervention::LoopPasses { passes } => Some((*passes).clamp(1, CORE_PASSES)),
                _ => None,
            })
            .unwrap_or(CORE_PASSES)
    }

    fn bytes_of(&self, id: u32) -> Option<Vec<u8>> {
        self.tokens.lock().get(&id).cloned()
    }

    fn token_info(&self, id: u32) -> TokenInfo {
        let text = self
            .bytes_of(id)
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_else(|| format!("<?{id}>"));
        TokenInfo { id, text }
    }

    fn register(&self, id: u32, text: &str) {
        self.register_bytes(id, text.as_bytes().to_vec());
    }

    fn register_bytes(&self, id: u32, bytes: Vec<u8>) {
        self.tokens.lock().entry(id).or_insert(bytes);
    }

    /// The id of the first piece of `text`, registering it.
    fn piece_id(&self, text: &str) -> u32 {
        let piece = pieces(text).first().copied().unwrap_or(text);
        let id = id_of(piece);
        self.register(id, piece);
        id
    }

    // -- traces ---------------------------------------------------------------------------------

    fn trace(
        &self,
        context: &TraceContext<'_>,
        visit: &VisitInfo,
        lens: &LensOptions,
        next_id: u32,
    ) -> VisitTrace {
        let visits = context.visits.len();
        let mut rng = Rng::new(mix(
            mix(context.seed, context.position as u64),
            (visit.visit as u64) << 8 | visit.layer as u64,
        ));
        let depth = visit.visit as f32 / (visits.max(2) - 1) as f32;
        // Norms grow with depth, the way a residual stream accumulates what the layers add to it.
        let mut parts = TraceParts {
            resid_norm: 1.2 + 26.0 * depth + rng.unit() * 0.8,
            attn_norm: 0.25 + 2.4 * rng.unit() * (0.6 + depth),
            mlp_norm: 0.4 + 3.2 * rng.unit() * (0.5 + depth),
        };
        let mut intervened = false;
        for active in context.interventions {
            match &active.intervention {
                Intervention::ScaleSublayer {
                    layer,
                    site,
                    factor,
                    passes,
                } if *layer == visit.layer && pass_matches(passes, visit.pass) => {
                    match site {
                        Site::AttnOut => parts.attn_norm *= factor,
                        Site::MlpOut => parts.mlp_norm *= factor,
                        Site::ResidPre => parts.resid_norm *= factor,
                    }
                    if (*factor - 1.0).abs() > f32::EPSILON {
                        intervened = true;
                    }
                }
                Intervention::ScaleDim {
                    layer,
                    factor,
                    passes,
                    ..
                } if *layer == visit.layer && pass_matches(passes, visit.pass) => {
                    if (*factor - 1.0).abs() > f32::EPSILON {
                        intervened = true;
                    }
                }
                Intervention::Steer {
                    layer,
                    scale,
                    passes,
                    ..
                } if *layer == visit.layer
                    && pass_matches(passes, visit.pass)
                    && scale.abs() > f32::EPSILON =>
                {
                    // A steering vector pushes the residual stream, so the mock shows it as a small bump.
                    parts.resid_norm *= 1.0 + 0.02 * scale.tanh();
                    intervened = true;
                }
                _ => {}
            }
        }
        let TraceParts {
            resid_norm,
            attn_norm,
            mlp_norm,
        } = parts;
        VisitTrace {
            visit: visit.visit,
            resid_norm,
            attn_norm,
            mlp_norm,
            experts: self.route(visit, context.interventions, &mut rng),
            lens: self.lens(&mut rng, visit, visits, next_id, lens.logit_lens_top_k),
            attn_writes: self.writes(&mut rng, depth, next_id, lens.write_lens_top_k, 0),
            mlp_writes: self.writes(&mut rng, depth, next_id, lens.write_lens_top_k, 5),
            intervened,
        }
    }

    /// The write lens of one sublayer: decoys early, and from the middle of the model on the token the
    /// model picks, written harder the deeper the visit. `offset` gives the two sublayers different decoys.
    fn writes(
        &self,
        rng: &mut Rng,
        depth: f32,
        next_id: u32,
        top_k: u8,
        offset: usize,
    ) -> Vec<Written> {
        let mut written: Vec<Written> = (0..(top_k as usize).min(DECOYS.len()))
            .map(|index| {
                let logit = 0.4 + 1.6 * rng.unit();
                Written {
                    token: self.token_info(self.piece_id(DECOYS[(index + offset) % DECOYS.len()])),
                    logit,
                    standout: 2.5 * logit,
                }
            })
            .collect();
        if depth > 0.5 {
            let logit = 2.0 + 9.0 * (depth - 0.5) * (0.6 + 0.8 * rng.unit());
            written.push(Written {
                token: self.token_info(next_id),
                logit,
                standout: 2.5 * logit,
            });
        }
        written.sort_by(|a, b| b.logit.total_cmp(&a.logit));
        written.truncate(top_k as usize);
        written
    }

    /// Pick `EXPERTS_PER_TOKEN` distinct experts, never one ablated for this layer and pass.
    fn route(
        &self,
        visit: &VisitInfo,
        interventions: &[ActiveIntervention],
        rng: &mut Rng,
    ) -> Vec<ExpertHit> {
        let ablated: Vec<u16> = interventions
            .iter()
            .filter_map(|active| match &active.intervention {
                Intervention::AblateExpert {
                    layer,
                    expert,
                    passes,
                } if *layer == visit.layer && pass_matches(passes, visit.pass) => Some(*expert),
                _ => None,
            })
            .collect();
        let mut pool: Vec<u16> = (0..NUM_EXPERTS)
            .filter(|expert| !ablated.contains(expert))
            .collect();
        if pool.is_empty() {
            return Vec::new();
        }
        let take = (EXPERTS_PER_TOKEN as usize).min(pool.len());
        // Partial Fisher-Yates: deterministic, distinct, no retry loop.
        for index in 0..take {
            let swap = index + rng.below((pool.len() - index) as u32) as usize;
            pool.swap(index, swap);
        }
        let chosen = &pool[..take];
        let mut weights: Vec<f32> = (0..take)
            .map(|index| (take - index) as f32 * (0.75 + 0.5 * rng.unit()))
            .collect();
        let total: f32 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= total;
        }
        let mut hits: Vec<ExpertHit> = chosen
            .iter()
            .zip(weights)
            .map(|(expert, weight)| ExpertHit {
                expert: *expert,
                weight,
            })
            .collect();
        hits.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        hits
    }

    /// The logit lens at one visit: noise early, the token the model actually picks late.
    fn lens(
        &self,
        rng: &mut Rng,
        visit: &VisitInfo,
        visits: usize,
        next_id: u32,
        top_k: u8,
    ) -> Vec<Candidate> {
        if top_k == 0 {
            return Vec::new();
        }
        let depth = (visit.visit as f32 + 1.0) / visits.max(1) as f32;
        let real = (0.03 + 0.94 * depth.powf(2.2) * (0.9 + 0.2 * rng.unit())).clamp(0.0, 0.985);
        let decoys = (top_k as usize - 1).min(DECOYS.len());
        let mut raw: Vec<(u32, f32)> = (0..decoys)
            .map(|index| {
                let id = self.piece_id(DECOYS[index % DECOYS.len()]);
                (id, 0.05 + rng.unit())
            })
            .collect();
        let decoy_total: f32 = raw.iter().map(|(_, weight)| *weight).sum();
        if decoy_total > 0.0 {
            for (_, weight) in &mut raw {
                *weight = *weight / decoy_total * (1.0 - real);
            }
        }
        let mut candidates: Vec<Candidate> = raw
            .into_iter()
            .map(|(id, prob)| Candidate {
                token: self.token_info(id),
                prob,
            })
            .collect();
        candidates.push(Candidate {
            token: self.token_info(next_id),
            prob: real,
        });
        candidates.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        candidates.truncate(top_k as usize);
        candidates
    }

    /// The model's real next-token distribution at a position.
    fn next_candidates(&self, seed: u64, position: u32, next_id: u32, top_k: u8) -> Vec<Candidate> {
        if top_k == 0 {
            return Vec::new();
        }
        let mut rng = Rng::new(mix(seed ^ 0xA5A5_5A5A, position as u64));
        let real = 0.55 + 0.38 * rng.unit();
        let decoys = (top_k as usize - 1).min(DECOYS.len());
        let mut raw: Vec<(u32, f32)> = (0..decoys)
            .map(|index| {
                let id = self.piece_id(DECOYS[(index + position as usize) % DECOYS.len()]);
                (id, 0.05 + rng.unit())
            })
            .collect();
        let total: f32 = raw.iter().map(|(_, weight)| *weight).sum();
        for (_, weight) in &mut raw {
            *weight = *weight / total * (1.0 - real);
        }
        let mut candidates: Vec<Candidate> = raw
            .into_iter()
            .map(|(id, prob)| Candidate {
                token: self.token_info(id),
                prob,
            })
            .collect();
        candidates.push(Candidate {
            token: self.token_info(next_id),
            prob: real,
        });
        candidates.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        candidates
    }

    fn traces(
        &self,
        context: &TraceContext<'_>,
        lens: &LensOptions,
        next_id: u32,
    ) -> Vec<VisitTrace> {
        context
            .visits
            .iter()
            .map(|visit| self.trace(context, visit, lens, next_id))
            .collect()
    }
}

impl Engine for MockEngine {
    fn info(&self) -> ModelInfo {
        // The visit schedule follows the active LoopPasses intervention, so a client that labels rows gets the
        // schedule its next request will run. Everything else is constant.
        let mut info = self.info.clone();
        info.visits = build_visits(self.passes());
        info
    }

    fn tokenize(&self, text: &str) -> Result<Vec<TokenInfo>> {
        Ok(pieces(text)
            .into_iter()
            .map(|piece| {
                let id = id_of(piece);
                self.register(id, piece);
                TokenInfo {
                    id,
                    text: piece.to_string(),
                }
            })
            .collect())
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String> {
        let tokens = self.tokens.lock();
        let mut bytes: Vec<u8> = Vec::new();
        for id in ids {
            match tokens.get(id) {
                Some(piece) => bytes.extend_from_slice(piece),
                // An unknown id decodes to visible angle brackets rather than being dropped.
                None => bytes.extend_from_slice(format!("<?{id}>").as_bytes()),
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn render_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let mut out = String::new();
        for message in messages {
            out.push_str("<|");
            out.push_str(&message.role);
            out.push_str("|>\n");
            out.push_str(&message.content);
            out.push('\n');
        }
        out.push_str("<|assistant|>\n");
        Ok(out)
    }

    fn render_chat_with(
        &self,
        messages: &[ChatMessage],
        settings: &tl_api::ChatSettings,
    ) -> Result<String> {
        let mut out = String::new();
        for (name, value) in settings {
            if name != "reasoning_effort" {
                return Err(EngineError::Unsupported(format!(
                    "this model has no setting {name:?}"
                )));
            }
            match value.as_str().filter(|level| EFFORTS.contains(level)) {
                Some(level) => out.push_str(&format!("<|effort|>{level}\n")),
                None => {
                    return Err(EngineError::Invalid(format!(
                        "reasoning_effort must be one of {}, got {value}",
                        EFFORTS.join(", ")
                    )))
                }
            }
        }
        out.push_str(&self.render_chat(messages)?);
        Ok(out)
    }

    fn stop_ids(&self) -> Vec<u32> {
        vec![self.stop]
    }

    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(LensEvent) -> ControlFlow<()>,
    ) -> Result<GenerateSummary> {
        if request.prompt.is_empty() {
            return Err(EngineError::Invalid("prompt must not be empty".to_string()));
        }
        let seed = request.sampling.seed.unwrap_or(0x5EED_1234);
        let interventions = self.interventions.lock().clone();
        let visits = build_visits(self.passes());
        let prompt: Vec<TokenInfo> = request
            .prompt
            .iter()
            .map(|id| self.token_info(*id))
            .collect();

        let mut planned: Vec<u32> = self
            .canned
            .iter()
            .copied()
            .take(usize::try_from(request.max_new_tokens).unwrap_or(usize::MAX))
            .collect();
        let mut finish = if planned.len() < self.canned.len() {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        if let Some(index) = planned.iter().position(|id| request.stop_ids.contains(id)) {
            planned.truncate(index);
            finish = FinishReason::Stop;
        }
        let positions = prompt.len() + planned.len();
        *self.last.lock() = Some(LastRequest {
            seed,
            positions: positions as u32,
            visits: visits.len(),
        });

        let start = Instant::now();
        if sink(LensEvent::RequestStart {
            request_id: request.request_id.clone(),
            prompt: prompt.clone(),
        })
        .is_break()
        {
            return Ok(GenerateSummary {
                generated: Vec::new(),
                text: String::new(),
                prompt_tokens: prompt.len() as u32,
                finish_reason: FinishReason::Cancelled,
            });
        }

        let next_id = |position: usize| -> u32 {
            if position + 1 < positions {
                if position + 1 < prompt.len() {
                    request.prompt[position + 1]
                } else {
                    planned[position + 1 - prompt.len()]
                }
            } else {
                self.stop
            }
        };

        if request.lens.trace_prompt {
            for (index, token) in prompt.iter().enumerate() {
                let following = next_id(index);
                let context = TraceContext {
                    seed,
                    position: index as u32,
                    visits: &visits,
                    interventions: &interventions,
                };
                let event = LensEvent::Token {
                    request_id: request.request_id.clone(),
                    position: index as u32,
                    phase: TokenPhase::Prompt,
                    token: token.clone(),
                    visits: self.traces(&context, &request.lens, following),
                    next: self.next_candidates(
                        seed,
                        index as u32,
                        following,
                        request.lens.next_top_k,
                    ),
                };
                if sink(event).is_break() {
                    return Ok(GenerateSummary {
                        generated: Vec::new(),
                        text: String::new(),
                        prompt_tokens: prompt.len() as u32,
                        finish_reason: FinishReason::Cancelled,
                    });
                }
            }
        }

        let mut generated: Vec<u32> = Vec::new();
        for (index, id) in planned.iter().enumerate() {
            if !self.token_delay.is_zero() {
                std::thread::sleep(self.token_delay);
            }
            let position = prompt.len() + index;
            let following = next_id(position);
            let context = TraceContext {
                seed,
                position: position as u32,
                visits: &visits,
                interventions: &interventions,
            };
            let event = LensEvent::Token {
                request_id: request.request_id.clone(),
                position: position as u32,
                phase: TokenPhase::Generated,
                token: self.token_info(*id),
                visits: self.traces(&context, &request.lens, following),
                next: self.next_candidates(
                    seed,
                    position as u32,
                    following,
                    request.lens.next_top_k,
                ),
            };
            generated.push(*id);
            if sink(event).is_break() {
                let text = self.detokenize(&generated)?;
                return Ok(GenerateSummary {
                    generated,
                    text,
                    prompt_tokens: prompt.len() as u32,
                    finish_reason: FinishReason::Cancelled,
                });
            }
        }

        let text = self.detokenize(&generated)?;
        let generation_seconds = start.elapsed().as_secs_f32();
        let _ = sink(LensEvent::RequestEnd {
            request_id: request.request_id.clone(),
            prompt_tokens: prompt.len() as u32,
            generated_tokens: generated.len() as u32,
            prompt_seconds: 0.0,
            generation_seconds,
            finish_reason: finish,
        });
        Ok(GenerateSummary {
            generated,
            text,
            prompt_tokens: prompt.len() as u32,
            finish_reason: finish,
        })
    }

    fn interventions(&self) -> Vec<ActiveIntervention> {
        self.interventions.lock().clone()
    }

    fn add_intervention(&self, intervention: Intervention) -> Result<u64> {
        validate(&intervention)?;
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.interventions
            .lock()
            .push(ActiveIntervention { id, intervention });
        Ok(id)
    }

    fn remove_intervention(&self, id: u64) -> bool {
        let mut active = self.interventions.lock();
        let before = active.len();
        active.retain(|entry| entry.id != id);
        active.len() != before
    }

    fn clear_interventions(&self) {
        self.interventions.lock().clear();
    }

    fn read_activation(&self, visit: u16, site: Site, position: u32) -> Result<Vec<f32>> {
        let last = (*self.last.lock()).ok_or_else(|| {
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
                "position {position} is out of range, the last request had {} positions",
                last.positions
            )));
        }
        let mut rng = Rng::new(mix(
            mix(last.seed, position as u64),
            (visit as u64) << 16 | site_code(site),
        ));
        Ok((0..HIDDEN_SIZE)
            .map(|dim| {
                let noise = (rng.unit() - 0.5) * 2.0;
                let spike = if rng.unit() > 0.985 { 6.0 } else { 0.0 };
                (noise + spike) * (1.0 + dim as f32 * 0.0005)
            })
            .collect())
    }

    fn kernels(&self) -> Vec<KernelSlot> {
        self.kernels.lock().clone()
    }

    fn set_kernel(&self, op: &str, implementation: &str) -> Result<()> {
        let mut slots = self.kernels.lock();
        let slot = slots
            .iter_mut()
            .find(|slot| slot.op == op)
            .ok_or_else(|| EngineError::Invalid(format!("unknown kernel op {op:?}")))?;
        if !slot.available.iter().any(|name| name == implementation) {
            return Err(EngineError::Invalid(format!(
                "kernel {op:?} has no implementation {implementation:?}, it has {:?}",
                slot.available
            )));
        }
        slot.active = implementation.to_string();
        Ok(())
    }

    fn tensors(&self) -> Vec<TensorInfo> {
        let width = u64::from(HIDDEN_SIZE);
        let vocab = u64::from(VOCAB_SIZE);
        vec![
            TensorInfo {
                name: "model.embed_tokens.weight".to_string(),
                shape: vec![vocab, width],
                format: "bf16".to_string(),
                bytes: vocab * width * 2,
            },
            TensorInfo {
                name: "lm_head.weight".to_string(),
                shape: vec![vocab, width],
                format: "bf16".to_string(),
                bytes: vocab * width * 2,
            },
            TensorInfo {
                name: "model.norm.weight".to_string(),
                shape: vec![width],
                format: "f32".to_string(),
                bytes: width * 4,
            },
            TensorInfo {
                name: "model.layers.6.self_attn.q_proj.weight".to_string(),
                shape: vec![width, width],
                format: "mxfp8".to_string(),
                bytes: width * width,
            },
            TensorInfo {
                name: "model.layers.6.mlp.experts.gate_proj.weight".to_string(),
                shape: vec![u64::from(NUM_EXPERTS), width, 896],
                format: "nvfp4".to_string(),
                bytes: u64::from(NUM_EXPERTS) * width * 896 / 2,
            },
        ]
    }

    fn tensor_stats(&self, name: &str) -> Result<TensorStats> {
        let tensor = self
            .tensors()
            .into_iter()
            .find(|tensor| tensor.name == name)
            .ok_or_else(|| EngineError::Invalid(format!("no tensor named {name:?}")))?;
        let mut rng = Rng::new(hash_text(name));
        let scale = 0.02 + rng.unit() * 0.2;
        Ok(TensorStats {
            count: tensor.shape.iter().product(),
            min: -scale * (2.0 + rng.unit()),
            max: scale * (2.0 + rng.unit()),
            mean: (rng.unit() - 0.5) * scale * 0.1,
            rms: scale * (0.6 + rng.unit() * 0.8),
        })
    }
}

/// Reject interventions an engine could never apply, so the server can answer 400 rather than pretend.
fn validate(intervention: &Intervention) -> Result<()> {
    let check_layer = |layer: u16| -> Result<()> {
        if layer >= NUM_LAYERS {
            return Err(EngineError::Invalid(format!(
                "layer {layer} is out of range, the model has {NUM_LAYERS} layers"
            )));
        }
        Ok(())
    };
    let check_passes = |passes: &PassFilter| -> Result<()> {
        if let PassFilter::Only(list) = passes {
            if list.is_empty() {
                return Err(EngineError::Invalid(
                    "pass filter must name at least one pass".to_string(),
                ));
            }
            if let Some(pass) = list.iter().find(|pass| **pass >= CORE_PASSES) {
                return Err(EngineError::Invalid(format!(
                    "pass {pass} is out of range, the core runs {CORE_PASSES} passes"
                )));
            }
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
            if *expert >= NUM_EXPERTS {
                return Err(EngineError::Invalid(format!(
                    "expert {expert} is out of range, layer {layer} has {NUM_EXPERTS} experts"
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
            if *dim >= HIDDEN_SIZE {
                return Err(EngineError::Invalid(format!(
                    "dim {dim} is out of range, the residual stream is {HIDDEN_SIZE} wide"
                )));
            }
            if !factor.is_finite() {
                return Err(EngineError::Invalid(
                    "scale factor must be a finite number".to_string(),
                ));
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
            if *site == Site::ResidPre {
                return Err(EngineError::Invalid(
                    "ScaleSublayer applies to attn_out or mlp_out, not resid_pre".to_string(),
                ));
            }
            if !factor.is_finite() {
                return Err(EngineError::Invalid(
                    "scale factor must be a finite number".to_string(),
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
            if !scale.is_finite() {
                return Err(EngineError::Invalid(
                    "steering scale must be a finite number".to_string(),
                ));
            }
            match direction {
                SteerDirection::Token(id) => {
                    if *id >= VOCAB_SIZE {
                        return Err(EngineError::Invalid(format!(
                            "token id {id} is out of range, the vocabulary has {VOCAB_SIZE} entries"
                        )));
                    }
                }
                SteerDirection::Vector(vector) => {
                    if vector.len() != HIDDEN_SIZE as usize {
                        return Err(EngineError::Invalid(format!(
                            "steering vector has {} entries, the residual stream is {HIDDEN_SIZE} wide",
                            vector.len()
                        )));
                    }
                }
            }
        }
        Intervention::LoopPasses { passes } => {
            if *passes == 0 || *passes > CORE_PASSES {
                return Err(EngineError::Invalid(format!(
                    "loop passes must be 1..={CORE_PASSES}, got {passes}"
                )));
            }
        }
        Intervention::ScaleHead { .. } | Intervention::Patch { .. } => {
            return Err(EngineError::Unsupported(
                "the mock engine has no heads to scale and no activations to patch".to_string(),
            ))
        }
        Intervention::ScaleFeature { .. } | Intervention::SteerFeature { .. } => {
            return Err(EngineError::Unsupported(
                "the mock engine has no sparse autoencoders".to_string(),
            ))
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(engine: &MockEngine, max_new_tokens: u32) -> GenerateSummary {
        let request = GenerateRequest {
            request_id: "test".to_string(),
            prompt: engine
                .tokenize("hello")
                .unwrap()
                .into_iter()
                .map(|token| token.id)
                .collect(),
            max_new_tokens,
            sampling: tl_api::Sampling::default(),
            stop_ids: engine.stop_ids(),
            lens: tl_api::LensOptions::default(),
        };
        let mut events = 0;
        let summary = engine
            .generate(&request, &mut |_event| {
                events += 1;
                ControlFlow::Continue(())
            })
            .unwrap();
        assert!(events > 0);
        summary
    }

    #[test]
    fn tokenizing_and_detokenizing_round_trips() {
        let engine = MockEngine::with_token_delay(0);
        for text in [
            "hello world",
            "  leading space",
            "trailing  ",
            "a\tb\nc",
            "",
        ] {
            let tokens = engine.tokenize(text).unwrap();
            let ids: Vec<u32> = tokens.iter().map(|token| token.id).collect();
            assert_eq!(engine.detokenize(&ids).unwrap(), text, "{text:?}");
            // The same text always maps to the same ids.
            let again: Vec<u32> = engine
                .tokenize(text)
                .unwrap()
                .iter()
                .map(|token| token.id)
                .collect();
            assert_eq!(ids, again);
        }
    }

    #[test]
    fn the_canned_answer_detokenizes_to_the_sentence() {
        let engine = MockEngine::with_token_delay(0);
        let summary = run(&engine, 100);
        assert_eq!(summary.text, SENTENCE);
        assert!(!summary.generated.is_empty());
    }

    #[test]
    fn a_character_can_be_split_across_tokens() {
        // The first byte of U+1F600, then the rest.
        let engine = MockEngine::with_generated_bytes(0, vec![vec![0xF0, 0x9F], vec![0x98, 0x80]]);
        let first = engine.canned[0];
        let split = engine.detokenize(&[first]).unwrap();
        assert!(
            split.ends_with('\u{FFFD}'),
            "the half character should render lossily, got {split:?}"
        );
        let summary = run(&engine, 10);
        assert_eq!(summary.text, "😀");
        assert_eq!(summary.generated.len(), 2);
    }

    #[test]
    fn a_lone_invalid_byte_stays_a_replacement_character() {
        let engine = MockEngine::with_generated_bytes(0, vec![vec![0xFF]]);
        let summary = run(&engine, 10);
        assert_eq!(summary.text, "\u{FFFD}");
    }

    #[test]
    fn the_reported_schedule_follows_the_loop_intervention() {
        let engine = MockEngine::with_token_delay(0);
        assert_eq!(engine.info().visits.len(), 48);
        engine
            .add_intervention(Intervention::LoopPasses { passes: 1 })
            .unwrap();
        let visits = engine.info().visits;
        assert_eq!(visits.len(), 24);
        assert_eq!(visits[CORE_START as usize].stage, VisitStage::Core);
        assert_eq!(visits[CORE_START as usize].pass, 0);
        assert_eq!(visits.last().unwrap().stage, VisitStage::Coda);
        assert_eq!(visits.last().unwrap().layer, NUM_LAYERS - 1);
    }

    #[test]
    fn an_ablated_expert_is_gone_from_its_layer_only() {
        let engine = MockEngine::with_token_delay(0);
        engine
            .add_intervention(Intervention::AblateExpert {
                layer: 7,
                expert: 11,
                passes: PassFilter::All,
            })
            .unwrap();
        let request = GenerateRequest {
            request_id: "test".to_string(),
            prompt: engine
                .tokenize("hi")
                .unwrap()
                .into_iter()
                .map(|token| token.id)
                .collect(),
            max_new_tokens: 1,
            sampling: tl_api::Sampling::default(),
            stop_ids: Vec::new(),
            lens: tl_api::LensOptions::default(),
        };
        let mut checked = 0;
        engine
            .generate(&request, &mut |event| {
                if let LensEvent::Token { visits, .. } = event {
                    for trace in visits {
                        if trace.visit < 6 + 12 * 3 {
                            let layer = if trace.visit < 6 {
                                trace.visit
                            } else {
                                6 + (trace.visit - 6) % 12
                            };
                            if layer == 7 {
                                assert_eq!(trace.experts.len(), 8);
                                assert!(!trace.experts.iter().any(|hit| hit.expert == 11));
                                checked += 1;
                            }
                        }
                    }
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        assert!(checked >= 3, "only {checked} layer-7 visits were checked");
    }
}

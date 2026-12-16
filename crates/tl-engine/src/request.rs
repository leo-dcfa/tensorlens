//! One request, from prompt to last token: the part of an engine that is the same for every model.
//!
//! A model supplies a [`Driver`] (run these tokens, give me the lens of these residuals) and a [`Shape`]
//! (sizes, tokenizer, visit list). [`run`] reads the prompt in chunks, generates token by token, emits the
//! lens events, samples, and keeps the site activations of the request for `read_activation`.

use std::ops::ControlFlow;

use anyhow::Result as AnyResult;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tl_api::{
    Candidate, EngineError, ExpertHit, FinishReason, GenerateRequest, GenerateSummary, LensEvent,
    Result, Sampling, Site, TokenInfo, TokenPhase, VisitInfo, VisitTrace, Written,
};

use crate::dense::model::WrittenToken;
use crate::engine::PROMPT_CHUNK;
use crate::inkling::lens;
use crate::inkling::model::ForwardOutput;
use crate::tokenizer::TokenizerFile;

/// The most token positions whose site activations are kept for `read_activation`.
pub const MAX_STORED_POSITIONS: u32 = 4096;

/// The most bytes of stored site activations (4 GiB).
pub const MAX_STORED_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// The three site activations of one visit, stored as `f16` bit patterns to halve their size.
type StoredSites = [Vec<u16>; 3];

/// What the last request left behind for `read_activation`.
pub(crate) struct LastRequest {
    positions: u32,
    visits: usize,
    width: usize,
    sites: Vec<StoredSites>,
}

/// What the request loop needs to know about the model it is running.
pub(crate) struct Shape<'a> {
    pub tokenizer: &'a TokenizerFile,
    pub vocabulary: usize,
    /// Width of the residual stream.
    pub width: usize,
    /// The visits this request runs, in order.
    pub visits: &'a [VisitInfo],
    /// Token ids that end the answer whatever the request says.
    pub stop_ids: &'a [u32],
    /// How many positions keep their site activations.
    pub stored_positions: usize,
}

/// One request's hold on a model.
pub(crate) trait Driver {
    /// Run `ids` after everything this request has read so far, recording every visit.
    fn forward(&mut self, ids: &[u32]) -> AnyResult<ForwardOutput>;

    /// The logit lens of `rows` positions at every visit: `residuals[visit]` is `rows x width`, the answer
    /// is `[position][visit]` candidates (empty when the lens could not be computed).
    fn lens(
        &mut self,
        residuals: &[Vec<f32>],
        rows: usize,
        top: usize,
    ) -> Vec<Vec<Vec<lens::LensCandidate>>>;

    /// The write lens of the `rows` positions a forward produced: `[position][visit]`, the `top` tokens
    /// attention raised most and then the MLP's. Empty for a model that has no write lens.
    fn writes(
        &mut self,
        _output: &ForwardOutput,
        _rows: usize,
        _top: usize,
    ) -> Vec<Vec<[Vec<WrittenToken>; 2]>> {
        Vec::new()
    }

    /// Called once when the request has run to its end, with the activations it leaves readable.
    fn finished(&mut self, last: Option<LastRequest>);
}

/// Refuse a request no model can run.
pub(crate) fn check(request: &GenerateRequest, max_context: usize) -> Result<()> {
    if request.prompt.is_empty() {
        return Err(EngineError::Invalid(
            "the prompt must not be empty".to_string(),
        ));
    }
    // Sampling parameters the trait's contract cannot honour are refused rather than quietly changed: a
    // nucleus of zero positions is not "keep the top token", it is a request the caller must spell out
    // (temperature 0) instead.
    let top_p = request.sampling.top_p;
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(EngineError::Invalid(format!(
            "top_p must be in (0, 1], got {top_p}"
        )));
    }
    let needed = request.prompt.len() + request.max_new_tokens as usize;
    if needed > max_context {
        return Err(EngineError::Invalid(format!(
            "the request needs {needed} tokens but the context limit is {max_context}"
        )));
    }
    Ok(())
}

/// Run a checked request to its end.
pub(crate) fn run(
    request: &GenerateRequest,
    sink: &mut dyn FnMut(LensEvent) -> ControlFlow<()>,
    shape: &Shape<'_>,
    driver: &mut dyn Driver,
) -> Result<GenerateSummary> {
    let prompt_len = request.prompt.len();
    let max_new = request.max_new_tokens as usize;
    let vocabulary = shape.vocabulary;
    let cancelled = || GenerateSummary {
        generated: Vec::new(),
        text: String::new(),
        prompt_tokens: prompt_len as u32,
        finish_reason: FinishReason::Cancelled,
    };
    let mut storage = SiteStorage::new(shape.visits.len(), shape.width, shape.stored_positions);
    // The previous request's activations stay readable until this one has produced its own.

    let prompt_tokens: Vec<TokenInfo> = request
        .prompt
        .iter()
        .map(|id| TokenInfo {
            id: *id,
            text: shape.tokenizer.piece(*id),
        })
        .collect();
    if sink(LensEvent::RequestStart {
        request_id: request.request_id.clone(),
        prompt: prompt_tokens.clone(),
    })
    .is_break()
    {
        return Ok(cancelled());
    }

    let mut sampler = Sampler::new(&request.sampling);
    let tracing_prompt = request.lens.trace_prompt;
    let lens_top = request.lens.logit_lens_top_k as usize;
    let next_top = request.lens.next_top_k as usize;
    let tops = Tops {
        lens: lens_top,
        writes: request.lens.write_lens_top_k as usize,
    };
    let started = std::time::Instant::now();
    // 1. Read the prompt, in chunks, emitting a traced position when asked for prompt tracing.
    let mut logits: Option<Vec<f32>> = None;
    let mut read = 0usize;
    while read < prompt_len {
        let end = (read + PROMPT_CHUNK).min(prompt_len);
        let chunk = &request.prompt[read..end];
        let output = driver.forward(chunk).map_err(internal)?;
        let rows = chunk.len();
        if tracing_prompt {
            let traces = traces(driver, shape, &output, rows, tops);
            for (position, visits) in traces.into_iter().enumerate() {
                let event = LensEvent::Token {
                    request_id: request.request_id.clone(),
                    position: (read + position) as u32,
                    phase: TokenPhase::Prompt,
                    token: prompt_tokens[read + position].clone(),
                    visits,
                    next: candidates(
                        &output.logits[position * vocabulary..(position + 1) * vocabulary],
                        next_top,
                        shape.tokenizer,
                    ),
                };
                if sink(event).is_break() {
                    return Ok(cancelled());
                }
            }
        }
        storage.push(&output, read)?;
        logits = Some(output.logits[(rows - 1) * vocabulary..].to_vec());
        read = end;
    }
    let prompt_seconds = started.elapsed().as_secs_f32();
    let generation_started = std::time::Instant::now();

    // 2. Generate, one token at a time, with the cached state.
    let mut generated: Vec<u32> = Vec::new();
    let mut finish = FinishReason::Length;
    let finite = |row: &[f32]| -> Result<()> {
        if row.iter().any(|value| value.is_nan()) {
            return Err(EngineError::Invalid(
                "the model's output is not a number: an active intervention drives the activations \
                 out of range"
                    .to_string(),
            ));
        }
        Ok(())
    };
    let first = logits.as_ref().expect("the prompt was read");
    finite(first)?;
    let mut next = sampler.pick(first);
    for (position, step) in (prompt_len..).zip(0..max_new) {
        if request.stop_ids.contains(&next) || shape.stop_ids.contains(&next) {
            finish = FinishReason::Stop;
            break;
        }
        let output = driver.forward(&[next]).map_err(internal)?;
        generated.push(next);
        storage.push(&output, position)?;
        let row = &output.logits[..vocabulary];
        finite(row)?;
        let traces = traces(driver, shape, &output, 1, tops);
        let event = LensEvent::Token {
            request_id: request.request_id.clone(),
            position: position as u32,
            phase: TokenPhase::Generated,
            token: TokenInfo {
                id: next,
                text: shape.tokenizer.piece(next),
            },
            visits: traces.into_iter().next().unwrap_or_default(),
            next: candidates(row, next_top, shape.tokenizer),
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
    let text = shape
        .tokenizer
        .decode(&generated)
        .unwrap_or_else(|_| String::new());
    let summary = GenerateSummary {
        generated,
        text,
        prompt_tokens: prompt_len as u32,
        finish_reason: finish,
    };
    driver.finished(storage.finish());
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

/// How many tokens a request wants from each reading of a visit.
#[derive(Clone, Copy)]
struct Tops {
    /// Candidates of the logit lens.
    lens: usize,
    /// Tokens per sublayer of the write lens.
    writes: usize,
}

/// The per-visit traces of the `rows` positions a forward produced.
fn traces(
    driver: &mut dyn Driver,
    shape: &Shape<'_>,
    output: &ForwardOutput,
    rows: usize,
    tops: Tops,
) -> Vec<Vec<VisitTrace>> {
    let lens_top = tops.lens;
    let written = if tops.writes > 0 {
        driver.writes(output, rows, tops.writes)
    } else {
        Vec::new()
    };
    let named = |tokens: &[WrittenToken]| -> Vec<Written> {
        tokens
            .iter()
            .map(|written| Written {
                token: TokenInfo {
                    id: written.id,
                    text: shape.tokenizer.piece(written.id),
                },
                logit: written.logit,
                standout: written.standout,
            })
            .collect()
    };
    let lens_candidates = if lens_top > 0 {
        let residuals: Vec<Vec<f32>> = output
            .visits
            .iter()
            .map(|record| record.resid_pre.clone())
            .collect();
        driver.lens(&residuals, rows, lens_top)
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
                                text: shape.tokenizer.piece(*id),
                            },
                            prob: *prob,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let [attn_writes, mlp_writes] = written
                .get(position)
                .and_then(|visits| visits.get(visit))
                .map(|[attention, mlp]| [named(attention), named(mlp)])
                .unwrap_or_default();
            row_traces.push(VisitTrace {
                visit: shape
                    .visits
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
                attn_writes,
                mlp_writes,
                intervened: record.intervened.get(position).copied().unwrap_or(false),
            });
        }
    }
    traces
}

/// One activation of the last request, for an engine's `read_activation`.
pub(crate) fn read_activation(
    last: Option<&LastRequest>,
    visit: u16,
    site: Site,
    position: u32,
) -> Result<Vec<f32>> {
    let last = last.ok_or_else(|| {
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
            "position {position} is out of range, the last request kept {} positions",
            last.positions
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

/// The site activations of the last request, kept as `f16` and bounded in size.
pub(crate) struct SiteStorage {
    visits: usize,
    width: usize,
    /// Positions kept (never more than `cap`).
    positions: usize,
    /// Positions received, capped only by the request: the order check uses this, so a request longer than
    /// the cap keeps running (it just stops storing).
    received: usize,
    /// How many positions may be kept.
    cap: usize,
    resid: Vec<Vec<u16>>,
    attn: Vec<Vec<u16>>,
    mlp: Vec<Vec<u16>>,
    bytes: usize,
}

impl SiteStorage {
    pub(crate) fn new(visits: usize, width: usize, cap: usize) -> Self {
        Self {
            visits,
            width,
            positions: 0,
            received: 0,
            cap,
            resid: vec![Vec::new(); visits],
            attn: vec![Vec::new(); visits],
            mlp: vec![Vec::new(); visits],
            bytes: 0,
        }
    }

    /// Append one forward's site activations, starting at sequence position `offset`.
    pub(crate) fn push(&mut self, output: &ForwardOutput, offset: usize) -> Result<()> {
        let rows = output
            .visits
            .first()
            .map(|record| record.resid_norm.len())
            .unwrap_or(0);
        // The order check is against what the request has *received*, not what has been kept: once the cap
        // is full a long request keeps calling with new offsets, which are perfectly in order.
        if offset != self.received {
            return Err(EngineError::Invalid(format!(
                "site storage received position {offset} out of order (expected {})",
                self.received
            )));
        }
        self.received = offset + rows;
        // Keep the first `cap` positions and stop; the request itself is unaffected.
        let room = self.cap.saturating_sub(self.positions);
        let bytes_per_position = self.visits * self.width * 3 * std::mem::size_of::<u16>();
        let by_bytes = MAX_STORED_BYTES
            .saturating_sub(self.bytes)
            .checked_div(bytes_per_position.max(1))
            .unwrap_or(0);
        let keep = rows.min(room).min(by_bytes);
        if keep == 0 {
            return Ok(());
        }
        for (visit, record) in output.visits.iter().enumerate() {
            for (slot, values) in [
                (&mut self.resid, &record.resid_pre),
                (&mut self.attn, &record.attn_out),
                (&mut self.mlp, &record.mlp_out),
            ] {
                slot[visit].extend(
                    values[..keep * self.width]
                        .iter()
                        .map(|value| half::f16::from_f32(*value).to_bits()),
                );
            }
        }
        self.positions += keep;
        self.bytes += keep * bytes_per_position;
        Ok(())
    }

    pub(crate) fn finish(self) -> Option<LastRequest> {
        if self.positions == 0 {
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
pub(crate) fn candidates(logits: &[f32], k: usize, tokenizer: &TokenizerFile) -> Vec<Candidate> {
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
                text: tokenizer.piece(id),
            },
            prob: (value - max).exp() / mass,
        })
        .collect()
}

/// Sampling from a soft-capped logit row.
pub(crate) struct Sampler {
    temperature: f32,
    top_p: f32,
    rng: Option<StdRng>,
}

impl Sampler {
    pub(crate) fn new(sampling: &Sampling) -> Self {
        let temperature = if sampling.temperature.is_finite() && sampling.temperature > 0.0 {
            sampling.temperature
        } else {
            0.0
        };
        // `generate` refuses anything outside (0, 1]; this keeps the sampler sane when it is built directly.
        let top_p = if sampling.top_p.is_finite() && sampling.top_p > 0.0 {
            sampling.top_p.min(1.0)
        } else {
            1.0
        };
        Self {
            temperature,
            top_p,
            // A caller who gives no seed gets a fresh draw from the OS, so "sample it again" really samples
            // again; a caller who gives one gets the same sequence every time.
            rng: (temperature > 0.0)
                .then(|| StdRng::seed_from_u64(sampling.seed.unwrap_or_else(rand::random))),
        }
    }

    /// The next token id.
    pub(crate) fn pick(&mut self, logits: &[f32]) -> u32 {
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

pub(crate) fn internal(error: anyhow::Error) -> EngineError {
    EngineError::Internal(format!("{error:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::layer::VisitRecord;
    use crate::inkling::model::ForwardOutput;

    /// A forward output with `visits` visits of `rows` positions of width `width`, whose residuals carry the
    /// absolute position so the stored window can be checked.
    fn output(visits: usize, rows: usize, width: usize, first_position: usize) -> ForwardOutput {
        let records = (0..visits)
            .map(|_| VisitRecord {
                resid_norm: vec![0.0; rows],
                attn_norm: vec![0.0; rows],
                mlp_norm: vec![0.0; rows],
                resid_pre: (0..rows)
                    .flat_map(|row| {
                        let value = (first_position + row) as f32;
                        std::iter::repeat_n(value, width)
                    })
                    .collect(),
                attn_out: vec![1.0; rows * width],
                mlp_out: vec![2.0; rows * width],
                experts: vec![Vec::new(); rows],
                intervened: vec![false; rows],
                closed_blocks: 0,
                sublayers: None,
            })
            .collect();
        ForwardOutput {
            hidden: Vec::new(),
            logits: Vec::new(),
            visits: records,
        }
    }

    #[test]
    fn site_storage_keeps_the_first_positions() {
        let mut storage = SiteStorage::new(2, 4, MAX_STORED_POSITIONS as usize);
        // Two pushes that together run past the 4096-position cap: the first 4096 positions are kept and
        // the rest are dropped, rather than the whole request being discarded.
        storage.push(&output(2, 3000, 4, 0), 0).unwrap();
        storage.push(&output(2, 2000, 4, 3000), 3000).unwrap();
        // A push past a full storage is still in order and must be accepted (it keeps nothing).
        storage.push(&output(2, 1, 4, 5000), 5000).unwrap();
        let last = storage.finish().expect("the first positions are kept");
        assert_eq!(last.positions, MAX_STORED_POSITIONS);
        assert_eq!(last.sites[0][0].len(), MAX_STORED_POSITIONS as usize * 4);
        // The last kept position is 4095, so a read at 4095 is inside the window and 4096 is not.
        let tail = &last.sites[0][0][(MAX_STORED_POSITIONS as usize - 1) * 4..];
        // The marker is the absolute position, stored as f16 (so 4095 rounds to the nearest f16).
        assert_eq!(tail[0], half::f16::from_f32(4095.0).to_bits());
        // A request that never produced a token keeps nothing, and `read_activation` says so.
        let empty = SiteStorage::new(2, 4, MAX_STORED_POSITIONS as usize).finish();
        assert!(empty.is_none());
    }

    #[test]
    fn site_storage_accepts_a_long_request_past_its_cap() {
        // A tiny cap driven the way generation drives it: one row at a time, far past the cap.
        let mut storage = SiteStorage::new(2, 4, 8);
        for position in 0..64 {
            storage
                .push(&output(2, 1, 4, position), position)
                .unwrap_or_else(|error| panic!("push at {position} failed: {error}"));
        }
        let last = storage.finish().expect("the first positions are kept");
        assert_eq!(last.positions, 8);
        assert_eq!(last.sites[0][0].len(), 8 * 4);
        // Out-of-order input is still refused.
        let mut storage = SiteStorage::new(2, 4, 8);
        storage.push(&output(2, 1, 4, 0), 0).unwrap();
        assert!(storage.push(&output(2, 1, 4, 0), 2).is_err());
    }

    #[test]
    fn sampling_without_a_seed_draws_a_fresh_stream() {
        // Compare long runs, not one draw: two independent streams agreeing on 32 consecutive draws is a
        // 64^-32 event, while a single draw agrees about once in 64.
        let sampler = |seed: Option<u64>| {
            Sampler::new(&Sampling {
                temperature: 1.0,
                top_p: 1.0,
                seed,
            })
        };
        let logits: Vec<f32> = (0..64).map(|index| index as f32 * 0.01).collect();
        let draw =
            |sampler: &mut Sampler| (0..32).map(|_| sampler.pick(&logits)).collect::<Vec<_>>();
        let mut a = sampler(None);
        let mut b = sampler(None);
        assert_ne!(draw(&mut a), draw(&mut b), "two unseeded streams agreed");
        // A seed reproduces the whole stream.
        let mut c = sampler(Some(11));
        let mut d = sampler(Some(11));
        assert_eq!(draw(&mut c), draw(&mut d));
    }
}

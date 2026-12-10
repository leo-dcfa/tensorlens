//! Activation patching between two prompts.
//!
//! Run a source prompt and a target prompt of the same length. Then, one cell at a time, run the target
//! again with a single activation replaced by the one the source run had in the same place, and see how
//! far the answer moves. A cell that moves it a lot carries what differs between the two prompts.
//!
//! A patch at layer `L` cannot change anything before `L`, so each cell restarts from the target run's
//! stream entering `L` instead of from the tokens.

use rayon::prelude::*;
use tl_api::{EngineError, PatchGrid, PatchRequest, PatchResult, PatchSite, Result};

use crate::dense::changes::{LayerChange, Op};
use crate::dense::model::DenseModel;
use crate::request::internal;

/// The most tokens a sweep reads: a sweep runs the model once per layer and position.
pub const MAX_SWEEP_TOKENS: usize = 256;

/// One recorded run: per layer, each site for every position.
pub(crate) struct Run {
    pub resid: Vec<Vec<f32>>,
    pub attn: Vec<Vec<f32>>,
    pub mlp: Vec<Vec<f32>>,
    pub mix: Vec<Vec<f32>>,
    /// Per layer, the attention weights: position `p` takes `heads * (p + 1)` values.
    pub weights: Vec<Vec<f32>>,
    /// The stream leaving the last layer.
    pub last: Vec<f32>,
    pub metric: f32,
}

fn invalid<T>(message: String) -> Result<T> {
    Err(EngineError::Invalid(message))
}

/// What the sweep measures.
pub(crate) struct Metric<'a> {
    pub model: &'a DenseModel,
    pub answer: u32,
    pub wrong: Option<u32>,
}

impl Metric<'_> {
    /// The metric of a stream leaving the last layer (`rows x hidden`), read at its last position.
    pub(crate) fn of(&self, x: &[f32]) -> Result<f32> {
        let width = self.model.spec.hidden;
        let hidden = self.model.final_state(&x[x.len() - width..]);
        let mut tokens = vec![self.answer];
        tokens.extend(self.wrong);
        let logits = self.model.logits_of(&hidden, &tokens).map_err(internal)?;
        Ok(logits[0] - logits.get(1).copied().unwrap_or(0.0))
    }
}

pub(crate) fn record(
    model: &DenseModel,
    ids: &[u32],
    base: &[Option<LayerChange>],
    metric: &Metric<'_>,
) -> Result<Run> {
    let mut x = model.embed_sequence(ids).map_err(internal)?;
    let mut state = model.new_state();
    let (visits, attention) = model.run_layers(0, &mut x, ids.len(), &mut state, base, true);
    if !metric.of(&x)?.is_finite() {
        return invalid(
            "the metric is not a finite number: an active intervention drives the activations out of \
             range"
                .to_string(),
        );
    }
    let (mut resid, mut attn, mut mlp) = (Vec::new(), Vec::new(), Vec::new());
    for visit in visits {
        resid.push(visit.resid_pre);
        attn.push(visit.attn_out);
        mlp.push(visit.mlp_out);
    }
    let (mut mix, mut weights) = (Vec::new(), Vec::new());
    for record in attention {
        mix.push(record.mix);
        weights.push(record.weights);
    }
    Ok(Run {
        resid,
        attn,
        mlp,
        mix,
        weights,
        metric: metric.of(&x)?,
        last: x,
    })
}

/// Refuse a request the sweep cannot run.
pub(crate) fn check(model: &DenseModel, request: &PatchRequest) -> Result<()> {
    let spec = &model.spec;
    let rows = request.source.len();
    if rows == 0 {
        return invalid("the prompts must not be empty".to_string());
    }
    if request.target.len() != rows {
        return invalid(format!(
            "the two prompts must have as many tokens as each other, so that a position means the same \
             in both: the source has {rows}, the target {}",
            request.target.len()
        ));
    }
    if rows > MAX_SWEEP_TOKENS.min(spec.max_context) {
        return invalid(format!(
            "a patching sweep reads at most {} tokens, the prompts have {rows}",
            MAX_SWEEP_TOKENS.min(spec.max_context)
        ));
    }
    let outside = request
        .source
        .iter()
        .chain(&request.target)
        .chain([&request.answer])
        .chain(&request.wrong)
        .find(|token| **token as usize >= spec.vocabulary);
    if let Some(token) = outside {
        return invalid(format!(
            "token {token} is out of range, the vocabulary has {} entries",
            spec.vocabulary
        ));
    }
    if request.sites.is_empty() {
        return invalid("name at least one site to patch".to_string());
    }
    let mut seen = std::collections::HashSet::new();
    if let Some(site) = request.sites.iter().find(|site| !seen.insert(**site)) {
        return invalid(format!("the site {site:?} is named twice"));
    }
    Ok(())
}

/// The most work one exact sweep may be, in runs x tokens x layers x width squared: about a quarter of
/// an hour on a laptop CPU. A sweep cannot be stopped once it runs, and it holds the engine.
const MAX_SWEEP_WORK: f64 = 1e13;

/// Refuse a sweep of `runs` forward passes over `rows` tokens that would hold the engine too long.
pub(crate) fn budget(model: &DenseModel, runs: usize, rows: usize) -> Result<()> {
    let spec = &model.spec;
    let work = runs as f64 * rows as f64 * spec.layers as f64 * (spec.hidden as f64).powi(2);
    if work > MAX_SWEEP_WORK {
        return invalid(format!(
            "this sweep is {runs} runs of {rows} tokens, about {:.0} times what one request may hold \
             the engine for: shorten the prompts, name fewer sites, or ask for the estimate",
            (work / MAX_SWEEP_WORK).ceil()
        ));
    }
    Ok(())
}

/// Run the sweep. `base` is the active interventions, compiled: they apply to every run.
pub fn sweep(
    model: &DenseModel,
    request: &PatchRequest,
    base: &[Option<LayerChange>],
) -> Result<PatchResult> {
    check(model, request)?;
    let spec = &model.spec;
    let rows = request.source.len();
    let runs: usize = request
        .sites
        .iter()
        .map(|site| match site {
            PatchSite::Head => spec.layers * spec.heads,
            _ => spec.layers * rows,
        })
        .sum();
    budget(model, runs, rows)?;
    let metric = Metric {
        model,
        answer: request.answer,
        wrong: request.wrong,
    };
    let source = record(model, &request.source, base, &metric)?;
    let target = record(model, &request.target, base, &metric)?;
    let width = spec.hidden;
    let head_size = spec.head_size();
    let row = |values: &[f32], position: usize| values[position * width..][..width].to_vec();

    let cell = |site: PatchSite, layer: usize, column: usize| -> Result<f32> {
        let mut changes: Vec<Option<LayerChange>> = if base.is_empty() {
            vec![None; spec.layers]
        } else {
            base.to_vec()
        };
        let slot = changes[layer].get_or_insert_with(LayerChange::default);
        // The recorded stream entering the layer already carries the layer's own changes to it.
        slot.resid.clear();
        let mut x = target.resid[layer].clone();
        let set = |position: usize, values: Vec<f32>| Op::Set {
            position,
            start: 0,
            values,
        };
        match site {
            PatchSite::ResidPre => x[column * width..][..width]
                .copy_from_slice(&source.resid[layer][column * width..][..width]),
            PatchSite::AttnOut => slot
                .attn
                .push(set(column, row(&source.attn[layer], column))),
            PatchSite::MlpOut => slot.mlp.push(set(column, row(&source.mlp[layer], column))),
            PatchSite::Head => {
                let start = column * head_size;
                for position in 0..rows {
                    slot.mix.push(Op::Set {
                        position,
                        start,
                        values: source.mix[layer][position * width + start..][..head_size].to_vec(),
                    });
                }
            }
        }
        let mut state = model.new_state();
        model.run_layers(layer, &mut x, rows, &mut state, &changes, false);
        metric.of(&x)
    };

    let mut grids = Vec::with_capacity(request.sites.len());
    for site in &request.sites {
        let columns = match site {
            PatchSite::Head => spec.heads,
            PatchSite::ResidPre | PatchSite::AttnOut | PatchSite::MlpOut => rows,
        };
        let values = (0..spec.layers * columns)
            .into_par_iter()
            .map(|index| cell(*site, index / columns, index % columns))
            .collect::<Result<Vec<f32>>>()?;
        grids.push(PatchGrid {
            site: *site,
            rows: spec.layers as u32,
            columns: columns as u32,
            values,
        });
    }
    Ok(PatchResult {
        source_metric: source.metric,
        target_metric: target.metric,
        grids,
    })
}

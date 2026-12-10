//! Path patching: the effect of one head on the answer through one later head, or straight to the output.
//!
//! Activation patching says a head matters. It does not say how: its output may be read by the output
//! directly, or by a later head that does the work. Path patching separates the two. The sender's output
//! is replaced by what it was on the source prompt, but the change is let through along one path only:
//!
//! - to the output: every other part of the model keeps what it wrote on the target run, so the stream
//!   leaving the last layer differs by exactly what the sender wrote;
//! - to a receiver head: the receiver reads the target's stream plus the sender's change, nothing between
//!   the two reacts to it, and what the receiver then writes is put into the target run, where everything
//!   after the receiver is free to react.
//!
//! A large effect on a path is a connection between two heads: an edge of the circuit.

use rayon::prelude::*;
use tl_api::{EngineError, PatchRequest, PathRequest, PathResult, Result};

use crate::dense::changes::{LayerChange, Op};
use crate::dense::model::DenseModel;
use crate::dense::patch::{check, record, Metric};

/// Run the sweep over every sender. `base` is the active interventions, compiled: they apply to every run.
pub fn sweep(
    model: &DenseModel,
    request: &PathRequest,
    base: &[Option<LayerChange>],
) -> Result<PathResult> {
    check(
        model,
        &PatchRequest {
            source: request.source.clone(),
            target: request.target.clone(),
            answer: request.answer,
            wrong: request.wrong,
            sites: vec![tl_api::PatchSite::Head],
        },
    )?;
    let spec = &model.spec;
    let (layers, heads) = (spec.layers, spec.heads);
    crate::dense::patch::budget(model, layers * heads, request.source.len())?;
    let receiver = request
        .receiver
        .map(|head| (head.layer as usize, head.head as usize));
    if let Some((layer, head)) = receiver {
        if layer >= layers || head >= heads {
            return Err(EngineError::Invalid(format!(
                "head {head} of layer {layer} is out of range, the model has {layers} layers of {heads} \
                 heads"
            )));
        }
    }
    let rows = request.source.len();
    let width = spec.hidden;
    let head_size = spec.head_size();
    let metric = Metric {
        model,
        answer: request.answer,
        wrong: request.wrong,
    };
    let source = record(model, &request.source, base, &metric)?;
    let target = record(model, &request.target, base, &metric)?;
    let change_of = |layer: usize| base.get(layer).and_then(Option::as_ref);

    // What the stream gains, at every position, when one sender writes what it wrote on the source.
    let written = |layer: usize, head: usize| -> Vec<f32> {
        let mut mix = target.mix[layer].clone();
        let start = head * head_size;
        for position in 0..rows {
            let at = position * width + start;
            mix[at..at + head_size].copy_from_slice(&source.mix[layer][at..at + head_size]);
        }
        let mut out = model.layers[layer].attention_out.apply(&mix, rows);
        if let Some(change) = change_of(layer) {
            change.apply_attn(&mut out, rows, width, 0);
        }
        for (value, before) in out.iter_mut().zip(&target.attn[layer]) {
            *value -= before;
        }
        out
    };

    let cell = |layer: usize, head: usize| -> Result<f32> {
        let Some((to_layer, to_head)) = receiver else {
            let mut x = target.last.clone();
            for (value, change) in x.iter_mut().zip(&written(layer, head)) {
                *value += change;
            }
            return metric.of(&x);
        };
        if layer >= to_layer {
            return Ok(target.metric);
        }
        // The receiver reads the target's stream with only the sender's change added.
        let mut read = target.resid[to_layer].clone();
        for (value, change) in read.iter_mut().zip(&written(layer, head)) {
            *value += change;
        }
        let mut mix = model.head_outputs(to_layer, &read, rows);
        if let Some(change) = change_of(to_layer) {
            change.apply_mix(&mut mix, rows, width, 0);
        }
        // Put what the receiver now writes into the target run, and let the rest react.
        let mut changes: Vec<Option<LayerChange>> = if base.is_empty() {
            vec![None; layers]
        } else {
            base.to_vec()
        };
        let slot = changes[to_layer].get_or_insert_with(LayerChange::default);
        // The recorded stream entering the layer already carries the layer's own changes to it.
        slot.resid.clear();
        let start = to_head * head_size;
        for position in 0..rows {
            slot.mix.push(Op::Set {
                position,
                start,
                values: mix[position * width + start..][..head_size].to_vec(),
            });
        }
        let mut x = target.resid[to_layer].clone();
        let mut state = model.new_state();
        model.run_layers(to_layer, &mut x, rows, &mut state, &changes, false);
        metric.of(&x)
    };

    let values = (0..layers * heads)
        .into_par_iter()
        .map(|index| cell(index / heads, index % heads))
        .collect::<Result<Vec<f32>>>()?;
    Ok(PathResult {
        source_metric: source.metric,
        target_metric: target.metric,
        layers: layers as u32,
        heads: heads as u32,
        values,
    })
}

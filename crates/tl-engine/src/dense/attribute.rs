//! Direct logit attribution: which parts of the model pushed an answer's logit, and by how much.
//!
//! The stream leaving the last layer is a sum: the embedding, plus what every layer's attention and MLP
//! wrote. The logit is the final layer norm of that sum times the answer's output row. With the norm's
//! scale held at what it was in this run, the logit is linear in the stream, so it splits exactly into one
//! number per part. What a head wrote is its own slice of the attention's mix through the output
//! projection, so attention splits further into heads.
//!
//! This is the direct effect only: what a part wrote that the read-out sees. A part that matters because a
//! later part reads it shows up under the later part; patching measures the whole effect.

use tl_api::{AttributeRequest, Attribution, EngineError, Result};

use crate::dense::changes::LayerChange;
use crate::dense::model::DenseModel;
use crate::dense::patch::MAX_SWEEP_TOKENS;
use crate::request::internal;

fn invalid<T>(message: String) -> Result<T> {
    Err(EngineError::Invalid(message))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Attribute the logit of `answer` (minus `wrong`) at one position. `base` is the active interventions,
/// compiled: they apply to the run.
pub fn attribute(
    model: &DenseModel,
    request: &AttributeRequest,
    base: &[Option<LayerChange>],
) -> Result<Attribution> {
    let spec = &model.spec;
    let rows = request.tokens.len();
    if rows == 0 {
        return invalid("the prompt must not be empty".to_string());
    }
    if rows > MAX_SWEEP_TOKENS.min(spec.max_context) {
        return invalid(format!(
            "attribution reads at most {} tokens, the prompt has {rows}",
            MAX_SWEEP_TOKENS.min(spec.max_context)
        ));
    }
    let outside = request
        .tokens
        .iter()
        .chain([&request.answer])
        .chain(&request.wrong)
        .find(|token| **token as usize >= spec.vocabulary);
    if let Some(token) = outside {
        return invalid(format!(
            "token {token} is out of range, the vocabulary has {} entries",
            spec.vocabulary
        ));
    }
    let position = request
        .position
        .map_or(rows - 1, |position| position as usize);
    if position >= rows {
        return invalid(format!(
            "position {position} is out of range, the prompt has {rows} tokens"
        ));
    }

    let width = spec.hidden;
    let at = |values: &[f32]| values[position * width..][..width].to_vec();
    let mut x = model.embed_sequence(&request.tokens).map_err(internal)?;
    let embedding = at(&x);
    let mut state = model.new_state();
    let (visits, attention) = model.run_layers(0, &mut x, rows, &mut state, base, true);
    let last = at(&x);

    // The direction in the stream that the metric reads, with the final norm's scale held.
    let mut wanted = model.unembedding_row(request.answer).map_err(internal)?;
    if let Some(wrong) = request.wrong {
        let other = model.unembedding_row(wrong).map_err(internal)?;
        for (value, other) in wanted.iter_mut().zip(&other) {
            *value -= other;
        }
    }
    let mean = last.iter().sum::<f32>() / width as f32;
    let variance = last.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
    let scale = 1.0 / (variance + spec.eps).sqrt();
    let mut direction: Vec<f32> = wanted
        .iter()
        .zip(&model.final_norm.weight)
        .map(|(w, gain)| w * gain * scale)
        .collect();
    // The norm subtracts the stream's mean first: the same as reading with a direction that sums to zero.
    let centre = direction.iter().sum::<f32>() / width as f32;
    for value in &mut direction {
        *value -= centre;
    }
    let constant = dot(&wanted, &model.final_norm.bias);
    let total = dot(&direction, &last) + constant;

    let heads = spec.heads;
    let head_size = spec.head_size();
    let mut attn = Vec::with_capacity(spec.layers);
    let mut mlp = Vec::with_capacity(spec.layers);
    let mut head = Vec::with_capacity(spec.layers * heads);
    let mut attn_bias = Vec::with_capacity(spec.layers);
    for (index, (visit, record)) in visits.iter().zip(&attention).enumerate() {
        attn.push(dot(&direction, &at(&visit.attn_out)));
        mlp.push(dot(&direction, &at(&visit.mlp_out)));
        // The direction seen from before the output projection: `weight^T * direction`.
        // What attention adds may itself be changed (a sublayer scaled or switched off, a patch): the
        // heads are read through those changes, so that their shares stay shares of `attn`.
        let out = &model.layers[index].attention_out;
        let mut seen = direction.clone();
        if let Some(change) = base.get(index).and_then(|change| change.as_ref()) {
            crate::dense::changes::pull_back_at(&change.attn, &mut seen, position, width);
        }
        let mut before = vec![0.0f32; width];
        for (row, d) in out.weight.data.chunks_exact(width).zip(&seen) {
            for (sum, w) in before.iter_mut().zip(row) {
                *sum += w * d;
            }
        }
        let mix = &record.mix[position * width..][..width];
        for slot in 0..heads {
            let range = slot * head_size..(slot + 1) * head_size;
            head.push(dot(&before[range.clone()], &mix[range]));
        }
        attn_bias.push(dot(&seen, &out.bias));
    }
    if !total.is_finite() {
        return invalid(
            "the logit is not a finite number: an active intervention drives the activations out of \
             range"
                .to_string(),
        );
    }
    let embed = dot(&direction, &embedding);
    let parts = embed + constant + attn.iter().sum::<f32>() + mlp.iter().sum::<f32>();
    Ok(Attribution {
        position: position as u32,
        layers: spec.layers as u32,
        heads: heads as u32,
        total,
        embed,
        constant,
        other: total - parts,
        attn,
        mlp,
        head,
        attn_bias,
    })
}

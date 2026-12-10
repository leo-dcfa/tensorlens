//! Contrast steering: a direction built from two sets of prompts, added to the stream while generating.
//!
//! The direction at a layer is the mean activation of the second label's prompts minus the mean of the
//! first's. A labelled capture computes one per layer; here a prompt is continued without it and with it,
//! so the two texts can be read side by side.

use crate::error::{ApiError, ApiResult};
use crate::routes::{number, tokens_of};
use crate::state::{AppState, ProbeSet};
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ops::ControlFlow;
use tl_api::{GenerateRequest, Intervention, LensOptions, PassFilter, Sampling, SteerDirection};

/// The most tokens one side of a comparison generates.
const MAX_COMPARE_TOKENS: u32 = 96;

/// The mean of the rows whose label is the second, minus the mean of the others. `rows` is
/// `second.len() x width`.
pub(crate) fn contrast(rows: &[f32], width: usize, second: &[bool]) -> Vec<f32> {
    let mut sums = [vec![0.0f64; width], vec![0.0f64; width]];
    let mut counts = [0usize; 2];
    for (row, is_second) in rows.chunks_exact(width).zip(second) {
        let side = usize::from(*is_second);
        counts[side] += 1;
        for (sum, value) in sums[side].iter_mut().zip(row) {
            *sum += f64::from(*value);
        }
    }
    (0..width)
        .map(|dim| {
            let mean = |side: usize| sums[side][dim] / counts[side].max(1) as f64;
            (mean(1) - mean(0)) as f32
        })
        .collect()
}

/// The contrast directions of the last labelled capture, checked against the model that is running.
fn directions(state: &AppState) -> ApiResult<ProbeSet> {
    let Some(set) = state.probes() else {
        return Err(ApiError::invalid(
            "no contrast has been measured yet: run a capture with two labels first",
        ));
    };
    if set.model != state.info().name {
        return Err(ApiError::invalid(format!(
            "the contrast was measured on {}, not on the model that is running",
            set.model
        )));
    }
    Ok(set)
}

fn direction_at(set: &ProbeSet, layer: u16) -> ApiResult<&Vec<f32>> {
    set.layers
        .iter()
        .position(|kept| *kept == layer)
        .map(|index| &set.directions[index])
        .ok_or_else(|| ApiError::invalid(format!("no contrast was measured at layer {layer}")))
}

/// The contrast direction of one layer: the second label's mean activation minus the first's.
pub(crate) async fn vector(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let layer = number::<u16>(&params, "layer")?;
    let set = directions(&state)?;
    let vector = direction_at(&set, layer)?;
    Ok(Json(json!({
        "layer": layer,
        "site": set.site,
        "labels": set.labels,
        "vector": vector,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompareBody {
    /// The text to continue: a text or token ids.
    prompt: Value,
    /// The layer the direction is added at.
    layer: u16,
    /// How much of the direction to add: 1 is the difference between the two labels' means, a negative
    /// number steers towards the first label.
    strength: f32,
    #[serde(default)]
    max_tokens: Option<u32>,
    /// Leave the plain continuation out (it does not depend on the strength).
    #[serde(default)]
    steered_only: bool,
}

/// Continue a prompt without and with the contrast direction of a layer. Both runs are greedy, so the
/// only difference between them is the steering. The interventions that are active apply to both; the
/// steering is removed again before the answer is sent. It takes its turn in the generation queue.
pub(crate) async fn compare(State(state): State<AppState>, body: Bytes) -> ApiResult<Json<Value>> {
    let body: CompareBody = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid steering request: {error}")))?;
    if !body.strength.is_finite() {
        return Err(ApiError::invalid("the strength must be a number"));
    }
    let turn = state.queue().await;
    let set = directions(&state)?;
    let direction = direction_at(&set, body.layer)?.clone();
    let engine = state.engine();
    let prompt: Vec<u32> = tokens_of(engine.as_ref(), &body.prompt, "prompt")?
        .iter()
        .map(|token| token.id)
        .collect();
    let room = state.info().max_context.saturating_sub(prompt.len() as u32);
    let max_new_tokens = body
        .max_tokens
        .unwrap_or(32)
        .min(MAX_COMPARE_TOKENS)
        .min(room);
    if max_new_tokens == 0 {
        return Err(ApiError::invalid("there is no room to generate a token"));
    }
    let events = state.events().clone();
    let steered_only = body.steered_only;
    let steer = Intervention::Steer {
        layer: body.layer,
        site: set.site,
        direction: SteerDirection::Vector(direction),
        scale: body.strength,
        passes: PassFilter::All,
    };
    let work = tokio::task::spawn_blocking(move || -> tl_api::Result<(Option<String>, String)> {
        // The turn goes with the work: a client that leaves does not free the engine early.
        let _turn = turn;
        let run = |name: &str| -> tl_api::Result<String> {
            let request = GenerateRequest {
                request_id: format!("steer-{name}-{}", uuid::Uuid::new_v4()),
                prompt: prompt.clone(),
                max_new_tokens,
                sampling: Sampling::default(),
                stop_ids: engine.stop_ids(),
                lens: LensOptions::default(),
            };
            let mut sink = |event| {
                let _ = events.send(event);
                ControlFlow::Continue(())
            };
            Ok(engine.generate(&request, &mut sink)?.text)
        };
        let plain = if steered_only {
            None
        } else {
            Some(run("plain")?)
        };
        /// Takes the steering away again however the steered run ends, a panic included.
        struct Remove<'a>(&'a dyn tl_api::Engine, u64);
        impl Drop for Remove<'_> {
            fn drop(&mut self) {
                self.0.remove_intervention(self.1);
            }
        }
        let steered = {
            let _remove = Remove(engine.as_ref(), engine.add_intervention(steer)?);
            run("steered")
        };
        Ok((plain, steered?))
    });
    let (plain, steered) = work
        .await
        .map_err(|error| ApiError::internal(format!("the comparison failed: {error}")))??;
    Ok(Json(json!({
        "layer": body.layer,
        "site": set.site,
        "labels": set.labels,
        "strength": body.strength,
        "plain": plain,
        "steered": steered,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_contrast_is_the_second_mean_minus_the_first() {
        // Two rows of each label, width 2.
        let rows = [1.0, 0.0, 3.0, 0.0, 5.0, 2.0, 7.0, 4.0];
        let direction = contrast(&rows, 2, &[false, false, true, true]);
        assert_eq!(direction, vec![4.0, 3.0]);
    }
}

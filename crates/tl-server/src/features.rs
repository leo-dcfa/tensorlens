//! Sparse autoencoder features: which fire on a token of the last request, and what each one does.

use crate::error::{ApiError, ApiResult};
use crate::routes::number;
use crate::state::AppState;
use axum::extract::{Query, State};
use axum::Json;
use serde_json::{json, Value};
use std::collections::HashMap;
use tl_api::{Engine, FeatureDetail};

/// The most features one reading lists.
const MAX_LISTED: u32 = 64;

/// The dictionary a request names, or the model's only one.
fn dictionary(state: &AppState, params: &HashMap<String, String>) -> ApiResult<String> {
    if let Some(name) = params.get("dictionary") {
        return Ok(name.clone());
    }
    let info = state.info();
    match info.dictionaries.as_slice() {
        [only] => Ok(only.name.clone()),
        [] => Err(ApiError::unsupported(format!(
            "{} has no sparse autoencoders loaded",
            info.name
        ))),
        several => Err(ApiError::invalid(format!(
            "name a dictionary: {}",
            several
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

fn token(engine: &dyn Engine, id: u32) -> Value {
    json!({ "id": id, "text": engine.detokenize(&[id]).unwrap_or_default() })
}

fn pushed(engine: &dyn Engine, tokens: &[(u32, f32)]) -> Vec<Value> {
    tokens
        .iter()
        .map(|(id, logit)| {
            let mut entry = token(engine, *id);
            entry["logit"] = json!(logit);
            entry
        })
        .collect()
}

fn describe(engine: &dyn Engine, detail: &FeatureDetail) -> Value {
    json!({
        "dictionary": detail.dictionary,
        "feature": detail.feature,
        "promotes": pushed(engine, &detail.promotes),
        "suppresses": pushed(engine, &detail.suppresses),
        "corpus": detail.corpus,
        "examples": detail.examples.iter().map(|example| json!({
            "tokens": example.tokens.iter().map(|id| token(engine, *id)).collect::<Vec<_>>(),
            "activations": example.activations,
        })).collect::<Vec<_>>(),
    })
}

/// The features that fire on one token of the last request, strongest first, each with the tokens it
/// promotes and the corpus text it fires on most. It takes its turn in the generation queue.
pub(crate) async fn reading(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let position = number::<u32>(&params, "position")?;
    let top = match params.get("top") {
        Some(_) => number::<u32>(&params, "top")?.clamp(1, MAX_LISTED),
        None => 16,
    };
    let name = dictionary(&state, &params)?;
    let turn = state.queue().await;
    let engine = state.engine();
    let work = tokio::task::spawn_blocking(move || -> tl_api::Result<Value> {
        // The turn goes with the work: a client that leaves does not free the engine early.
        let _turn = turn;
        let reading = engine.read_features(&name, position, top)?;
        let mut hits = Vec::with_capacity(reading.hits.len());
        for hit in &reading.hits {
            let detail = engine.feature(&name, hit.feature, 4)?;
            let mut entry = describe(engine.as_ref(), &detail);
            entry["activation"] = json!(hit.activation);
            if let Some(examples) = entry["examples"].as_array_mut() {
                examples.truncate(1);
            }
            hits.push(entry);
        }
        Ok(json!({
            "dictionary": reading.dictionary,
            "position": reading.position,
            "active": reading.active,
            "explained": reading.explained,
            "hits": hits,
        }))
    });
    Ok(Json(work.await.map_err(|error| {
        ApiError::internal(format!("reading the features failed: {error}"))
    })??))
}

/// One feature: the tokens it promotes and suppresses and the corpus texts it fires on most.
pub(crate) async fn detail(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let feature = number::<u32>(&params, "feature")?;
    let top = match params.get("top") {
        Some(_) => number::<u32>(&params, "top")?.clamp(1, 12),
        None => 8,
    };
    let name = dictionary(&state, &params)?;
    let turn = state.queue().await;
    let engine = state.engine();
    let work = tokio::task::spawn_blocking(move || -> tl_api::Result<Value> {
        // The turn goes with the work: a client that leaves does not free the engine early.
        let _turn = turn;
        let detail = engine.feature(&name, feature, top)?;
        Ok(describe(engine.as_ref(), &detail))
    });
    Ok(Json(work.await.map_err(|error| {
        ApiError::internal(format!("reading the feature failed: {error}"))
    })??))
}

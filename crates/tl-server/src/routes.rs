//! The lens routes, the model routes and the embedded dashboard.

use crate::error::{ApiError, ApiResult};
use crate::state::{AppState, ProbeSet};
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;
use tl_api::{
    ActiveIntervention, AttentionPattern, AttributeRequest, CaptureRequest, Engine, Intervention,
    KernelSlot, PatchRequest, PatchSite, Site, TensorInfo, TensorStats, TokenInfo,
};
use tokio_stream::wrappers::BroadcastStream;

const INDEX_HTML: &str = include_str!("../../../web/index.html");
const APP_JS: &str = include_str!("../../../web/app.js");
const VIEWS_JS: &str = include_str!("../../../web/views.js");
const SUBTITLES_JS: &str = include_str!("../../../web/subtitles.js");
const CIRCUITS_JS: &str = include_str!("../../../web/circuits.js");
const MODEL3D_JS: &str = include_str!("../../../web/model3d.js");
const ATLAS_JS: &str = include_str!("../../../web/atlas.js");
const STYLE_CSS: &str = include_str!("../../../web/style.css");
const LOGO_SVG: &str = include_str!("../../../web/logo.svg");

// ---------------------------------------------------------------------------------------------
// Health, models, info
// ---------------------------------------------------------------------------------------------

pub(crate) async fn healthz() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

/// Every unknown path answers with the same JSON error shape as everything else.
/// Whether the engine is busy and how many jobs wait for it: it runs one at a time.
pub(crate) async fn queue(State(state): State<AppState>) -> Json<Value> {
    let (running, waiting) = state.load();
    Json(json!({ "running": running, "waiting": waiting }))
}

pub(crate) async fn not_found() -> (StatusCode, Json<Value>) {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": {
                "message": "no such route",
                "type": "not_found_error",
            }
        })),
    )
}

pub(crate) async fn models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.info().name,
            "object": "model",
            "created": 0,
            "owned_by": "tensorlens",
        }],
    }))
}

/// The models this server can run, which are in memory, and which one is answering.
pub(crate) async fn list_models(State(state): State<AppState>) -> Json<Value> {
    Json(model_list(&state))
}

fn model_list(state: &AppState) -> Value {
    json!({
        "models": state.models().list(),
        "free_memory_bytes": state.models().free_memory(),
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SelectModel {
    name: String,
}

/// Make another model the active one. Waits for the running request to finish, loads the model if it is not
/// in memory (unloading others when memory is short) and answers when it is ready.
pub(crate) async fn select_model(
    State(state): State<AppState>,
    Json(request): Json<SelectModel>,
) -> ApiResult<Json<Value>> {
    let turn = state.queue().await;
    let models = state.models().clone();
    let switched = tokio::task::spawn_blocking(move || {
        let _turn = turn;
        models.select(&request.name)
    })
    .await
    .map_err(|error| ApiError::internal(format!("the model switch failed: {error}")))??;
    let mut answer = model_list(&state);
    answer["active"] = json!(switched.active);
    answer["unloaded"] = json!(switched.unloaded);
    Ok(Json(answer))
}

pub(crate) async fn info(State(state): State<AppState>) -> Json<Value> {
    // Live, not the startup snapshot: a LoopPasses intervention changes the visit schedule, and a client that
    // labels rows (the dashboard) must get the schedule the next request will actually run.
    Json(json!(state.engine().info()))
}

// ---------------------------------------------------------------------------------------------
// Live feed
// ---------------------------------------------------------------------------------------------

pub(crate) async fn ws(State(state): State<AppState>, upgrade: WebSocketUpgrade) -> Response {
    upgrade.on_upgrade(move |socket| pump(socket, state))
}

/// Forward every broadcast event as one JSON text frame. A client that falls behind is closed rather than
/// allowed to hold the engine back; the broadcast channel drops its oldest events, it never blocks a sender.
async fn pump(socket: WebSocket, state: AppState) {
    let (mut sink, mut source) = socket.split();
    let mut events = BroadcastStream::new(state.subscribe());
    let limit = state.ws_send_timeout();
    loop {
        tokio::select! {
            incoming = source.next() => match incoming {
                Some(Ok(Message::Close(_))) | None => break,
                Some(Err(_)) => break,
                Some(Ok(_)) => {}
            },
            event = events.next() => match event {
                Some(Ok(event)) => {
                    let text = match serde_json::to_string(&event) {
                        Ok(text) => text,
                        Err(_) => break,
                    };
                    if !send_with_timeout(&mut sink, Message::Text(text.into()), limit).await {
                        tracing::warn!("dropping a lens websocket client that stopped reading");
                        break;
                    }
                }
                Some(Err(_)) => {
                    tracing::warn!("dropping a lens websocket client that cannot keep up");
                    // The close frame gets the same bound as any other frame: no client may park the pump.
                    let _ = send_with_timeout(&mut sink, Message::Close(None), limit).await;
                    break;
                }
                None => break,
            },
        }
    }
}

/// Send one frame, but never park the pump on a client that stopped reading.
async fn send_with_timeout<S, E>(sink: &mut S, message: Message, limit: Duration) -> bool
where
    S: futures::Sink<Message, Error = E> + Unpin,
{
    matches!(
        tokio::time::timeout(limit, sink.send(message)).await,
        Ok(Ok(()))
    )
}

// ---------------------------------------------------------------------------------------------
// Interventions
// ---------------------------------------------------------------------------------------------

pub(crate) async fn interventions(State(state): State<AppState>) -> Json<Vec<ActiveIntervention>> {
    Json(state.engine().interventions())
}

pub(crate) async fn add_intervention(
    State(state): State<AppState>,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    let intervention: Intervention = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid intervention: {error}")))?;
    let id = state.engine().add_intervention(intervention)?;
    Ok(Json(json!({ "id": id })))
}

pub(crate) async fn remove_intervention(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    let id: u64 = id
        .parse()
        .map_err(|_| ApiError::invalid(format!("intervention id {id:?} is not a number")))?;
    if state.engine().remove_intervention(id) {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::not_found(format!(
            "no intervention with id {id} is active"
        )))
    }
}

pub(crate) async fn clear_interventions(State(state): State<AppState>) -> StatusCode {
    state.engine().clear_interventions();
    StatusCode::NO_CONTENT
}

// ---------------------------------------------------------------------------------------------
// Activation
// ---------------------------------------------------------------------------------------------

pub(crate) async fn activation(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let visit = number::<u16>(&params, "visit")?;
    let position = number::<u32>(&params, "position")?;
    let site = parse_site(
        params
            .get("site")
            .map(String::as_str)
            .unwrap_or("resid_pre"),
    )?;
    let values = state.engine().read_activation(visit, site, position)?;
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    let mut top: Vec<(u32, f32)> = values
        .iter()
        .enumerate()
        .map(|(dim, value)| (dim as u32, *value))
        .collect();
    top.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    top.truncate(20);
    let top: Vec<Value> = top
        .into_iter()
        .map(|(dim, value)| json!({ "dim": dim, "value": value }))
        .collect();
    Ok(Json(json!({
        "visit": visit,
        "site": site,
        "position": position,
        "norm": norm,
        "values": values,
        "top": top,
    })))
}

pub(crate) fn number<T: std::str::FromStr>(
    params: &HashMap<String, String>,
    name: &str,
) -> ApiResult<T> {
    let raw = params
        .get(name)
        .ok_or_else(|| ApiError::invalid(format!("missing query parameter {name:?}")))?;
    raw.parse().map_err(|_| {
        ApiError::invalid(format!("query parameter {name:?} is not a number: {raw:?}"))
    })
}

fn parse_site(raw: &str) -> ApiResult<Site> {
    serde_json::from_value::<Site>(Value::String(raw.to_string())).map_err(|_| {
        ApiError::invalid(format!(
            "unknown site {raw:?}, expected resid_pre, attn_out or mlp_out"
        ))
    })
}

// ---------------------------------------------------------------------------------------------
// Attention, logits, patching
// ---------------------------------------------------------------------------------------------

/// The attention weights of one visit of the last request: every position, or `position` only.
pub(crate) async fn attention(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> ApiResult<Json<AttentionPattern>> {
    let visit = number::<u16>(&params, "visit")?;
    let position = match params.contains_key("position") {
        true => Some(number::<u32>(&params, "position")?),
        false => None,
    };
    Ok(Json(state.engine().read_attention(visit, position)?))
}

/// Tokens given as text (tokenized) or as a list of ids.
pub(crate) fn tokens_of(
    engine: &dyn Engine,
    value: &Value,
    what: &str,
) -> ApiResult<Vec<TokenInfo>> {
    match value {
        Value::String(text) => Ok(engine.tokenize(text)?),
        Value::Array(ids) => ids
            .iter()
            .map(|id| token_of(engine, id, what))
            .collect::<ApiResult<Vec<TokenInfo>>>(),
        _ => Err(ApiError::invalid(format!(
            "{what} must be a text or a list of token ids"
        ))),
    }
}

/// One token given as its text (which must be exactly one token) or as its id.
pub(crate) fn token_of(engine: &dyn Engine, value: &Value, what: &str) -> ApiResult<TokenInfo> {
    match value {
        Value::String(text) => {
            let mut tokens = engine.tokenize(text)?;
            if tokens.len() != 1 {
                return Err(ApiError::invalid(format!(
                    "{what} must be one token, but {text:?} is {}: {:?}",
                    tokens.len(),
                    tokens.iter().map(|token| &token.text).collect::<Vec<_>>()
                )));
            }
            Ok(tokens.remove(0))
        }
        Value::Number(number) => {
            let id = number
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| ApiError::invalid(format!("{what}: {number} is not a token id")))?;
            Ok(TokenInfo {
                id,
                text: engine.detokenize(&[id])?,
            })
        }
        _ => Err(ApiError::invalid(format!(
            "{what} must be a token's text or its id"
        ))),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LogitsRequest {
    position: u32,
    /// Each a token's text or its id.
    tokens: Vec<Value>,
}

/// The logits of some tokens at one position of the last request.
pub(crate) async fn logits(State(state): State<AppState>, body: Bytes) -> ApiResult<Json<Value>> {
    let request: LogitsRequest = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid logits request: {error}")))?;
    let engine = state.engine();
    let tokens = request
        .tokens
        .iter()
        .map(|token| token_of(engine.as_ref(), token, "a token"))
        .collect::<ApiResult<Vec<TokenInfo>>>()?;
    let ids: Vec<u32> = tokens.iter().map(|token| token.id).collect();
    let logits = engine.read_logits(request.position, &ids)?;
    Ok(Json(json!({
        "position": request.position,
        "tokens": tokens,
        "logits": logits,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchBody {
    /// The prompt activations are taken from: a text or token ids.
    source: Value,
    /// The prompt that is patched: a text or token ids, as many tokens as `source`.
    target: Value,
    /// The token whose logit is measured: its text or its id.
    answer: Value,
    /// A token whose logit is subtracted, if any.
    #[serde(default)]
    wrong: Option<Value>,
    /// The sites to sweep; all four when absent.
    #[serde(default)]
    sites: Option<Vec<PatchSite>>,
    /// `exact` (the default): run the model once per cell. `estimate`: attribution patching, every cell
    /// to first order from one backward pass.
    #[serde(default)]
    method: Option<String>,
}

/// Activation patching between two prompts. It takes its turn in the generation queue.
pub(crate) async fn patch(State(state): State<AppState>, body: Bytes) -> ApiResult<Json<Value>> {
    let body: PatchBody = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid patch request: {error}")))?;
    let estimate = match body.method.as_deref() {
        None | Some("exact") => false,
        Some("estimate") => true,
        Some(other) => {
            return Err(ApiError::invalid(format!(
                "unknown method {other:?}, expected exact or estimate"
            )))
        }
    };
    let turn = state.queue().await;
    let engine = state.engine();
    let source = tokens_of(engine.as_ref(), &body.source, "source")?;
    let target = tokens_of(engine.as_ref(), &body.target, "target")?;
    let answer = token_of(engine.as_ref(), &body.answer, "answer")?;
    let wrong = body
        .wrong
        .as_ref()
        .filter(|value| !value.is_null())
        .map(|value| token_of(engine.as_ref(), value, "wrong"))
        .transpose()?;
    let request = PatchRequest {
        source: source.iter().map(|token| token.id).collect(),
        target: target.iter().map(|token| token.id).collect(),
        answer: answer.id,
        wrong: wrong.as_ref().map(|token| token.id),
        sites: body.sites.unwrap_or_else(|| {
            vec![
                PatchSite::ResidPre,
                PatchSite::AttnOut,
                PatchSite::MlpOut,
                PatchSite::Head,
            ]
        }),
    };
    let result = tokio::task::spawn_blocking(move || {
        // The turn goes with the work: a client that leaves does not free the engine early.
        let _turn = turn;
        if estimate {
            engine.patch_estimate(&request)
        } else {
            engine.patch(&request)
        }
    })
    .await
    .map_err(|error| ApiError::internal(format!("the patching sweep failed: {error}")))??;
    Ok(Json(json!({
        "method": if estimate { "estimate" } else { "exact" },
        "source_tokens": source,
        "target_tokens": target,
        "answer": answer,
        "wrong": wrong,
        "source_metric": result.source_metric,
        "target_metric": result.target_metric,
        "grids": result.grids,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PathBody {
    /// The prompt the sender's output is taken from: a text or token ids.
    source: Value,
    /// The prompt that is patched: a text or token ids, as many tokens as `source`.
    target: Value,
    answer: Value,
    #[serde(default)]
    wrong: Option<Value>,
    /// The head the paths lead into, `{"layer": 9, "head": 6}`; the output when absent.
    #[serde(default)]
    receiver: Option<tl_api::HeadRef>,
}

/// Path patching: every head's effect on the metric along its direct path into one receiver head, or
/// into the output. It takes its turn in the generation queue.
pub(crate) async fn path(State(state): State<AppState>, body: Bytes) -> ApiResult<Json<Value>> {
    let body: PathBody = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid path patching request: {error}")))?;
    let turn = state.queue().await;
    let engine = state.engine();
    let source = tokens_of(engine.as_ref(), &body.source, "source")?;
    let target = tokens_of(engine.as_ref(), &body.target, "target")?;
    let answer = token_of(engine.as_ref(), &body.answer, "answer")?;
    let wrong = body
        .wrong
        .as_ref()
        .filter(|value| !value.is_null())
        .map(|value| token_of(engine.as_ref(), value, "wrong"))
        .transpose()?;
    let request = tl_api::PathRequest {
        source: source.iter().map(|token| token.id).collect(),
        target: target.iter().map(|token| token.id).collect(),
        answer: answer.id,
        wrong: wrong.as_ref().map(|token| token.id),
        receiver: body.receiver,
    };
    let result = tokio::task::spawn_blocking(move || {
        let _turn = turn;
        engine.path_patch(&request)
    })
    .await
    .map_err(|error| ApiError::internal(format!("the path patching failed: {error}")))??;
    Ok(Json(json!({
        "answer": answer,
        "wrong": wrong,
        "receiver": body.receiver,
        "source_metric": result.source_metric,
        "target_metric": result.target_metric,
        "layers": result.layers,
        "heads": result.heads,
        "values": result.values,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AttributeBody {
    /// The prompt: a text or token ids.
    prompt: Value,
    /// The position the logits are read at; the last one when absent.
    #[serde(default)]
    position: Option<u32>,
    /// The token whose logit is split: its text or its id.
    answer: Value,
    /// A token whose logit is subtracted, if any.
    #[serde(default)]
    wrong: Option<Value>,
}

/// Direct logit attribution of one prompt. It takes its turn in the generation queue.
pub(crate) async fn attribute(
    State(state): State<AppState>,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    let body: AttributeBody = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid attribution request: {error}")))?;
    let turn = state.queue().await;
    let engine = state.engine();
    let tokens = tokens_of(engine.as_ref(), &body.prompt, "prompt")?;
    let answer = token_of(engine.as_ref(), &body.answer, "answer")?;
    let wrong = body
        .wrong
        .as_ref()
        .filter(|value| !value.is_null())
        .map(|value| token_of(engine.as_ref(), value, "wrong"))
        .transpose()?;
    let request = AttributeRequest {
        tokens: tokens.iter().map(|token| token.id).collect(),
        position: body.position,
        answer: answer.id,
        wrong: wrong.as_ref().map(|token| token.id),
    };
    let result = tokio::task::spawn_blocking(move || {
        let _turn = turn;
        engine.attribute(&request)
    })
    .await
    .map_err(|error| ApiError::internal(format!("the attribution failed: {error}")))??;
    let mut reply = serde_json::to_value(&result).map_err(|error| {
        ApiError::internal(format!("the attribution could not be written: {error}"))
    })?;
    reply["tokens"] = json!(tokens);
    reply["answer"] = json!(answer);
    reply["wrong"] = json!(wrong);
    Ok(Json(reply))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaptureBody {
    /// The prompts: each a text or token ids.
    prompts: Vec<Value>,
    #[serde(default)]
    site: Option<Site>,
    /// The layers to keep; all when absent.
    #[serde(default)]
    layers: Vec<u16>,
    /// `projection` (the default): each layer's activations flattened to two dimensions, as JSON.
    /// `f32`: the activations themselves, as raw little-endian 32-bit floats.
    #[serde(default)]
    format: Option<String>,
    /// A label per prompt, two different labels in all: fit a linear probe at every layer, report how
    /// often each is right on prompts held out of its fit, and keep the probes for `/lens/probe/scores`.
    #[serde(default)]
    labels: Option<Vec<String>>,
}

/// The two labels of a probe and which prompts carry the second, or why the labels cannot be probed.
fn probe_labels(labels: &[String], prompts: usize) -> ApiResult<([String; 2], Vec<bool>)> {
    if labels.len() != prompts {
        return Err(ApiError::invalid(format!(
            "a probe needs one label per prompt: there are {prompts} prompts and {} labels",
            labels.len()
        )));
    }
    let mut names: Vec<&String> = Vec::new();
    for label in labels {
        if !names.contains(&label) {
            names.push(label);
        }
    }
    if names.len() != 2 {
        return Err(ApiError::invalid(format!(
            "a probe tells two labels apart, these prompts have {}: {names:?}",
            names.len()
        )));
    }
    let second: Vec<bool> = labels.iter().map(|label| label == names[1]).collect();
    if crate::probe::folds(&second) < 2 {
        return Err(ApiError::invalid(
            "a probe needs at least two prompts of each label, to hold some out of the fit"
                .to_string(),
        ));
    }
    Ok(([names[0].clone(), names[1].clone()], second))
}

/// The activation of one site at the last token of each of many prompts. It takes its turn in the
/// generation queue.
pub(crate) async fn capture(State(state): State<AppState>, body: Bytes) -> ApiResult<Response> {
    let body: CaptureBody = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid capture request: {error}")))?;
    let raw = match body.format.as_deref() {
        None | Some("projection") => false,
        Some("f32") => true,
        Some(other) => {
            return Err(ApiError::invalid(format!(
                "unknown format {other:?}, expected projection or f32"
            )))
        }
    };
    let labelled = body
        .labels
        .as_ref()
        .map(|labels| probe_labels(labels, body.prompts.len()))
        .transpose()?;
    if labelled.is_some() && raw {
        return Err(ApiError::invalid(
            "labels fit a probe, which the f32 format has no room to report: leave the format out",
        ));
    }
    let turn = state.queue().await;
    let engine = state.engine();
    let model = state.info().name.clone();
    let prompts = body
        .prompts
        .iter()
        .enumerate()
        .map(|(index, prompt)| tokens_of(engine.as_ref(), prompt, &format!("prompt {index}")))
        .collect::<ApiResult<Vec<Vec<TokenInfo>>>>()?;
    let request = CaptureRequest {
        prompts: prompts
            .iter()
            .map(|prompt| prompt.iter().map(|token| token.id).collect())
            .collect(),
        site: body.site.unwrap_or(Site::ResidPre),
        // A layer named twice is read once.
        layers: {
            let mut seen = std::collections::HashSet::new();
            let mut layers = body.layers;
            layers.retain(|layer| seen.insert(*layer));
            layers
        },
    };
    let site = request.site;
    type Work = (
        tl_api::Capture,
        Value,
        Option<(Vec<crate::probe::Probe>, Vec<Vec<f32>>, Value)>,
    );
    let second = labelled.as_ref().map(|(_, second)| second.clone());
    let work = tokio::task::spawn_blocking(move || -> tl_api::Result<Work> {
        // The turn goes with the work: a client that leaves does not free the engine early.
        let _turn = turn;
        let capture = engine.capture(&request)?;
        if raw {
            return Ok((capture, Value::Null, None));
        }
        let count = capture.prompts as usize;
        let width = capture.width as usize;
        let layers = capture.layers.len();
        let mut points: Vec<Vec<[f32; 2]>> = Vec::with_capacity(layers);
        let mut explained = Vec::with_capacity(layers);
        let mut probes = Vec::new();
        let mut accuracy = Vec::new();
        let mut directions = Vec::new();
        let mut direction_norm = Vec::new();
        let mut stream_norm = Vec::new();
        for layer in 0..layers {
            // This layer's rows, one per prompt.
            let rows: Vec<f32> = (0..count)
                .flat_map(|prompt| {
                    capture.values[(prompt * layers + layer) * width..][..width]
                        .iter()
                        .copied()
                })
                .collect();
            let (mut plane, share) = crate::project::principal_plane(&rows, count, width);
            if let Some(previous) = points.last() {
                crate::project::align(&mut plane, previous);
            }
            points.push(plane);
            explained.push(share);
            if let Some(second) = &second {
                let folds = crate::probe::folds(second);
                accuracy.push(crate::probe::held_out_accuracy(&rows, width, second, folds));
                probes.push(crate::probe::fit(&rows, width, second));
                let direction = crate::steer::contrast(&rows, width, second);
                let norm = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>().sqrt();
                direction_norm.push(norm(&direction));
                stream_norm.push(rows.chunks_exact(width).map(norm).sum::<f32>() / count as f32);
                directions.push(direction);
            }
        }
        let projection = json!({ "points": points, "explained": explained });
        let fitted = second.as_ref().map(|second| {
            let best = (0..accuracy.len())
                .max_by(|a, b| accuracy[*a].total_cmp(&accuracy[*b]).then(b.cmp(a)))
                .unwrap_or(0);
            let report = json!({
                "accuracy": accuracy,
                "folds": crate::probe::folds(second),
                "best_layer": capture.layers[best],
            });
            let contrast = json!({ "norm": direction_norm, "stream_norm": stream_norm });
            (
                probes,
                directions,
                json!({ "probe": report, "contrast": contrast }),
            )
        });
        Ok((capture, projection, fitted))
    });
    let (capture, projection, fitted) = work
        .await
        .map_err(|error| ApiError::internal(format!("the capture failed: {error}")))??;
    if raw {
        let mut bytes = Vec::with_capacity(capture.values.len() * 4);
        for value in &capture.values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let shape = format!(
            "{},{},{}",
            capture.prompts,
            capture.layers.len(),
            capture.width
        );
        return Ok((
            [
                (header::CONTENT_TYPE, "application/octet-stream".to_string()),
                (header::HeaderName::from_static("x-tensorlens-shape"), shape),
            ],
            bytes,
        )
            .into_response());
    }
    let mut reply = json!({
        "prompts": capture.prompts,
        "site": site,
        "layers": capture.layers,
        "width": capture.width,
        "last_tokens": prompts.iter().map(|prompt| prompt.last()).collect::<Vec<_>>(),
        "projection": projection,
    });
    if let (Some((probes, directions, mut report)), Some((labels, _))) = (fitted, labelled) {
        report["probe"]["labels"] = json!(labels);
        reply["probe"] = report["probe"].take();
        reply["contrast"] = report["contrast"].take();
        state.set_probes(ProbeSet {
            model,
            site,
            layers: capture.layers.clone(),
            labels,
            probes,
            directions,
        });
    }
    Ok(Json(reply).into_response())
}

/// The last request scored by the probe of one layer: a number per position, negative for the first
/// label and positive for the second.
pub(crate) async fn probe_scores(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let layer = number::<u16>(&params, "layer")?;
    let positions = number::<u32>(&params, "positions")?;
    let Some(set) = state.probes() else {
        return Err(ApiError::invalid(
            "no probe has been fitted yet: run a capture with labels first",
        ));
    };
    if set.model != state.info().name {
        return Err(ApiError::invalid(format!(
            "the probe was fitted on {}, not on the model that is running",
            set.model
        )));
    }
    let Some(index) = set.layers.iter().position(|kept| *kept == layer) else {
        return Err(ApiError::invalid(format!(
            "no probe was fitted at layer {layer}"
        )));
    };
    let engine = state.engine();
    let probe = &set.probes[index];
    let scores = (0..positions)
        .map(|position| Ok(probe.score(&engine.read_activation(layer, set.site, position)?)))
        .collect::<ApiResult<Vec<f32>>>()?;
    Ok(Json(json!({
        "layer": layer,
        "site": set.site,
        "labels": set.labels,
        "scores": scores,
    })))
}

// ---------------------------------------------------------------------------------------------
// Kernels and weights
// ---------------------------------------------------------------------------------------------

pub(crate) async fn kernels(State(state): State<AppState>) -> Json<Vec<KernelSlot>> {
    Json(state.engine().kernels())
}

#[derive(Deserialize)]
struct SetKernel {
    op: String,
    implementation: String,
}

pub(crate) async fn set_kernel(
    State(state): State<AppState>,
    body: Bytes,
) -> ApiResult<Json<KernelSlot>> {
    let request: SetKernel = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid kernel request: {error}")))?;
    state
        .engine()
        .set_kernel(&request.op, &request.implementation)?;
    state
        .engine()
        .kernels()
        .into_iter()
        .find(|slot| slot.op == request.op)
        .map(Json)
        .ok_or_else(|| ApiError::internal(format!("kernel {:?} vanished", request.op)))
}

pub(crate) async fn tensors(State(state): State<AppState>) -> Json<Vec<TensorInfo>> {
    Json(state.engine().tensors())
}

pub(crate) async fn tensor_stats(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> ApiResult<Json<TensorStats>> {
    let name = params
        .get("name")
        .ok_or_else(|| ApiError::invalid("missing query parameter \"name\""))?;
    Ok(Json(state.engine().tensor_stats(name)?))
}

// ---------------------------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct TokenizeRequest {
    text: String,
}

pub(crate) async fn tokenize(State(state): State<AppState>, body: Bytes) -> ApiResult<Json<Value>> {
    let request: TokenizeRequest = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(format!("invalid tokenize request: {error}")))?;
    let tokens: Vec<TokenInfo> = state.engine().tokenize(&request.text)?;
    Ok(Json(json!({ "tokens": tokens })))
}

// ---------------------------------------------------------------------------------------------
// The dashboard
// ---------------------------------------------------------------------------------------------

pub(crate) async fn index() -> Response {
    asset("text/html; charset=utf-8", INDEX_HTML)
}

pub(crate) async fn app_js() -> Response {
    asset("application/javascript; charset=utf-8", APP_JS)
}

pub(crate) async fn views_js() -> Response {
    asset("application/javascript; charset=utf-8", VIEWS_JS)
}

pub(crate) async fn subtitles_js() -> Response {
    asset("application/javascript; charset=utf-8", SUBTITLES_JS)
}

pub(crate) async fn circuits_js() -> Response {
    asset("application/javascript; charset=utf-8", CIRCUITS_JS)
}

pub(crate) async fn model3d_js() -> Response {
    asset("application/javascript; charset=utf-8", MODEL3D_JS)
}

pub(crate) async fn atlas_js() -> Response {
    asset("application/javascript; charset=utf-8", ATLAS_JS)
}

pub(crate) async fn style_css() -> Response {
    asset("text/css; charset=utf-8", STYLE_CSS)
}

pub(crate) async fn logo_svg() -> Response {
    asset("image/svg+xml", LOGO_SVG)
}

/// Browsers that ask for `/favicon.ico` without reading the page's icon link get the logo as well.
pub(crate) async fn favicon() -> Response {
    asset("image/svg+xml", LOGO_SVG)
}

fn asset(content_type: &'static str, body: &'static str) -> Response {
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    /// A sink whose buffer is always full: `poll_ready` never completes, like a websocket to a client that
    /// stopped reading.
    struct StuckSink;

    impl futures::Sink<Message> for StuckSink {
        type Error = std::io::Error;

        fn poll_ready(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Pending
        }

        fn start_send(self: Pin<&mut Self>, _item: Message) -> Result<(), Self::Error> {
            Ok(())
        }

        fn poll_flush(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Pending
        }

        fn poll_close(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Pending
        }
    }

    #[tokio::test]
    async fn a_stuck_sink_times_out_instead_of_parking_the_pump() {
        let mut sink = StuckSink;
        let started = std::time::Instant::now();
        let sent =
            send_with_timeout(&mut sink, Message::Close(None), Duration::from_millis(50)).await;
        assert!(!sent, "a stuck sink reported success");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the send did not give up in time"
        );
    }
}

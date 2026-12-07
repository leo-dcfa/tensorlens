//! The OpenAI-compatible routes: chat completions and raw completions, streaming and not.
//!
//! Both paths share one engine runner: events are published on the broadcast feed, and a streaming client gets
//! them through a bounded channel that never blocks the engine for ever. The client's future owns a cancellation
//! flag, so a disconnect stops the run in either path.

use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use crate::text::IncrementalText;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::Stream;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tl_api::{
    ChatMessage, EngineError, FinishReason, GenerateRequest, GenerateSummary, LensEvent,
    LensOptions, ModelInfo, Sampling, TokenPhase,
};
use tokio::sync::mpsc;

const DEFAULT_MAX_TOKENS: u32 = 256;
/// The dashboard wants the logit lens, so every server request asks for it.
const LENS_TOP_K: u8 = 8;
const NEXT_TOP_K: u8 = 5;

fn lens_options() -> LensOptions {
    LensOptions {
        trace_prompt: true,
        logit_lens_top_k: LENS_TOP_K,
        next_top_k: NEXT_TOP_K,
    }
}

fn default_max_tokens() -> u32 {
    DEFAULT_MAX_TOKENS
}

fn default_top_p() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
}

fn parse_body<T: for<'de> Deserialize<'de>>(body: &Bytes) -> ApiResult<T> {
    serde_json::from_slice(body)
        .map_err(|error| ApiError::invalid(format!("invalid body: {error}")))
}

fn check_model(requested: Option<&str>, info: &ModelInfo) -> ApiResult<()> {
    match requested {
        Some(model) if model != info.name => Err(ApiError::invalid(format!(
            "the model is {:?}, not {model:?}",
            info.name
        ))),
        _ => Ok(()),
    }
}

fn sampling(temperature: f32, top_p: f32, seed: Option<u64>) -> ApiResult<Sampling> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(ApiError::invalid(
            "temperature must be a finite number of at least 0",
        ));
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err(ApiError::invalid("top_p must be between 0 and 1"));
    }
    Ok(Sampling {
        temperature,
        top_p,
        seed,
    })
}

fn max_new_tokens(requested: u32, info: &ModelInfo) -> u32 {
    match requested {
        0 => DEFAULT_MAX_TOKENS,
        tokens => tokens.min(info.max_context),
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

fn finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::Stop => "stop",
        // A cancelled request is never a finished one: the SSE path reports it as an error frame, and this
        // mapping is only the last line of defence.
        FinishReason::Cancelled => "cancelled",
    }
}

fn usage(summary: &GenerateSummary) -> Value {
    let completion = summary.generated.len() as u32;
    json!({
        "prompt_tokens": summary.prompt_tokens,
        "completion_tokens": completion,
        "total_tokens": summary.prompt_tokens + completion,
    })
}

// ---------------------------------------------------------------------------------------------
// Running the engine
// ---------------------------------------------------------------------------------------------

/// What a streaming handler receives from the blocking runner.
enum EngineMessage {
    Event(LensEvent),
    /// The run is over; its outcome is in [`EngineStream::terminal`].
    Finished,
}

/// Why one delivery to the stream consumer stopped.
enum Delivery {
    Sent,
    /// The receiver is gone.
    Closed,
    /// The client has not drained for the stall limit.
    Stalled,
}

/// A running generation and the slot its outcome lands in.
struct EngineStream {
    receiver: mpsc::Receiver<EngineMessage>,
    /// Written *before* the `Finished` signal and always written, even when the channel is too full to accept
    /// that signal, so a stalled client's outcome can never be lost.
    terminal: Arc<Mutex<Option<Result<GenerateSummary, EngineError>>>>,
}

/// Sets the cancellation flag when the handler future is dropped, which is what a client disconnect looks like
/// to the server.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Hand one message to the stream consumer without ever blocking the engine for ever. A client that has not
/// drained anything for `stall` is treated as gone and the request is cancelled.
fn deliver(
    sender: &mpsc::Sender<EngineMessage>,
    mut message: EngineMessage,
    cancelled: &AtomicBool,
    stall: Duration,
) -> Delivery {
    let deadline = Instant::now() + stall;
    loop {
        if cancelled.load(Ordering::SeqCst) {
            return Delivery::Closed;
        }
        match sender.try_send(message) {
            Ok(()) => return Delivery::Sent,
            Err(mpsc::error::TrySendError::Closed(_)) => return Delivery::Closed,
            Err(mpsc::error::TrySendError::Full(returned)) => {
                if Instant::now() >= deadline {
                    tracing::warn!(
                        "cancelling a request whose streaming client has not read for {stall:?}"
                    );
                    return Delivery::Stalled;
                }
                message = returned;
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

/// Run one request to the end, publishing every event, and answer with the summary. Dropping the returned
/// future (the client went away) sets the flag and stops the run at its next event.
async fn run_to_completion(
    state: &AppState,
    request: GenerateRequest,
) -> ApiResult<GenerateSummary> {
    let cancelled = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(cancelled.clone());
    let permit = state.queue().await;
    let engine = state.engine().clone();
    let events = state.events().clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut sink = |event: LensEvent| {
            let _ = events.send(event);
            if cancelled.load(Ordering::SeqCst) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let summary = engine.generate(&request, &mut sink);
        drop(permit);
        summary
    })
    .await
    .map_err(|error| ApiError::internal(format!("the engine task failed: {error}")))?;
    drop(guard);
    Ok(result?)
}

/// Start a request on the blocking pool and hand its events to a stream. Dropping the receiver (a disconnected
/// client) closes the channel, which makes the sink break and cancels the request.
async fn start_stream(state: &AppState, request: GenerateRequest) -> EngineStream {
    let permit = state.queue().await;
    let engine = state.engine().clone();
    let events = state.events().clone();
    let stall = state.client_stall();
    let cancelled = Arc::new(AtomicBool::new(false));
    let terminal: Arc<Mutex<Option<Result<GenerateSummary, EngineError>>>> = Arc::default();
    let outcome = terminal.clone();
    let (sender, receiver) = mpsc::channel::<EngineMessage>(state.stream_buffer());
    tokio::task::spawn_blocking(move || {
        let mut sink = |event: LensEvent| {
            let _ = events.send(event.clone());
            match deliver(
                &sender,
                EngineMessage::Event(event),
                cancelled.as_ref(),
                stall,
            ) {
                Delivery::Sent => ControlFlow::Continue(()),
                Delivery::Closed | Delivery::Stalled => ControlFlow::Break(()),
            }
        };
        let result = engine.generate(&request, &mut sink);
        *outcome.lock() = Some(result);
        // The terminal signal is best effort and never waits. If the client is not draining, the outcome above
        // is what the stream reads when the channel closes, and the queue is free immediately.
        let _ = sender.try_send(EngineMessage::Finished);
        drop(permit);
    });
    EngineStream { receiver, terminal }
}

// ---------------------------------------------------------------------------------------------
// Streaming shape
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Shape {
    Chat,
    Raw,
}

fn chunk(
    shape: Shape,
    id: &str,
    model: &str,
    delta: Option<&str>,
    finish: Option<&str>,
    role: bool,
) -> Value {
    match shape {
        Shape::Chat => {
            let mut inner = serde_json::Map::new();
            if role {
                inner.insert("role".to_string(), json!("assistant"));
            }
            if let Some(delta) = delta {
                inner.insert("content".to_string(), json!(delta));
            }
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": now(),
                "model": model,
                "choices": [{ "index": 0, "delta": inner, "finish_reason": finish }],
            })
        }
        Shape::Raw => json!({
            "id": id,
            "object": "text_completion",
            "created": now(),
            "model": model,
            "choices": [{
                "index": 0,
                "text": delta.unwrap_or(""),
                "logprobs": Value::Null,
                "finish_reason": finish,
            }],
        }),
    }
}

fn sse(payload: &Value) -> Bytes {
    Bytes::from(format!("data: {payload}\n\n"))
}

const DONE: &str = "data: [DONE]\n\n";

fn sse_response(
    stream: impl Stream<Item = Result<Bytes, Infallible>> + Send + 'static,
) -> Response {
    let mut response = Body::from_stream(stream).into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    response
}

/// Turn engine messages into SSE frames: text deltas that never split a character, an error frame if the engine
/// failed (and no `finish_reason: stop` in that case), then `[DONE]`.
async fn stream_generation(
    state: &AppState,
    request: GenerateRequest,
    prompt_len: usize,
    shape: Shape,
) -> Response {
    let id = request.request_id.clone();
    let model = state.info().name.clone();
    let detokenizer = state.engine().clone();
    let engine_stream = start_stream(state, request).await;
    let mut receiver = engine_stream.receiver;
    let terminal = engine_stream.terminal;
    let stream = async_stream::stream! {
        if matches!(shape, Shape::Chat) {
            yield Ok::<Bytes, Infallible>(sse(&chunk(shape, &id, &model, Some(""), None, true)));
        }
        let mut ids: Vec<u32> = Vec::new();
        let mut text = IncrementalText::new();
        let mut finish: Option<FinishReason> = None;
        let mut failure: Option<Value> = None;
        while let Some(message) = receiver.recv().await {
            match message {
                EngineMessage::Event(LensEvent::Token {
                    position,
                    phase: TokenPhase::Generated,
                    token,
                    ..
                }) => {
                    if position == (prompt_len + ids.len()) as u32 {
                        ids.push(token.id);
                        if let Ok(full) = detokenizer.detokenize(&ids) {
                            if let Some(delta) = text.push(&full) {
                                yield Ok::<Bytes, Infallible>(sse(&chunk(
                                    shape, &id, &model, Some(&delta), None, false,
                                )));
                            }
                        }
                    }
                }
                EngineMessage::Event(_) => {}
                EngineMessage::Finished => break,
            }
        }
        // The outcome is always in the slot, even when a stalled client's channel was too full for the signal.
        // Taken before the match so no lock guard is alive across a yield.
        let outcome = terminal.lock().take();
        match outcome {
            Some(Ok(summary)) if summary.finish_reason == FinishReason::Cancelled => {
                // The sink broke: the client stopped reading, or the engine gave up. Never dress a truncated
                // answer up as a finished one.
                failure = Some(json!({
                    "message": "the request was cancelled: the client stopped reading",
                    "type": "cancelled",
                    "finish_reason": "cancelled",
                }));
            }
            Some(Ok(summary)) => {
                // A character at the very end may still be a partial sequence; flush it now.
                if let Some(delta) = text.finish(&summary.text) {
                    yield Ok::<Bytes, Infallible>(sse(&chunk(
                        shape, &id, &model, Some(&delta), None, false,
                    )));
                }
                finish = Some(summary.finish_reason);
            }
            Some(Err(error)) => {
                tracing::warn!(%error, "generation failed while streaming");
                failure = Some(ApiError::from(error).payload());
            }
            None => {
                // The blocking task vanished without telling us anything (a panic, say).
                tracing::warn!("the engine stopped without reporting an outcome");
                failure = Some(json!({
                    "message": "the engine stopped without finishing",
                    "type": "internal_error",
                }));
            }
        }
        match failure {
            Some(error) => {
                yield Ok::<Bytes, Infallible>(sse(&json!({ "error": error })));
            }
            None => {
                let reason = finish_reason(finish.unwrap_or(FinishReason::Stop)).to_string();
                yield Ok::<Bytes, Infallible>(sse(&chunk(
                    shape,
                    &id,
                    &model,
                    None,
                    Some(&reason),
                    false,
                )));
            }
        }
        yield Ok::<Bytes, Infallible>(Bytes::from_static(DONE.as_bytes()));
    };
    sse_response(stream)
}

// ---------------------------------------------------------------------------------------------
// Chat completions
// ---------------------------------------------------------------------------------------------

pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    body: Bytes,
) -> ApiResult<Response> {
    let request: ChatRequest = parse_body(&body)?;
    let info = state.info().clone();
    check_model(request.model.as_deref(), &info)?;
    if request.messages.is_empty() {
        return Err(ApiError::invalid("messages must not be empty"));
    }
    let templated = state.engine().render_chat(&request.messages)?;
    let prompt: Vec<u32> = state
        .engine()
        .tokenize(&templated)?
        .into_iter()
        .map(|token| token.id)
        .collect();
    if prompt.is_empty() {
        return Err(ApiError::invalid(
            "the chat template produced no tokens to read",
        ));
    }
    let generate = GenerateRequest {
        request_id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
        prompt,
        max_new_tokens: max_new_tokens(request.max_tokens, &info),
        sampling: sampling(request.temperature, request.top_p, request.seed)?,
        stop_ids: state.engine().stop_ids(),
        lens: lens_options(),
    };
    let prompt_len = generate.prompt.len();
    if request.stream {
        Ok(stream_generation(&state, generate, prompt_len, Shape::Chat).await)
    } else {
        let id = generate.request_id.clone();
        let summary = run_to_completion(&state, generate).await?;
        Ok(Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": now(),
            "model": info.name,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": summary.text },
                "finish_reason": finish_reason(summary.finish_reason),
            }],
            "usage": usage(&summary),
        }))
        .into_response())
    }
}

// ---------------------------------------------------------------------------------------------
// Raw completions
// ---------------------------------------------------------------------------------------------

pub(crate) async fn completions(State(state): State<AppState>, body: Bytes) -> ApiResult<Response> {
    let request: CompletionRequest = parse_body(&body)?;
    let info = state.info().clone();
    check_model(request.model.as_deref(), &info)?;
    if request.prompt.is_empty() {
        return Err(ApiError::invalid("prompt must not be empty"));
    }
    let prompt: Vec<u32> = state
        .engine()
        .tokenize(&request.prompt)?
        .into_iter()
        .map(|token| token.id)
        .collect();
    if prompt.is_empty() {
        return Err(ApiError::invalid("the prompt produced no tokens to read"));
    }
    let generate = GenerateRequest {
        request_id: format!("cmpl-{}", uuid::Uuid::new_v4()),
        prompt,
        max_new_tokens: max_new_tokens(request.max_tokens, &info),
        sampling: sampling(request.temperature, request.top_p, request.seed)?,
        stop_ids: state.engine().stop_ids(),
        lens: lens_options(),
    };
    let prompt_len = generate.prompt.len();
    if request.stream {
        Ok(stream_generation(&state, generate, prompt_len, Shape::Raw).await)
    } else {
        let id = generate.request_id.clone();
        let summary = run_to_completion(&state, generate).await?;
        Ok(Json(json!({
            "id": id,
            "object": "text_completion",
            "created": now(),
            "model": info.name,
            "choices": [{
                "index": 0,
                "text": summary.text,
                "logprobs": Value::Null,
                "finish_reason": finish_reason(summary.finish_reason),
            }],
            "usage": usage(&summary),
        }))
        .into_response())
    }
}

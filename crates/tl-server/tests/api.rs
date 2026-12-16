//! End-to-end tests of the server against the mock engine, through the router and over a real WebSocket.

use axum::body::{Body, Bytes};
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tl_api::{LensEvent, VisitStage};
use tl_server::mock::MockEngine;
use tl_server::{router, AppState, ServerConfig};
use tower::ServiceExt;

fn mock() -> MockEngine {
    MockEngine::with_token_delay(0)
}

fn state() -> AppState {
    AppState::new(Arc::new(mock()), ServerConfig::default())
}

fn keyed_state(key: &str) -> AppState {
    AppState::new(
        Arc::new(mock()),
        ServerConfig {
            api_key: Some(key.to_string()),
            ..ServerConfig::default()
        },
    )
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method(Method::GET)
        .uri(uri)
        .header(header::HOST, "localhost")
        .body(Body::empty())
        .unwrap()
}

fn post(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::HOST, "localhost")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn delete(uri: &str) -> Request<Body> {
    Request::builder()
        .method(Method::DELETE)
        .uri(uri)
        .header(header::HOST, "localhost")
        .body(Body::empty())
        .unwrap()
}

async fn send(app: &axum::Router, request: Request<Body>) -> (StatusCode, Bytes) {
    let response = app.clone().oneshot(request).await.expect("router failed");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body failed")
        .to_bytes();
    (status, bytes)
}

fn json(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes)
        .unwrap_or_else(|error| panic!("not JSON ({error}): {}", String::from_utf8_lossy(bytes)))
}

async fn run_raw(app: &axum::Router, prompt: &str, max_tokens: u32) -> Value {
    let (status, bytes) = send(
        app,
        post(
            "/v1/completions",
            &json!({ "prompt": prompt, "max_tokens": max_tokens }),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    json(&bytes)
}

// ---------------------------------------------------------------------------------------------
// Health and models
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn healthz_is_ok_and_needs_no_key() {
    let app = router(keyed_state("secret"));
    let (status, bytes) = send(&app, get("/healthz")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json(&bytes), json!({ "status": "ok" }));
}

#[tokio::test]
async fn the_queue_reports_who_holds_the_engine_and_who_waits() {
    let state = AppState::new(Arc::new(MockEngine::new()), ServerConfig::new());
    let app = router(state.clone());
    let read = |app: axum::Router| async move { json(&send(&app, get("/lens/queue")).await.1) };
    assert_eq!(
        read(app.clone()).await,
        json!({ "running": false, "waiting": 0 })
    );
    let turn = state.queue().await;
    let second = tokio::spawn({
        let state = state.clone();
        async move { drop(state.queue().await) }
    });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert_eq!(
        read(app.clone()).await,
        json!({ "running": true, "waiting": 1 })
    );
    drop(turn);
    second.await.unwrap();
    assert_eq!(read(app).await, json!({ "running": false, "waiting": 0 }));
}

#[tokio::test]
async fn completions_take_what_openai_clients_send() {
    let app = router(state());
    // Nulls for what is unset, the newer name of max_tokens, content as parts, and a null content.
    let (status, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [
                    { "role": "assistant", "content": null },
                    { "role": "user", "content": [{ "type": "text", "text": "hello" }] },
                ],
                "max_tokens": null,
                "max_completion_tokens": 2,
                "temperature": null,
                "top_p": null,
                "stream": null,
                "stop": null,
                "n": 1,
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", json(&bytes));
    assert_eq!(json(&bytes)["usage"]["completion_tokens"], 2);

    // A stop text cuts the answer where it first appears.
    let plain = run_raw(&app, "hello", 6).await;
    let text = plain["choices"][0]["text"].as_str().unwrap().to_string();
    let middle = text.char_indices().nth(text.chars().count() / 2).unwrap().0;
    let stop: String = text[middle..].chars().take(2).collect();
    let (status, bytes) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": ["hello"], "max_tokens": 6, "stop": [stop] }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", json(&bytes));
    let cut = json(&bytes);
    assert_eq!(cut["choices"][0]["text"], text[..text.find(&stop).unwrap()]);
    assert_eq!(cut["choices"][0]["finish_reason"], "stop");

    // What cannot be honoured is refused, not ignored.
    for body in [
        json!({ "prompt": "hello", "n": 2 }),
        json!({ "prompt": "hello", "stream": true, "stop": "x" }),
        json!({ "prompt": ["a", "b"] }),
    ] {
        let (status, _) = send(&app, post("/v1/completions", &body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    let image = json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url" }] }] });
    let (status, _) = send(&app, post("/v1/chat/completions", &image)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn models_lists_the_engine_name() {
    let state = state();
    let expected = state.info().name.clone();
    let app = router(state);
    let (status, bytes) = send(&app, get("/v1/models")).await;
    assert_eq!(status, StatusCode::OK);
    let body = json(&bytes);
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], expected.as_str());
    assert_eq!(body["data"][0]["object"], "model");
}

#[tokio::test]
async fn unknown_routes_answer_with_a_json_404() {
    let app = router(state());
    let (status, bytes) = send(&app, get("/nope")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json(&bytes)["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn dashboard_assets_are_embedded() {
    let app = router(state());
    for (path, marker) in [
        ("/", "<!doctype html>"),
        ("/app.js", "TensorLens dashboard"),
        ("/views.js", "the stream view"),
        ("/subtitles.js", "the subtitles"),
        ("/circuits.js", "the circuit tools"),
        ("/model3d.js", "the model in 3D"),
        ("/atlas.js", "the field guide"),
        ("/logo.svg", "<svg"),
        ("/favicon.ico", "<svg"),
        ("/style.css", ":root"),
    ] {
        let (status, bytes) = send(&app, get(path)).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains(marker), "{path} is missing {marker}");
    }
}

// ---------------------------------------------------------------------------------------------
// Chat and raw completions
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn chat_completion_has_openai_shape_and_usage() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{ "role": "user", "content": "hello" }],
                "max_tokens": 3,
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body = json(&bytes);
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["index"], 0);
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert!(!body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .is_empty());
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 3);
    let prompt_tokens = body["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 1);
    assert_eq!(
        body["usage"]["total_tokens"].as_u64().unwrap(),
        prompt_tokens + 3
    );
}

#[tokio::test]
async fn chat_completion_takes_the_default_max_tokens() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({ "messages": [{ "role": "user", "content": "hi" }] }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body = json(&bytes);
    let completion = body["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(
        completion > 0 && completion <= 256,
        "completion {completion}"
    );
}

#[tokio::test]
async fn chat_completion_streams_chunks_then_done() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{ "role": "user", "content": "hello" }],
                "max_tokens": 4,
                "stream": true,
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert!(
        text.ends_with("data: [DONE]\n\n"),
        "stream ended with {text:?}"
    );

    let mut content = String::new();
    let mut chunks = 0;
    let mut saw_finish = false;
    for block in text.split("\n\n") {
        let Some(payload) = block.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(payload).expect("a chunk is JSON");
        assert_eq!(chunk["object"], "chat.completion.chunk");
        chunks += 1;
        if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(delta);
        }
        if chunk["choices"][0]["finish_reason"] == "length" {
            saw_finish = true;
        }
    }
    assert!(chunks > 2, "only {chunks} chunks");
    assert!(saw_finish, "no finishing chunk");
    assert_eq!(content, "The quick brown fox");

    // The same chat request without streaming must produce exactly the same text.
    let (status, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{ "role": "user", "content": "hello" }],
                "max_tokens": 4,
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json(&bytes)["choices"][0]["message"]["content"], content);
}

#[tokio::test]
async fn raw_completion_is_untemplated() {
    let app = router(state());
    let body = run_raw(&app, "hello world", 5).await;
    assert!(body["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "The quick brown fox jumps");
    assert_eq!(body["usage"]["completion_tokens"], 5);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn raw_completion_streams_chunks_then_done() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "hello", "max_tokens": 3, "stream": true }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert!(text.contains("text_completion"));
    assert!(text.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn bad_requests_are_json_errors() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        post("/v1/chat/completions", &json!({ "messages": [] })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body = json(&bytes);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("messages"));

    let (status, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({ "messages": [{ "role": "user", "content": "x" }], "temperature": -1 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(json(&bytes)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("temperature"));

    let (status, bytes) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "x", "model": "not-this-one" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(json(&bytes)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("not-this-one"));
}

// ---------------------------------------------------------------------------------------------
// Interventions and their effect on the next request
// ---------------------------------------------------------------------------------------------

async fn token_events(state: &AppState, app: &axum::Router, prompt: &str) -> Vec<LensEvent> {
    let mut events = state.subscribe();
    run_raw(app, prompt, 2).await;
    let mut out = Vec::new();
    while let Ok(event) = events.try_recv() {
        out.push(event);
    }
    out
}

#[tokio::test]
async fn scale_sublayer_to_zero_shows_in_the_traces() {
    let state = state();
    let app = router(state.clone());
    let (status, bytes) = send(
        &app,
        post(
            "/lens/interventions",
            &json!({ "kind": "scale_sublayer", "layer": 0, "site": "attn_out", "factor": 0.0 }),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(json(&bytes)["id"].as_u64().unwrap() > 0);

    let events = token_events(&state, &app, "hello").await;
    let mut checked = 0;
    for event in &events {
        if let LensEvent::Token { visits, .. } = event {
            assert_eq!(visits.len(), 48);
            let first = &visits[0];
            assert_eq!(first.visit, 0);
            assert_eq!(first.attn_norm, 0.0);
            assert!(first.intervened);
            checked += 1;
        }
    }
    assert!(checked > 0, "no token events arrived");
}

#[tokio::test]
async fn loop_passes_shortens_the_visit_list() {
    let state = state();
    let app = router(state.clone());
    let (status, _) = send(
        &app,
        post(
            "/lens/interventions",
            &json!({ "kind": "loop_passes", "passes": 1 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let events = token_events(&state, &app, "hello").await;
    let mut seen = 0;
    for event in &events {
        if let LensEvent::Token { visits, .. } = event {
            // 6 prelude + 12 core + 6 coda
            assert_eq!(visits.len(), 24);
            assert_eq!(visits[23].visit, 23);
            seen += 1;
        }
    }
    assert!(seen > 0);
}

#[tokio::test]
async fn an_ablated_expert_never_appears_in_its_layer() {
    let state = state();
    let info = state.info().clone();
    let app = router(state.clone());
    let (status, _) = send(
        &app,
        post(
            "/lens/interventions",
            &json!({ "kind": "ablate_expert", "layer": 6, "expert": 3 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let events = token_events(&state, &app, "hello").await;
    let mut layer_six = 0;
    for event in &events {
        if let LensEvent::Token { visits, .. } = event {
            for trace in visits {
                let layer = info.visits[trace.visit as usize].layer;
                if layer == 6 {
                    assert_eq!(trace.experts.len(), 8);
                    assert!(
                        !trace.experts.iter().any(|hit| hit.expert == 3),
                        "expert 3 is ablated but shows in visit {}",
                        trace.visit
                    );
                    layer_six += 1;
                }
            }
        }
    }
    assert!(layer_six > 0, "no traces from layer 6 at all");
}

#[tokio::test]
async fn interventions_list_and_delete() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        post(
            "/lens/interventions",
            &json!({ "kind": "ablate_expert", "layer": 2, "expert": 7 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let id = json(&bytes)["id"].as_u64().unwrap();

    let (status, bytes) = send(&app, get("/lens/interventions")).await;
    assert_eq!(status, StatusCode::OK);
    let listed = json(&bytes);
    assert_eq!(listed.as_array().unwrap().len(), 1);
    assert_eq!(listed[0]["id"], id);
    assert_eq!(listed[0]["kind"], "ablate_expert");
    assert_eq!(listed[0]["expert"], 7);

    let (status, _) = send(&app, delete(&format!("/lens/interventions/{id}"))).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (_, bytes) = send(&app, get("/lens/interventions")).await;
    assert_eq!(json(&bytes).as_array().unwrap().len(), 0);

    let (status, _) = send(&app, delete(&format!("/lens/interventions/{id}"))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    send(
        &app,
        post(
            "/lens/interventions",
            &json!({ "kind": "ablate_expert", "layer": 2, "expert": 8 }),
        ),
    )
    .await;
    let (status, _) = send(&app, delete("/lens/interventions")).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (_, bytes) = send(&app, get("/lens/interventions")).await;
    assert_eq!(json(&bytes).as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn invalid_interventions_are_rejected() {
    let app = router(state());
    for body in [
        json!({ "kind": "ablate_expert", "layer": 99, "expert": 1 }),
        json!({ "kind": "ablate_expert", "layer": 1, "expert": 200 }),
        json!({ "kind": "loop_passes", "passes": 9 }),
        json!({ "kind": "scale_dim", "layer": 1, "site": "resid_pre", "dim": 9000, "factor": 0.0 }),
        json!({ "kind": "scale_sublayer", "layer": 1, "site": "resid_pre", "factor": 0.0 }),
        json!({ "kind": "nonsense" }),
    ] {
        let (status, bytes) = send(&app, post("/lens/interventions", &body)).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{body} was accepted: {}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(json(&bytes)["error"]["type"], "invalid_request_error");
    }
}

// ---------------------------------------------------------------------------------------------
// Activation, kernels, tensors, tokenizer
// ---------------------------------------------------------------------------------------------

/// Attention patterns, logits and patching belong to engines that say so in `features`. The mock does not:
/// the routes are there, read their arguments, and pass the engine's refusal on.
#[tokio::test]
async fn circuit_routes_check_their_arguments_and_pass_on_the_engines_refusal() {
    let app = router(state());
    let (status, bytes) = send(&app, get("/lens/info")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json(&bytes)["features"], json!(["writes"]));

    for (request, expected) in [
        (get("/lens/attention"), StatusCode::BAD_REQUEST),
        (get("/lens/attention?visit=x"), StatusCode::BAD_REQUEST),
        (
            get("/lens/attention?visit=0&position=-1"),
            StatusCode::BAD_REQUEST,
        ),
        (get("/lens/attention?visit=0"), StatusCode::NOT_IMPLEMENTED),
        (
            get("/lens/attention?visit=0&position=1"),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post("/lens/logits", &json!({ "position": 0 })),
            StatusCode::BAD_REQUEST,
        ),
        (
            post("/lens/logits", &json!({ "position": 0, "tokens": [1.5] })),
            StatusCode::BAD_REQUEST,
        ),
        (
            post("/lens/logits", &json!({ "position": 0, "tokens": [1, 2] })),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post("/lens/patch", &json!({ "source": "a", "target": "b" })),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/patch",
                &json!({ "source": 3, "target": "b", "answer": 1 }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/patch",
                &json!({ "source": [1, 2], "target": [1, 3], "answer": 1, "sites": ["nowhere"] }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/patch",
                &json!({ "source": [1, 2], "target": [1, 3], "answer": 1, "wrong": 2, "sites": ["head"] }),
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post("/lens/attribute", &json!({ "prompt": "a" })),
            StatusCode::BAD_REQUEST,
        ),
        (
            post("/lens/capture", &json!({ "prompts": "a" })),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/capture",
                &json!({ "prompts": ["a"], "format": "csv" }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            // One label per prompt.
            post(
                "/lens/capture",
                &json!({ "prompts": [[1], [2]], "labels": ["a"] }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            // Two different labels, no more.
            post(
                "/lens/capture",
                &json!({ "prompts": [[1], [2], [3], [4], [5], [6]], "labels": ["a", "a", "b", "b", "c", "c"] }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            // Two prompts of each label at least.
            post(
                "/lens/capture",
                &json!({ "prompts": [[1], [2], [3]], "labels": ["a", "a", "b"] }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/capture",
                &json!({ "prompts": [[1], [2], [3], [4]], "labels": ["a", "a", "b", "b"], "format": "f32" }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            get("/lens/probe/scores?layer=0&positions=1"),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/patch",
                &json!({ "source": "a", "target": "b", "answer": "a", "method": "guess" }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/path",
                &json!({ "source": "a", "target": "b", "answer": "a" }),
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post("/lens/path", &json!({ "source": "a", "target": "b" })),
            StatusCode::BAD_REQUEST,
        ),
        (get("/lens/contrast?layer=0"), StatusCode::BAD_REQUEST),
        (
            get("/lens/features?position=0"),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (get("/lens/features"), StatusCode::BAD_REQUEST),
        (
            get("/lens/feature?feature=1&dictionary=none"),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post(
                "/lens/interventions",
                &json!({ "kind": "scale_feature", "dictionary": "none", "feature": 1, "factor": 0.0 }),
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post(
                "/lens/steer/compare",
                &json!({ "prompt": "a", "layer": 0, "strength": 1.0 }),
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            post("/lens/steer/compare", &json!({ "prompt": "a", "layer": 0 })),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/capture",
                &json!({ "prompts": [[1, 2], [3]], "site": "mlp_out" }),
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post("/lens/attribute", &json!({ "prompt": 3, "answer": 1 })),
            StatusCode::BAD_REQUEST,
        ),
        (
            post(
                "/lens/attribute",
                &json!({ "prompt": [1, 2], "answer": 1, "wrong": 2, "position": 1 }),
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post(
                "/lens/interventions",
                &json!({ "kind": "scale_head", "layer": 0, "head": 0, "factor": 0.0 }),
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            post(
                "/lens/interventions",
                &json!({ "kind": "patch", "layer": 0, "site": "resid_pre", "position": 0, "values": [0.0] }),
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
    ] {
        let what = format!("{} {}", request.method(), request.uri());
        let (status, bytes) = send(&app, request).await;
        assert_eq!(
            status,
            expected,
            "{what}: {}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(json(&bytes)["error"]["message"].is_string(), "{what}");
    }
}

#[tokio::test]
async fn activation_reads_the_last_request() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        get("/lens/activation?visit=3&site=resid_pre&position=0"),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "nothing has run yet: {}",
        String::from_utf8_lossy(&bytes)
    );

    run_raw(&app, "hello world", 2).await;
    let (status, bytes) = send(
        &app,
        get("/lens/activation?visit=3&site=resid_pre&position=0"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body = json(&bytes);
    let values = body["values"].as_array().unwrap();
    assert_eq!(values.len(), 2304);
    assert!(body["norm"].as_f64().unwrap() > 0.0);
    let top = body["top"].as_array().unwrap();
    assert_eq!(top.len(), 20);
    let first = top[0]["value"].as_f64().unwrap().abs();
    let second = top[1]["value"].as_f64().unwrap().abs();
    assert!(first >= second, "top dims are not sorted by magnitude");

    // Deterministic for the same request.
    let (_, again) = send(
        &app,
        get("/lens/activation?visit=3&site=resid_pre&position=0"),
    )
    .await;
    assert_eq!(json(&again)["values"], body["values"]);

    let (status, bytes) = send(
        &app,
        get("/lens/activation?visit=900&site=attn_out&position=0"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(json(&bytes)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("out of range"));

    let (status, _) = send(&app, get("/lens/activation?visit=3&site=nope&position=0")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn kernels_can_be_listed_and_switched() {
    let app = router(state());
    let (status, bytes) = send(&app, get("/lens/kernels")).await;
    assert_eq!(status, StatusCode::OK);
    let slots = json(&bytes);
    let ops: Vec<&str> = slots
        .as_array()
        .unwrap()
        .iter()
        .map(|slot| slot["op"].as_str().unwrap())
        .collect();
    assert_eq!(ops, vec!["matmul", "expert_decode"]);
    assert_eq!(slots[0]["active"], "reference");
    assert_eq!(slots[0]["available"], json!(["reference", "blocked"]));

    let (status, bytes) = send(
        &app,
        post(
            "/lens/kernels",
            &json!({ "op": "matmul", "implementation": "blocked" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json(&bytes)["active"], "blocked");

    let (_, bytes) = send(&app, get("/lens/kernels")).await;
    assert_eq!(json(&bytes)[0]["active"], "blocked");

    let (status, bytes) = send(
        &app,
        post(
            "/lens/kernels",
            &json!({ "op": "matmul", "implementation": "nope" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(json(&bytes)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("nope"));

    let (status, _) = send(
        &app,
        post(
            "/lens/kernels",
            &json!({ "op": "unknown_op", "implementation": "reference" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn tensors_and_their_stats() {
    let app = router(state());
    let (status, bytes) = send(&app, get("/lens/tensors")).await;
    assert_eq!(status, StatusCode::OK);
    let tensors = json(&bytes);
    assert!(tensors.as_array().unwrap().len() >= 3);
    let name = tensors[0]["name"].as_str().unwrap().to_string();
    assert_eq!(tensors[0]["shape"].as_array().unwrap().len(), 2);
    assert!(tensors[0]["bytes"].as_u64().unwrap() > 0);

    let (status, bytes) = send(
        &app,
        get(&format!("/lens/tensors/stats?name={}", url_encode(&name))),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let stats = json(&bytes);
    assert!(stats["count"].as_u64().unwrap() > 0);
    assert!(stats["min"].as_f64().unwrap() < stats["max"].as_f64().unwrap());
    assert!(stats["rms"].as_f64().unwrap() > 0.0);

    let (status, _) = send(&app, get("/lens/tensors/stats?name=missing")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = send(&app, get("/lens/tensors/stats")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

fn url_encode(text: &str) -> String {
    text.replace('%', "%25")
        .replace(' ', "%20")
        .replace('&', "%26")
        .replace('?', "%3F")
        .replace('#', "%23")
        .replace('+', "%2B")
}

#[tokio::test]
async fn tokenize_keeps_whitespace_with_the_following_word() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        post("/lens/tokenize", &json!({ "text": "hello world" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let tokens = json(&bytes)["tokens"].as_array().unwrap().clone();
    assert_eq!(tokens.len(), 2);
    assert_eq!(tokens[0]["text"], "hello");
    assert_eq!(tokens[1]["text"], " world");
    assert_ne!(tokens[0]["id"], tokens[1]["id"]);
    // The ids round-trip through the engine's detokenizer (MockEngine's own test does the decoding).
    let ids: Vec<u32> = tokens
        .iter()
        .map(|t| t["id"].as_u64().unwrap() as u32)
        .collect();
    assert!(ids.iter().all(|id| *id > 0));
    // The same text always gets the same ids.
    let (_, again) = send(
        &app,
        post("/lens/tokenize", &json!({ "text": "hello world" })),
    )
    .await;
    assert_eq!(json(&again)["tokens"], json!(tokens));
}

// ---------------------------------------------------------------------------------------------
// Security
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn an_api_key_protects_every_route_but_healthz() {
    let app = router(keyed_state("secret"));
    let (status, _) = send(&app, get("/healthz")).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send(&app, get("/")).await;
    assert_eq!(status, StatusCode::OK);

    for uri in [
        "/v1/models",
        "/lens/info",
        "/lens/interventions",
        "/lens/tensors",
    ] {
        let (status, bytes) = send(&app, get(uri)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{uri} was open");
        assert_eq!(json(&bytes)["error"]["type"], "invalid_request_error");
    }

    let (status, _) = send(
        &app,
        Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .header(header::HOST, "localhost")
            .header(header::AUTHORIZATION, "Bearer wrong")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, bytes) = send(
        &app,
        Request::builder()
            .method(Method::GET)
            .uri("/lens/info")
            .header(header::HOST, "localhost")
            .header(header::AUTHORIZATION, "Bearer secret")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json(&bytes)["num_layers"], 24);

    // The query-string key is only for the websocket handshake, so it must not open an HTTP route.
    for uri in ["/v1/models?key=secret", "/lens/info?key=secret"] {
        let (status, _) = send(&app, get(uri)).await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "{uri} accepted the query key"
        );
    }
}

#[tokio::test]
async fn a_foreign_host_is_refused_without_a_key() {
    let app = router(state());
    let (status, bytes) = send(
        &app,
        Request::builder()
            .uri("/lens/info")
            .header(header::HOST, "evil.example.com")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(json(&bytes)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Host"));

    // The configured name and loopback names are fine.
    for host in ["127.0.0.1:8090", "localhost", "127.0.0.1"] {
        let (status, _) = send(
            &app,
            Request::builder()
                .uri("/lens/info")
                .header(header::HOST, host)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "host {host}");
    }
}

#[tokio::test]
async fn serve_refuses_a_public_socket_without_a_key() {
    let config = ServerConfig {
        host: "0.0.0.0".to_string(),
        port: 0,
        api_key: None,
        without_key: false,
    };
    let result = tl_server::serve(Arc::new(mock()), config).await;
    let error = result.expect_err("serving 0.0.0.0 without a key must fail");
    assert!(error.to_string().contains("API key"), "{error}");

    let loopback = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        api_key: None,
        without_key: false,
    };
    assert!(tl_server::check_config(&loopback).is_ok());
}

// ---------------------------------------------------------------------------------------------
// The live WebSocket feed
// ---------------------------------------------------------------------------------------------

/// Bind a real loopback socket. These tests need one: if binding fails they fail, they never pass quietly.
async fn spawn_server(state: AppState) -> (String, axum::Router) {
    let app = router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the websocket tests need a listening loopback socket");
    let address = listener.local_addr().unwrap();
    let serving = app.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, serving).await;
    });
    (format!("127.0.0.1:{}", address.port()), app)
}

#[tokio::test]
async fn websocket_streams_every_event_of_a_request() {
    use futures::StreamExt;
    use tokio_tungstenite::tungstenite::Message;

    let state = state();
    let info = state.engine().info();
    let (authority, app) = spawn_server(state).await;
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{authority}/lens/ws"))
        .await
        .expect("websocket handshake failed");
    // Let the upgrade register its subscription before the request starts.
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    let (status, _) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "hello", "max_tokens": 2 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let mut events = Vec::new();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    while tokio::time::Instant::now() < deadline {
        let next = tokio::time::timeout(std::time::Duration::from_secs(5), socket.next()).await;
        let Ok(Some(Ok(message))) = next else {
            break;
        };
        let Message::Text(text) = message else {
            continue;
        };
        let event: LensEvent = serde_json::from_str(&text).expect("a frame is a LensEvent");
        let done = matches!(event, LensEvent::RequestEnd { .. });
        events.push(event);
        if done {
            break;
        }
    }

    assert!(
        matches!(events.first(), Some(LensEvent::RequestStart { .. })),
        "the feed did not start with RequestStart"
    );
    let tokens = events
        .iter()
        .filter(|event| matches!(event, LensEvent::Token { .. }))
        .count();
    assert!(tokens >= 2, "only {tokens} token events");
    match events.last() {
        Some(LensEvent::RequestEnd {
            generated_tokens,
            finish_reason,
            ..
        }) => {
            assert_eq!(*generated_tokens, 2);
            assert_eq!(*finish_reason, tl_api::FinishReason::Length);
        }
        other => panic!("the feed did not end with RequestEnd: {other:?}"),
    }

    // Every trace index matches the schedule the engine reports, and the last visit is the coda.
    let mut saw_generated = false;
    for event in &events {
        if let LensEvent::Token { phase, visits, .. } = event {
            assert_eq!(visits.len(), info.visits.len());
            for trace in visits {
                assert_eq!(
                    info.visits[trace.visit as usize].visit, trace.visit,
                    "trace index and schedule disagree"
                );
            }
            if *phase == tl_api::TokenPhase::Generated {
                saw_generated = true;
                let last = visits.last().unwrap();
                assert_eq!(last.visit as usize, info.visits.len() - 1);
                assert_eq!(
                    info.visits[last.visit as usize].stage,
                    VisitStage::Coda,
                    "the schedule does not end in the coda"
                );
                assert_eq!(info.visits[last.visit as usize].layer, info.num_layers - 1);
            }
        }
    }
    assert!(saw_generated);
}

#[tokio::test]
async fn websocket_accepts_the_key_in_the_query_string() {
    use futures::StreamExt;

    // A key with every awkward character, sent the way the dashboard percent-encodes it.
    let key = "ab+c/d==";
    let (authority, _app) = spawn_server(keyed_state(key)).await;
    let refused = tokio_tungstenite::connect_async(format!("ws://{authority}/lens/ws")).await;
    assert!(refused.is_err(), "an unkeyed websocket got in");

    let (mut socket, _) =
        tokio_tungstenite::connect_async(format!("ws://{authority}/lens/ws?key=ab%2Bc%2Fd%3D%3D"))
            .await
            .expect("the percent-encoded keyed handshake failed");

    // Nothing to report yet; close cleanly and make sure no frame arrives.
    let quiet = tokio::time::timeout(Duration::from_millis(300), socket.next()).await;
    assert!(quiet.is_err(), "the feed spoke without a request");
    let _ = socket.close(None).await;
}

#[tokio::test]
async fn websocket_refuses_another_origin() {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::http::HeaderValue as WsHeaderValue;

    let (authority, _app) = spawn_server(state()).await;

    let mut evil = format!("ws://{authority}/lens/ws")
        .into_client_request()
        .unwrap();
    evil.headers_mut()
        .insert("origin", WsHeaderValue::from_static("http://evil.example"));
    let refused = tokio_tungstenite::connect_async(evil).await;
    assert!(refused.is_err(), "a websocket from another origin got in");

    let mut same = format!("ws://{authority}/lens/ws")
        .into_client_request()
        .unwrap();
    same.headers_mut().insert(
        "origin",
        WsHeaderValue::from_str(&format!("http://{authority}")).unwrap(),
    );
    let accepted = tokio_tungstenite::connect_async(same).await;
    assert!(accepted.is_ok(), "the dashboard's own origin was refused");
}

// ---------------------------------------------------------------------------------------------
// Engine errors map to the right status
// ---------------------------------------------------------------------------------------------

/// An engine that refuses everything, so the status mapping can be checked without a real model.
struct BrokenEngine;

impl tl_api::Engine for BrokenEngine {
    fn info(&self) -> tl_api::ModelInfo {
        mock().info()
    }

    fn tokenize(&self, text: &str) -> tl_api::Result<Vec<tl_api::TokenInfo>> {
        Ok(vec![tl_api::TokenInfo {
            id: 1,
            text: text.to_string(),
        }])
    }

    fn detokenize(&self, _ids: &[u32]) -> tl_api::Result<String> {
        Ok(String::new())
    }

    fn render_chat(&self, _messages: &[tl_api::ChatMessage]) -> tl_api::Result<String> {
        Ok("x".to_string())
    }

    fn stop_ids(&self) -> Vec<u32> {
        Vec::new()
    }

    fn generate(
        &self,
        _request: &tl_api::GenerateRequest,
        _sink: &mut dyn FnMut(LensEvent) -> std::ops::ControlFlow<()>,
    ) -> tl_api::Result<tl_api::GenerateSummary> {
        Err(tl_api::EngineError::Internal(
            "the model fell over".to_string(),
        ))
    }

    fn interventions(&self) -> Vec<tl_api::ActiveIntervention> {
        Vec::new()
    }

    fn add_intervention(&self, _intervention: tl_api::Intervention) -> tl_api::Result<u64> {
        Err(tl_api::EngineError::Unsupported(
            "this engine is read-only".to_string(),
        ))
    }

    fn remove_intervention(&self, _id: u64) -> bool {
        false
    }

    fn clear_interventions(&self) {}

    fn read_activation(
        &self,
        _visit: u16,
        _site: tl_api::Site,
        _position: u32,
    ) -> tl_api::Result<Vec<f32>> {
        Err(tl_api::EngineError::Unsupported(
            "this engine does not keep activations".to_string(),
        ))
    }

    fn kernels(&self) -> Vec<tl_api::KernelSlot> {
        Vec::new()
    }

    fn set_kernel(&self, _op: &str, _implementation: &str) -> tl_api::Result<()> {
        Err(tl_api::EngineError::Unsupported(
            "no kernels here".to_string(),
        ))
    }

    fn tensors(&self) -> Vec<tl_api::TensorInfo> {
        Vec::new()
    }

    fn tensor_stats(&self, _name: &str) -> tl_api::Result<tl_api::TensorStats> {
        Err(tl_api::EngineError::Unsupported(
            "no weights here".to_string(),
        ))
    }
}

#[tokio::test]
async fn engine_errors_become_json_with_sensible_statuses() {
    let state = AppState::new(Arc::new(BrokenEngine), ServerConfig::default());
    let app = router(state);

    let (status, bytes) = send(&app, post("/v1/completions", &json!({ "prompt": "hello" }))).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(json(&bytes)["error"]["type"], "internal_error");
    assert!(json(&bytes)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("fell over"));

    let (status, bytes) = send(
        &app,
        post(
            "/lens/interventions",
            &json!({ "kind": "loop_passes", "passes": 2 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(json(&bytes)["error"]["type"], "unsupported_error");

    let (status, bytes) = send(
        &app,
        post(
            "/lens/kernels",
            &json!({ "op": "matmul", "implementation": "blocked" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(json(&bytes)["error"]["type"], "unsupported_error");

    let (status, bytes) = send(
        &app,
        get("/lens/activation?visit=0&site=resid_pre&position=0"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(json(&bytes)["error"]["type"], "unsupported_error");

    let (status, bytes) = send(&app, get("/lens/tensors/stats?name=anything")).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(json(&bytes)["error"]["type"], "unsupported_error");
}

// ---------------------------------------------------------------------------------------------
// Cross-origin and media-type guards
// ---------------------------------------------------------------------------------------------

fn with_headers(
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Value>,
) -> Request<Body> {
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::HOST, "127.0.0.1:8090");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    builder
        .body(match body {
            Some(value) => Body::from(value.to_string()),
            None => Body::empty(),
        })
        .unwrap()
}

#[tokio::test]
async fn a_request_from_another_origin_is_refused() {
    let app = router(state());
    let body = json!({ "prompt": "hello", "max_tokens": 1 });

    // The dashboard's own origin is fine (the page and the API are the same authority).
    let (status, _) = send(
        &app,
        with_headers(
            Method::POST,
            "/v1/completions",
            &[
                ("origin", "http://127.0.0.1:8090"),
                ("content-type", "application/json"),
            ],
            Some(body.clone()),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // A drive-by page must not be able to add interventions or read the feed.
    let (status, bytes) = send(
        &app,
        with_headers(
            Method::POST,
            "/lens/interventions",
            &[
                ("origin", "http://evil.example"),
                ("content-type", "application/json"),
            ],
            Some(json!({ "kind": "loop_passes", "passes": 1 })),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(json(&bytes)["error"]["type"], "invalid_request_error");
    let (_, listed) = send(&app, get("/lens/interventions")).await;
    assert_eq!(json(&listed).as_array().unwrap().len(), 0);

    let (status, _) = send(
        &app,
        with_headers(
            Method::GET,
            "/lens/interventions",
            &[("origin", "https://evil.example")],
            None,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // Loopback on the wrong port is still another origin, and "null" is never accepted.
    for origin in ["http://127.0.0.1:9999", "null"] {
        let (status, _) = send(
            &app,
            with_headers(
                Method::POST,
                "/lens/tokenize",
                &[("origin", origin), ("content-type", "application/json")],
                Some(json!({ "text": "x" })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "origin {origin} was allowed");
    }
}

#[tokio::test]
async fn post_bodies_must_be_json() {
    let app = router(state());
    let payload = r#"{"kind":"loop_passes","passes":1}"#;
    for content_type in [
        None,
        Some("text/plain"),
        Some("application/x-www-form-urlencoded"),
    ] {
        let mut builder = Request::builder()
            .method(Method::POST)
            .uri("/lens/interventions")
            .header(header::HOST, "localhost");
        if let Some(content_type) = content_type {
            builder = builder.header(header::CONTENT_TYPE, content_type);
        }
        let request = builder.body(Body::from(payload)).unwrap();
        let (status, bytes) = send(&app, request).await;
        assert_eq!(
            status,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "content type {content_type:?} was accepted"
        );
        assert_eq!(json(&bytes)["error"]["type"], "invalid_request_error");
    }
    let (_, listed) = send(&app, get("/lens/interventions")).await;
    assert_eq!(json(&listed).as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn an_empty_api_key_does_not_authenticate_anything() {
    // A blank key is treated as no key, so a loopback request is open and `?key=` is not a password.
    let app = router(keyed_state("  "));
    let (status, _) = send(&app, get("/lens/info")).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send(&app, get("/lens/info?key=")).await;
    assert_eq!(status, StatusCode::OK);

    // And a blank key must not be accepted for a public socket.
    let public = ServerConfig {
        host: "0.0.0.0".to_string(),
        port: 0,
        api_key: Some("   ".to_string()),
        without_key: false,
    };
    assert!(tl_server::check_config(&public).is_err());
}

// ---------------------------------------------------------------------------------------------
// Cancellation and the queue
// ---------------------------------------------------------------------------------------------

fn slow_state() -> AppState {
    AppState::new(
        Arc::new(MockEngine::with_token_delay(50)),
        ServerConfig::default(),
    )
}

async fn response_parts(
    app: &axum::Router,
    request: Request<Body>,
) -> (StatusCode, axum::response::Response) {
    let response = app.clone().oneshot(request).await.expect("router failed");
    (response.status(), response)
}

#[tokio::test]
async fn a_disconnected_non_streaming_client_cancels_its_request() {
    let app = router(slow_state());
    // 17 tokens at 50 ms is about 850 ms of engine work.
    let handle = tokio::spawn({
        let app = app.clone();
        async move {
            send(
                &app,
                post(
                    "/v1/completions",
                    &json!({ "prompt": "hello", "max_tokens": 17 }),
                ),
            )
            .await
        }
    });
    tokio::time::sleep(Duration::from_millis(120)).await;
    handle.abort();
    let _ = handle.await;

    // The sink notices the drop at its next event; the queue must be free well before 850 ms is up.
    tokio::time::sleep(Duration::from_millis(120)).await;
    let started = Instant::now();
    let (status, _) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "hello", "max_tokens": 2 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "the aborted request kept the queue for {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn a_disconnected_streaming_client_cancels_its_request() {
    let app = router(slow_state());
    let (status, response) = response_parts(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{ "role": "user", "content": "hello" }],
                "max_tokens": 17,
                "stream": true,
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let mut body = response.into_body();
    let first = tokio::time::timeout(Duration::from_secs(2), body.frame())
        .await
        .expect("no first frame");
    assert!(first.is_some(), "the stream ended before it started");
    // The client goes away mid-answer.
    drop(body);

    tokio::time::sleep(Duration::from_millis(150)).await;
    let started = Instant::now();
    let (status, _) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "hello", "max_tokens": 2 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "the dropped stream kept the queue for {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn requests_run_one_at_a_time() {
    // Slow enough that, without the queue, two runs would certainly overlap.
    let state = slow_state();
    let app = router(state.clone());
    let mut events = state.subscribe();
    let first = tokio::spawn({
        let app = app.clone();
        async move {
            send(
                &app,
                post(
                    "/v1/completions",
                    &json!({ "prompt": "hello", "max_tokens": 3 }),
                ),
            )
            .await
        }
    });
    let second = tokio::spawn({
        let app = app.clone();
        async move {
            send(
                &app,
                post(
                    "/v1/completions",
                    &json!({ "prompt": "hi", "max_tokens": 3 }),
                ),
            )
            .await
        }
    });
    let (first, second) = tokio::join!(first, second);
    assert_eq!(first.unwrap().0, StatusCode::OK);
    assert_eq!(second.unwrap().0, StatusCode::OK);

    let mut order: Vec<(String, bool)> = Vec::new();
    while let Ok(event) = events.try_recv() {
        match event {
            LensEvent::RequestStart { request_id, .. } => order.push((request_id, true)),
            LensEvent::RequestEnd { request_id, .. } => order.push((request_id, false)),
            _ => {}
        }
    }
    assert_eq!(order.len(), 4, "expected two whole requests, got {order:?}");
    assert!(order[0].1 && !order[1].1, "the first request is not whole");
    assert!(order[2].1 && !order[3].1, "the second request is not whole");
    assert_eq!(order[0].0, order[1].0);
    assert_eq!(order[2].0, order[3].0);
    assert_ne!(order[0].0, order[2].0, "the two requests interleaved");
}

// ---------------------------------------------------------------------------------------------
// Streaming a partial character, and a streamed failure
// ---------------------------------------------------------------------------------------------

fn streamed_text(body: &str, field: &str) -> String {
    let mut text = String::new();
    for block in body.split("\n\n") {
        let Some(payload) = block.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(payload).expect("a chunk is JSON");
        if let Some(delta) = chunk["choices"][0][field].as_str() {
            text.push_str(delta);
        }
    }
    text
}

#[tokio::test]
async fn a_character_split_over_two_tokens_is_streamed_whole() {
    // U+1F600 split after its first two bytes: one token, then the rest.
    let app = router(state_with_bytes(vec![vec![0xF0, 0x9F], vec![0x98, 0x80]]));
    let (status, bytes) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "x", "max_tokens": 2, "stream": true }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body = String::from_utf8_lossy(&bytes).to_string();
    let text = streamed_text(&body, "text");
    assert_eq!(text, "😀");
    assert!(
        !text.contains('\u{FFFD}'),
        "the partial character leaked into the stream: {text:?}"
    );
    assert!(body.ends_with("data: [DONE]\n\n"));

    // The non-streamed answer is the same text.
    let body = run_raw(&app, "x", 2).await;
    assert_eq!(body["choices"][0]["text"], "😀");
}

#[tokio::test]
async fn a_lone_invalid_byte_is_flushed_at_the_end_of_the_stream() {
    let app = router(state_with_bytes(vec![vec![0xFF]]));
    let (status, bytes) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "x", "max_tokens": 1, "stream": true }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let text = streamed_text(&String::from_utf8_lossy(&bytes), "text");
    assert_eq!(text, "\u{FFFD}", "the invalid byte was dropped");
}

#[tokio::test]
async fn a_streamed_engine_error_is_reported_not_hidden() {
    let app = router(AppState::new(
        Arc::new(BrokenEngine),
        ServerConfig::default(),
    ));
    let (status, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{ "role": "user", "content": "x" }],
                "stream": true,
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body = String::from_utf8_lossy(&bytes).to_string();
    assert!(body.contains("\"error\""), "no error frame in {body:?}");
    assert!(
        body.contains("fell over"),
        "the message is missing: {body:?}"
    );
    assert!(
        !body.contains("\"finish_reason\":\"stop\""),
        "a failed stream reported stop: {body:?}"
    );
    assert!(body.ends_with("data: [DONE]\n\n"));
}

fn state_with_bytes(pieces: Vec<Vec<u8>>) -> AppState {
    AppState::new(
        Arc::new(MockEngine::with_generated_bytes(0, pieces)),
        ServerConfig::default(),
    )
}

// ---------------------------------------------------------------------------------------------
// A keyed server on a public name, and a client that stops reading
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a_keyed_server_accepts_its_own_origin_on_a_public_name() {
    // `--host 0.0.0.0 --api-key secret`, a browser on the LAN opening http://192.168.1.4:8090/.
    let state = AppState::new(
        Arc::new(mock()),
        ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8090,
            api_key: Some("secret".to_string()),
            without_key: false,
        },
    );
    let app = router(state);
    let ask = |origin: &str| {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/completions")
            .header(header::HOST, "192.168.1.4:8090")
            .header(header::ORIGIN, origin)
            .header(header::AUTHORIZATION, "Bearer secret")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({ "prompt": "hello", "max_tokens": 1 }).to_string(),
            ))
            .unwrap()
    };

    let (status, bytes) = send(&app, ask("http://192.168.1.4:8090")).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );

    let (status, _) = send(&app, ask("http://evil.example")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // The origin is fine but the key is missing: 401, so the origin rule did not mask the auth rule.
    let unkeyed = Request::builder()
        .method(Method::POST)
        .uri("/v1/completions")
        .header(header::HOST, "192.168.1.4:8090")
        .header(header::ORIGIN, "http://192.168.1.4:8090")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "prompt": "hello", "max_tokens": 1 }).to_string(),
        ))
        .unwrap();
    assert_eq!(send(&app, unkeyed).await.0, StatusCode::UNAUTHORIZED);

    // An IPv6 host: an unbracketed literal must not have its last group eaten as a port.
    let state = AppState::new(
        Arc::new(mock()),
        ServerConfig {
            host: "fd00::5".to_string(),
            port: 8090,
            api_key: Some("secret".to_string()),
            without_key: false,
        },
    );
    let app = router(state);
    let v6 = Request::builder()
        .method(Method::GET)
        .uri("/lens/info")
        .header(header::HOST, "[fd00::5]:8090")
        .header(header::ORIGIN, "http://[fd00::5]:8090")
        .header(header::AUTHORIZATION, "Bearer secret")
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&app, v6).await.0, StatusCode::OK);
}

#[tokio::test]
async fn a_stalled_streaming_client_is_cut_off_and_frees_the_queue() {
    // 17 tokens at 50 ms is about 850 ms of work; the client never reads, so the two-slot channel fills and the
    // sink must give up after the stall limit instead of holding the queue for the rest of the answer.
    let state = AppState::new(
        Arc::new(MockEngine::with_token_delay(50)),
        ServerConfig::default(),
    )
    .with_client_stall(Duration::from_millis(150))
    .with_stream_buffer(2);
    let app = router(state);

    let (status, response) = response_parts(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{ "role": "user", "content": "hello" }],
                "max_tokens": 17,
                "stream": true,
            }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Hold the body without polling it at all.
    let body = response.into_body();
    tokio::time::sleep(Duration::from_millis(700)).await;

    let started = Instant::now();
    let (status, _) = send(
        &app,
        post(
            "/v1/completions",
            &json!({ "prompt": "hello", "max_tokens": 2 }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "a stalled stream kept the queue for {:?}",
        started.elapsed()
    );

    // The client is still there, so it must be told the request was cancelled, never that it stopped normally.
    let bytes = body.collect().await.expect("body").to_bytes();
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert!(
        text.contains("cancelled"),
        "no cancellation frame in {text:?}"
    );
    assert!(
        !text.contains("\"finish_reason\":\"stop\""),
        "a cancelled stream reported stop: {text:?}"
    );
    assert!(text.ends_with("data: [DONE]\n\n"));
}

// ---------------------------------------------------------------------------------------------
// The trace in the response body
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a_completion_returns_its_trace_when_asked() {
    let app = router(state());
    let plain = run_raw(&app, "hello world", 3).await;
    assert!(plain.get("lens").is_none(), "a trace nobody asked for");

    let (status, bytes) = send(
        &app,
        post(
            "/v1/completions",
            &json!({
                "prompt": "hello world",
                "max_tokens": 3,
                "lens": { "trace": true, "top_k": 2, "next_top_k": 4 },
            }),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let body = json(&bytes);
    let tokens = body["lens"]["tokens"].as_array().expect("lens.tokens");
    assert!(body["lens"]["generation_seconds"].as_f64().unwrap() >= 0.0);
    assert!(body["lens"]["prompt_seconds"].is_number());
    let prompt = body["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    assert!(tokens.len() >= prompt + 2, "{} token events", tokens.len());
    for (index, token) in tokens.iter().enumerate() {
        assert_eq!(token["type"], "token");
        assert_eq!(token["request_id"], body["id"]);
        assert_eq!(token["position"], index as u64);
        assert_eq!(token["next"].as_array().unwrap().len(), 4);
        let visits = token["visits"].as_array().unwrap();
        assert!(!visits.is_empty());
        assert!(visits
            .iter()
            .all(|visit| visit["lens"].as_array().unwrap().len() == 2));
    }

    // The write lens is off until it is asked for.
    assert!(tokens.iter().all(|token| token["visits"]
        .as_array()
        .unwrap()
        .iter()
        .all(|visit| visit["attn_writes"].as_array().unwrap().is_empty()
            && visit["mlp_writes"].as_array().unwrap().is_empty())));
    let (status, bytes) = send(
        &app,
        post(
            "/v1/completions",
            &json!({
                "prompt": "hello world",
                "max_tokens": 2,
                "lens": { "trace": true, "writes": 3 },
            }),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    for token in json(&bytes)["lens"]["tokens"].as_array().unwrap() {
        for visit in token["visits"].as_array().unwrap() {
            for part in ["attn_writes", "mlp_writes"] {
                let written = visit[part].as_array().unwrap();
                assert_eq!(written.len(), 3, "{part}");
                assert!(written
                    .iter()
                    .all(|entry| entry["token"]["text"].is_string()
                        && entry["logit"].as_f64().unwrap() > 0.0
                        && entry["standout"].as_f64().unwrap() > 0.0));
                assert!(written
                    .windows(2)
                    .all(|pair| pair[0]["standout"].as_f64() >= pair[1]["standout"].as_f64()));
            }
        }
    }

    // Prompt tokens can be left out, and the lens switched off.
    let (_, bytes) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 3,
                "lens": { "trace": true, "top_k": 0, "trace_prompt": false },
            }),
        ),
    )
    .await;
    let body = json(&bytes);
    let tokens = body["lens"]["tokens"].as_array().expect("lens.tokens");
    assert!(tokens
        .iter()
        .filter(|token| !token["visits"].as_array().unwrap().is_empty())
        .all(|token| token["phase"] == "generated"
            && token["visits"][0]["lens"].as_array().unwrap().is_empty()));

    for bad in [
        json!({ "prompt": "x", "stream": true, "lens": { "trace": true } }),
        json!({ "prompt": "x", "lens": { "top_k": 200 } }),
        json!({ "prompt": "x", "lens": { "writes": 200 } }),
        json!({ "prompt": "x", "lens": { "tracee": true } }),
    ] {
        let (status, bytes) = send(&app, post("/v1/completions", &bad)).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
    }
}

#[tokio::test]
async fn a_chat_request_carries_the_models_settings() {
    let app = router(state());
    let (_, bytes) = send(&app, get("/lens/info")).await;
    let info = json(&bytes);
    assert_eq!(info["settings"][0]["name"], "reasoning_effort");
    assert_eq!(info["settings"][0]["default"], "high");
    let chat = |extra: Value| {
        let mut body =
            json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 2 });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        post("/v1/chat/completions", &body)
    };
    let (status, plain) = send(&app, chat(json!({}))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, low) = send(&app, chat(json!({ "reasoning_effort": "low" }))).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&low));
    // The setting reaches the template: the prompt the model read is longer by the effort line.
    assert!(
        json(&low)["usage"]["prompt_tokens"].as_u64()
            > json(&plain)["usage"]["prompt_tokens"].as_u64()
    );
    let (status, _) = send(&app, chat(json!({ "reasoning_effort": null }))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, bytes) = send(&app, chat(json!({ "reasoning_effort": "enormous" }))).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
}

#[tokio::test]
async fn models_are_listed_and_switched() {
    use tl_server::models::{ModelChoice, Models};
    let choice = |name: &str, memory_bytes: u64| ModelChoice {
        name: name.to_string(),
        detail: "mock".to_string(),
        memory_bytes,
        loader: Arc::new(|| Ok(Arc::new(MockEngine::new()) as Arc<dyn tl_api::Engine>)),
    };
    let models = Models::new(
        vec![choice("small", 1), choice("large", 64 << 30)],
        "small",
        Arc::new(MockEngine::new()),
    )
    .with_free_memory(|| Some(4 << 30));
    let app = router(AppState::with_models(models, ServerConfig::default()));
    let (status, bytes) = send(&app, get("/lens/models")).await;
    assert_eq!(status, StatusCode::OK);
    let listed = json(&bytes);
    assert_eq!(listed["models"][0]["active"], true);
    assert_eq!(listed["models"][1]["loaded"], false);
    assert_eq!(listed["free_memory_bytes"], 4u64 << 30);

    // The large model does not fit beside the small one, so the small one goes.
    let (status, bytes) = send(&app, post("/lens/models", &json!({ "name": "large" }))).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let switched = json(&bytes);
    assert_eq!(switched["active"], "large");
    assert_eq!(switched["unloaded"], json!(["small"]));
    assert_eq!(switched["models"][0]["loaded"], false);
    assert_eq!(switched["models"][1]["active"], true);
    // The server still answers, from the new model.
    let (status, _) = send(&app, get("/lens/info")).await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = send(&app, post("/lens/models", &json!({ "name": "missing" }))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

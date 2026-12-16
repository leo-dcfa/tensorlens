//! The terminal dashboard's line to the engine: the server's own routes, called in this process.
//!
//! The web dashboard reaches the engine over HTTP and a websocket. The terminal one runs in the same process
//! as the server, so it hands its requests straight to the same router and listens to the same feed of lens
//! events: one API, two dashboards, and nothing the terminal can do that a script over HTTP cannot.

use std::sync::mpsc::Sender;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::Value;
use tl_api::LensEvent;
use tl_server::AppState;
use tokio::runtime::Handle;
use tokio::sync::broadcast::error::RecvError;
use tokio::task::JoinHandle;
use tower::ServiceExt;

/// What a request was for: the app uses it to put the reply in the right place.
#[derive(Debug, Clone, PartialEq)]
pub enum Ask {
    SelectModel(String),
    Attention {
        request: String,
        position: u32,
        visit: u16,
    },
    Attribution {
        request: String,
        position: u32,
    },
    Patching,
    Changes,
    ChangeAdded,
    ChangeRemoved,
}

/// Something that happened off the screen's thread.
#[derive(Debug)]
pub enum Message {
    /// One event of the live feed.
    Event(LensEvent),
    /// The feed dropped events because the screen fell behind.
    Lagged,
    /// More of the text being generated.
    Text(String),
    /// The generation ended: an error if it failed.
    Generated(Result<(), String>),
    /// The answer to a request.
    Reply(Ask, Result<Value, String>),
}

/// The engine as the dashboard sees it.
#[derive(Clone)]
pub struct Link {
    router: Router,
    key: Option<String>,
    runtime: Handle,
    messages: Sender<Message>,
}

impl Link {
    /// A link to `state`'s engine. Lens events start flowing to `messages` at once.
    pub fn new(state: AppState, runtime: Handle, messages: Sender<Message>) -> Self {
        let key = tl_server::configured_key(state.config()).map(str::to_string);
        let mut events = state.subscribe();
        let feed = messages.clone();
        runtime.spawn(async move {
            loop {
                let message = match events.recv().await {
                    Ok(event) => Message::Event(event),
                    Err(RecvError::Lagged(_)) => Message::Lagged,
                    Err(RecvError::Closed) => break,
                };
                if feed.send(message).is_err() {
                    break;
                }
            }
        });
        Link {
            router: tl_server::router(state),
            key,
            runtime,
            messages,
        }
    }

    fn request(&self, method: Method, path: &str, body: Option<&Value>) -> Request<Body> {
        let mut request = Request::builder().method(method).uri(path);
        if let Some(key) = &self.key {
            request = request.header(header::AUTHORIZATION, format!("Bearer {key}"));
        }
        let body = match body {
            Some(body) => {
                request = request.header(header::CONTENT_TYPE, "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        request.body(body).expect("a request built from constants")
    }

    /// Send a request; its answer arrives as a [`Message::Reply`] carrying `ask`.
    pub fn ask(&self, ask: Ask, method: Method, path: &str, body: Option<Value>) {
        let request = self.request(method, path, body.as_ref());
        let router = self.router.clone();
        let messages = self.messages.clone();
        self.runtime.spawn(async move {
            let result = call(router, request).await;
            let _ = messages.send(Message::Reply(ask, result));
        });
    }

    /// Start a generation. Its text arrives as [`Message::Text`], its trace on the live feed, and its end
    /// as [`Message::Generated`]. Aborting the task stops the engine at the next token.
    pub fn generate(&self, path: &'static str, body: Value) -> JoinHandle<()> {
        let request = self.request(Method::POST, path, Some(&body));
        let router = self.router.clone();
        let messages = self.messages.clone();
        self.runtime.spawn(async move {
            let result = stream(router, request, &messages).await;
            let _ = messages.send(Message::Generated(result));
        })
    }
}

/// The message of an error body, or the body itself when it is not the server's error shape.
fn error_text(status: StatusCode, body: &[u8]) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|value| value["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| {
            let text = String::from_utf8_lossy(body);
            if text.trim().is_empty() {
                format!("the engine answered {status}")
            } else {
                text.trim().to_string()
            }
        })
}

async fn call(router: Router, request: Request<Body>) -> Result<Value, String> {
    let Ok(response) = router.oneshot(request).await;
    let status = response.status();
    let body = response
        .into_body()
        .collect()
        .await
        .map_err(|error| format!("the answer could not be read: {error}"))?
        .to_bytes();
    if !status.is_success() {
        return Err(error_text(status, &body));
    }
    if body.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(&body).map_err(|error| format!("the answer is not JSON: {error}"))
}

/// The text deltas and the error, if any, of the server-sent events in `buffer`. What is left in `buffer`
/// is the start of an event that has not fully arrived.
fn drain_events(buffer: &mut Vec<u8>) -> (Vec<String>, Option<String>) {
    let mut texts = Vec::new();
    let mut error = None;
    while let Some(end) = buffer.windows(2).position(|pair| pair == b"\n\n") {
        let event: Vec<u8> = buffer.drain(..end + 2).collect();
        let event = String::from_utf8_lossy(&event);
        for line in event.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<Value>(data.trim()) else {
                continue;
            };
            if let Some(message) = value["error"]["message"].as_str() {
                error = Some(message.to_string());
            }
            let choice = &value["choices"][0];
            let text = choice["text"]
                .as_str()
                .or_else(|| choice["delta"]["content"].as_str());
            if let Some(text) = text.filter(|text| !text.is_empty()) {
                texts.push(text.to_string());
            }
        }
    }
    (texts, error)
}

async fn stream(
    router: Router,
    request: Request<Body>,
    messages: &Sender<Message>,
) -> Result<(), String> {
    let Ok(response) = router.oneshot(request).await;
    let status = response.status();
    let mut body = response.into_body();
    if !status.is_success() {
        let bytes = body
            .collect()
            .await
            .map(|body| body.to_bytes())
            .unwrap_or_default();
        return Err(error_text(status, &bytes));
    }
    let mut buffer = Vec::new();
    let mut failure = None;
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|error| format!("the stream broke: {error}"))?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        buffer.extend_from_slice(&data);
        let (texts, error) = drain_events(&mut buffer);
        for text in texts {
            if messages.send(Message::Text(text)).is_err() {
                return Ok(());
            }
        }
        failure = failure.or(error);
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_read_as_they_complete() {
        let mut buffer = b"data: {\"choices\":[{\"text\":\" Par\"}]}\n\ndata: {\"choi".to_vec();
        let (texts, error) = drain_events(&mut buffer);
        assert_eq!(texts, [" Par"]);
        assert!(error.is_none());
        assert_eq!(buffer, b"data: {\"choi");
        buffer.extend_from_slice(b"ces\":[{\"delta\":{\"content\":\"is\"}}]}\n\ndata: [DONE]\n\n");
        let (texts, error) = drain_events(&mut buffer);
        assert_eq!(texts, ["is"]);
        assert!(error.is_none() && buffer.is_empty());
        let mut buffer = b"data: {\"error\":{\"message\":\"the engine stopped\"}}\n\n".to_vec();
        assert_eq!(
            drain_events(&mut buffer).1.as_deref(),
            Some("the engine stopped")
        );
    }

    #[test]
    fn an_error_body_is_read_for_its_message() {
        let body = br#"{"error":{"message":"no such layer","type":"invalid_request_error"}}"#;
        assert_eq!(error_text(StatusCode::BAD_REQUEST, body), "no such layer");
        assert_eq!(
            error_text(StatusCode::BAD_GATEWAY, b""),
            "the engine answered 502 Bad Gateway"
        );
    }
}

//! The tensorlens server: an HTTP and WebSocket front end for a [`tl_api::Engine`], plus the dashboard.
//!
//! The engine runs one request at a time and blocks while it does, so generation always happens on the blocking
//! pool behind a queue; everything else (the live feed, interventions, activations) is reachable while a request
//! runs. The dashboard is embedded in the binary, so the server needs no working directory.

mod error;
mod features;
pub mod mock;
pub mod models;
mod openai;
mod probe;
mod project;
mod routes;
mod state;
mod steer;
mod text;

pub use error::ApiError;
pub use state::{AppState, ServerConfig, DEFAULT_HOST, DEFAULT_PORT};
pub use text::IncrementalText;

use axum::body::Body;
use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde_json::json;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;
use tl_api::Engine;

/// Build the whole API. The returned router carries its own state, so `Router::into_service` and
/// `tower::ServiceExt::oneshot` work without any further setup.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(routes::healthz))
        .route("/v1/models", get(routes::models))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .route("/lens/info", get(routes::info))
        .route(
            "/lens/models",
            get(routes::list_models).post(routes::select_model),
        )
        .route("/lens/queue", get(routes::queue))
        .route("/lens/ws", get(routes::ws))
        .route(
            "/lens/interventions",
            get(routes::interventions)
                .post(routes::add_intervention)
                .delete(routes::clear_interventions),
        )
        .route(
            "/lens/interventions/{id}",
            delete(routes::remove_intervention),
        )
        .route("/lens/activation", get(routes::activation))
        .route("/lens/attention", get(routes::attention))
        .route("/lens/logits", post(routes::logits))
        .route("/lens/patch", post(routes::patch))
        .route("/lens/path", post(routes::path))
        .route("/lens/attribute", post(routes::attribute))
        .route("/lens/capture", post(routes::capture))
        .route("/lens/probe/scores", get(routes::probe_scores))
        .route("/lens/features", get(features::reading))
        .route("/lens/feature", get(features::detail))
        .route("/lens/contrast", get(steer::vector))
        .route("/lens/steer/compare", post(steer::compare))
        .route(
            "/lens/kernels",
            get(routes::kernels).post(routes::set_kernel),
        )
        .route("/lens/tensors", get(routes::tensors))
        .route("/lens/tensors/stats", get(routes::tensor_stats))
        .route("/lens/tokenize", post(routes::tokenize))
        .route("/", get(routes::index))
        .route("/index.html", get(routes::index))
        .route("/app.js", get(routes::app_js))
        .route("/views.js", get(routes::views_js))
        .route("/subtitles.js", get(routes::subtitles_js))
        .route("/circuits.js", get(routes::circuits_js))
        .route("/model3d.js", get(routes::model3d_js))
        .route("/atlas.js", get(routes::atlas_js))
        .route("/style.css", get(routes::style_css))
        .route("/logo.svg", get(routes::logo_svg))
        .route("/favicon.ico", get(routes::favicon))
        .fallback(routes::not_found)
        .layer(
            tower_http::trace::TraceLayer::new_for_http()
                // Only the method and the path: a query string can carry an API key (the WS handshake).
                .make_span_with(|request: &Request<Body>| {
                    tracing::debug_span!(
                        "request",
                        method = %request.method(),
                        path = %request.uri().path()
                    )
                }),
        )
        .layer(middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}

/// The key this configuration actually enforces. An empty or whitespace-only key is no key at all: otherwise
/// `?key=` would match it and a public socket would be wide open.
pub fn configured_key(config: &ServerConfig) -> Option<&str> {
    config
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
}

/// Check that this configuration may be served: a non-loopback socket needs a key, because otherwise anyone who
/// can reach the port can steer the model.
pub fn check_config(config: &ServerConfig) -> anyhow::Result<()> {
    if configured_key(config).is_none() && !is_loopback_host(&config.host) {
        if !config.without_key {
            anyhow::bail!(
                "refusing to listen on non-loopback host {:?} without an API key: set one with --api-key or \
                 TENSORLENS_API_KEY, bind to 127.0.0.1, or pass --without-key on a network you trust",
                config.host
            );
        }
        // The Host and Origin rules compare against one concrete name, so "every interface" cannot be open.
        if config
            .host
            .parse::<IpAddr>()
            .is_ok_and(|address| address.is_unspecified())
        {
            anyhow::bail!(
                "--without-key needs one concrete address to serve (a tailnet address, say), not {:?}",
                config.host
            );
        }
        tracing::warn!(
            "serving {} with no API key: every device that can reach it can run and steer the model",
            config.host
        );
    }
    Ok(())
}

fn is_loopback_host(host: &str) -> bool {
    let host = host.trim_matches(['[', ']']);
    match host.parse::<IpAddr>() {
        Ok(address) => address.is_loopback(),
        Err(_) => host.eq_ignore_ascii_case("localhost"),
    }
}

/// Bind and serve until the process ends. Returns an error instead of binding when [`check_config`] refuses.
pub async fn serve(engine: Arc<dyn Engine>, config: ServerConfig) -> anyhow::Result<()> {
    serve_models(models::Models::single(engine), config).await
}

/// [`serve`] for a server that can switch between several models.
pub async fn serve_models(models: models::Models, config: ServerConfig) -> anyhow::Result<()> {
    check_config(&config)?;
    let bind = config.bind_addr();
    let state = AppState::with_models(models, config);
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(&bind)
        .await
        .map_err(|error| anyhow::anyhow!("cannot bind {bind}: {error}"))?;
    let address = listener.local_addr()?;
    tracing::info!(%address, "TensorLens is listening");
    axum::serve(listener, app)
        .await
        .map_err(|error| anyhow::anyhow!("the server stopped: {error}"))
}

// ---------------------------------------------------------------------------------------------
// The guard
// ---------------------------------------------------------------------------------------------

fn is_public(method: &Method, path: &str) -> bool {
    if path == "/healthz" {
        return true;
    }
    *method == Method::GET
        && matches!(
            path,
            "/" | "/index.html"
                | "/app.js"
                | "/views.js"
                | "/subtitles.js"
                | "/circuits.js"
                | "/model3d.js"
                | "/atlas.js"
                | "/style.css"
                | "/logo.svg"
                | "/favicon.ico"
        )
}

fn error_response(status: StatusCode, kind: &'static str, message: &str) -> Response {
    (
        status,
        Json(json!({ "error": { "message": message, "type": kind } })),
    )
        .into_response()
}

async fn guard(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let path = request.uri().path().to_string();
    // A browser attaches Origin to cross-origin writes and to every websocket handshake, and websockets are
    // not covered by the same-origin policy. A page on another site must not be able to read the live feed or
    // add interventions, so anything from a foreign origin is refused, key or no key.
    if !origin_is_allowed(&request, state.config()) {
        return error_response(
            StatusCode::FORBIDDEN,
            "invalid_request_error",
            "refusing a request whose Origin is not this server",
        );
    }
    if is_public(request.method(), &path) {
        return next.run(request).await;
    }
    // Every POST takes a JSON body. Requiring the type forces a CORS preflight for a drive-by page, which then
    // fails because this server sends no CORS headers.
    if request.method() == Method::POST && !has_json_content_type(&request) {
        return error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "POST bodies must be sent as application/json",
        );
    }
    match configured_key(state.config()) {
        Some(expected) => {
            let header = request
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.strip_prefix("Bearer "))
                .map(str::trim)
                .map(str::to_string);
            // A browser cannot set a header on a WebSocket, so the WS handshake alone may carry the key in the
            // query string. Nowhere else, so keys stay out of server and proxy logs for ordinary requests.
            let query = if path == "/lens/ws" {
                query_key(request.uri())
            } else {
                None
            };
            let supplied = header.or(query);
            if !supplied.is_some_and(|key| constant_time_eq(key.as_bytes(), expected.as_bytes())) {
                return (
                    StatusCode::UNAUTHORIZED,
                    [(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"))],
                    Json(json!({
                        "error": {
                            "message": "missing or invalid API key",
                            "type": "invalid_request_error",
                        }
                    })),
                )
                    .into_response();
            }
        }
        None => {
            if !host_is_allowed(&request, state.config()) {
                return error_response(
                    StatusCode::FORBIDDEN,
                    "invalid_request_error",
                    "unexpected Host header; set an API key to serve other names",
                );
            }
        }
    }
    next.run(request).await
}

/// `?key=...` from the websocket handshake only, percent-decoded by axum's form decoder and trimmed.
///
/// That decoder is lenient: `%2B` becomes `+`, a malformed `%ZZ` is kept literally and invalid UTF-8 becomes
/// U+FFFD. Leniency is safe here because the result is only ever compared against the configured key, and it
/// means a key with `+`, `/` or `=` (base64) survives the round trip. The trim matches the header path and
/// [`configured_key`], so `?key=secret%20` and `?key=secret` are the same key.
fn query_key(uri: &axum::http::Uri) -> Option<String> {
    let params: HashMap<String, String> = Query::try_from_uri(uri).ok()?.0;
    params.get("key").map(|key| key.trim().to_string())
}

fn has_json_content_type(request: &Request) -> bool {
    request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(|value| {
            value
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/json")
        })
        .unwrap_or(false)
}

/// A request that a browser sends from another site carries that site in `Origin`. The origin must be http(s)
/// and its authority must be the authority the request was addressed to: same scheme family, host and port.
///
/// Without a key the socket can only be loopback (see [`check_config`]), so a same-origin page must also sit on
/// a loopback or configured name. With a key that extra rule does not apply: the key is the authorisation, a
/// cross-site page does not have it, and the dashboard must keep working when the server is bound to `0.0.0.0`,
/// `::`, a tailnet name or a proxy name.
fn origin_is_allowed(request: &Request, config: &ServerConfig) -> bool {
    let Some(origin) = request.headers().get(header::ORIGIN) else {
        return true;
    };
    let Ok(origin) = origin.to_str() else {
        return false;
    };
    if origin.eq_ignore_ascii_case("null") {
        return false;
    }
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    if !(scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")) {
        return false;
    }
    if authority.contains(['/', '?', '#']) || authority.is_empty() {
        return false;
    }
    let Some(addressed) = request_authority(request) else {
        // An Origin with nothing to compare it against is not trustworthy.
        return false;
    };
    if !authority.eq_ignore_ascii_case(&addressed) {
        return false;
    }
    if configured_key(config).is_none() {
        let origin_host = strip_port(authority);
        if !(is_loopback_host(&origin_host)
            || origin_host.eq_ignore_ascii_case(&strip_port(&config.host)))
        {
            return false;
        }
    }
    true
}

/// The authority the request was addressed to: the `Host` header, or the URI authority on HTTP/2.
fn request_authority(request: &Request) -> Option<String> {
    request
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string)
        .or_else(|| {
            request
                .uri()
                .authority()
                .map(|authority| authority.as_str().to_string())
        })
}

/// DNS-rebinding guard: with no key, only the configured name and loopback names are acceptable.
fn host_is_allowed(request: &Request, config: &ServerConfig) -> bool {
    let Some(header) = request_authority(request) else {
        // A request without any authority only exists on a loopback socket, which check_config guarantees.
        return true;
    };
    let host = strip_port(&header);
    if is_loopback_host(&host) || host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.eq_ignore_ascii_case(&strip_port(&config.host))
}

fn strip_port(host: &str) -> String {
    if let Some(rest) = host.strip_prefix('[') {
        // IPv6 literal, possibly with a port: [::1]:8090
        if let Some((inside, _)) = rest.split_once(']') {
            return inside.to_string();
        }
        return host.to_string();
    }
    if host.matches(':').count() > 1 {
        // A bare IPv6 literal such as `fd00::5` or `::`: the last group is not a port.
        return host.to_string();
    }
    match host.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
            name.to_string()
        }
        _ => host.to_string(),
    }
}

/// Compare without leaking where the first difference is.
pub fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0u8;
    for (a, b) in left.iter().zip(right) {
        difference |= a ^ b;
    }
    difference == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_names() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.2"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("localhost"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.4"));
        assert!(!is_loopback_host("example.com"));
    }

    #[test]
    fn hosts_with_ports() {
        assert_eq!(strip_port("localhost:8090"), "localhost");
        assert_eq!(strip_port("127.0.0.1"), "127.0.0.1");
        assert_eq!(strip_port("[::1]:8090"), "::1");
        assert_eq!(strip_port("[::1]"), "::1");
    }

    #[test]
    fn constant_time_comparison() {
        assert!(constant_time_eq(b"hunter2", b"hunter2"));
        assert!(!constant_time_eq(b"hunter2", b"hunter3"));
        assert!(!constant_time_eq(b"hunter2", b"hunter22"));
    }

    #[test]
    fn an_open_address_must_be_asked_for_and_be_concrete() {
        let open = |host: &str| ServerConfig {
            host: host.to_string(),
            port: 8090,
            api_key: None,
            without_key: true,
        };
        assert!(check_config(&open("100.64.0.7")).is_ok());
        assert!(check_config(&open("0.0.0.0")).is_err());
        assert!(check_config(&open("::")).is_err());
        assert!(check_config(&ServerConfig {
            without_key: false,
            ..open("100.64.0.7")
        })
        .is_err());
    }

    #[test]
    fn non_loopback_without_key_is_refused() {
        let config = ServerConfig {
            host: "0.0.0.0".to_string(),
            ..ServerConfig::default()
        };
        assert!(check_config(&config).is_err());
        let keyed = ServerConfig {
            api_key: Some("secret".to_string()),
            ..config
        };
        assert!(check_config(&keyed).is_ok());
    }

    #[test]
    fn a_blank_key_is_no_key() {
        let public = ServerConfig {
            host: "0.0.0.0".to_string(),
            ..ServerConfig::default()
        };
        for blank in ["", "   ", "\t"] {
            let config = ServerConfig {
                api_key: Some(blank.to_string()),
                ..public.clone()
            };
            assert!(
                check_config(&config).is_err(),
                "a blank key ({blank:?}) must not allow a public socket"
            );
            assert_eq!(configured_key(&config), None);
        }
        let real = ServerConfig {
            api_key: Some("  secret  ".to_string()),
            ..public
        };
        assert_eq!(configured_key(&real), Some("secret"));
        assert!(check_config(&real).is_ok());
    }

    fn request(host: &str, origin: Option<&str>) -> Request {
        let mut builder = Request::builder()
            .uri("/lens/info")
            .header(header::HOST, host);
        if let Some(origin) = origin {
            builder = builder.header(header::ORIGIN, origin);
        }
        builder.body(Body::empty()).unwrap()
    }

    #[test]
    fn origins_must_match_the_served_authority() {
        let config = ServerConfig::default();
        assert!(origin_is_allowed(&request("127.0.0.1:8090", None), &config));
        assert!(origin_is_allowed(
            &request("127.0.0.1:8090", Some("http://127.0.0.1:8090")),
            &config
        ));
        assert!(origin_is_allowed(
            &request("localhost:8090", Some("http://localhost:8090")),
            &config
        ));
        for origin in [
            "http://evil.example",
            "https://evil.example:8090",
            "http://127.0.0.1:9999",
            "http://127.0.0.1",
            "null",
            "file://127.0.0.1",
            "ws://127.0.0.1:8090",
            "http://127.0.0.1:8090/path",
        ] {
            assert!(
                !origin_is_allowed(&request("127.0.0.1:8090", Some(origin)), &config),
                "{origin} was allowed"
            );
        }
    }

    #[test]
    fn with_a_key_the_dashboard_works_on_a_public_name() {
        // `--host 0.0.0.0 --api-key K`, a browser on another machine opening http://192.168.1.4:8090/.
        let config = ServerConfig {
            host: "0.0.0.0".to_string(),
            api_key: Some("secret".to_string()),
            port: 8090,
            without_key: false,
        };
        assert!(origin_is_allowed(
            &request("192.168.1.4:8090", Some("http://192.168.1.4:8090")),
            &config
        ));
        // Another site is still refused, whatever its name looks like.
        assert!(!origin_is_allowed(
            &request("192.168.1.4:8090", Some("http://evil.example")),
            &config
        ));
        assert!(!origin_is_allowed(
            &request("192.168.1.4:8090", Some("http://192.168.1.4:9999")),
            &config
        ));
        // And without a key the loopback rule still applies on a public name.
        let public = ServerConfig {
            host: "0.0.0.0".to_string(),
            ..ServerConfig::default()
        };
        assert!(!origin_is_allowed(
            &request("192.168.1.4:8090", Some("http://192.168.1.4:8090")),
            &public
        ));
    }

    #[test]
    fn bare_ipv6_hosts_keep_their_groups() {
        assert_eq!(strip_port("fd00::5"), "fd00::5");
        assert_eq!(strip_port("[fd00::5]:8090"), "fd00::5");
        assert_eq!(strip_port("::"), "::");
        assert_eq!(strip_port("::1"), "::1");
        assert_eq!(strip_port("[::1]:8090"), "::1");
        assert_eq!(strip_port("127.0.0.1:8090"), "127.0.0.1");
        assert_eq!(strip_port("localhost"), "localhost");
    }

    #[test]
    fn a_configured_host_may_be_the_origin() {
        let config = ServerConfig {
            host: "tensorlens.lan".to_string(),
            api_key: Some("secret".to_string()),
            ..ServerConfig::default()
        };
        assert!(origin_is_allowed(
            &request("tensorlens.lan:8090", Some("http://tensorlens.lan:8090")),
            &config
        ));
        assert!(!origin_is_allowed(
            &request("tensorlens.lan:8090", Some("http://other.lan:8090")),
            &config
        ));
    }

    #[test]
    fn the_query_key_is_decoded_and_trimmed() {
        let uri = axum::http::Uri::from_static("/lens/ws?key=ab%2Bc%2Fd%3D%3D");
        assert_eq!(query_key(&uri).as_deref(), Some("ab+c/d=="));
        // A trailing encoded space (a key typed into a prompt, or a copied URL) is not part of the key.
        let padded = axum::http::Uri::from_static("/lens/ws?key=secret%20");
        assert_eq!(query_key(&padded).as_deref(), Some("secret"));
        let both = axum::http::Uri::from_static("/lens/ws?key=%20secret%20");
        assert_eq!(query_key(&both).as_deref(), Some("secret"));
        let plain = axum::http::Uri::from_static("/lens/ws?key=secret&x=1");
        assert_eq!(query_key(&plain).as_deref(), Some("secret"));
        let others = axum::http::Uri::from_static("/lens/ws?other=1");
        assert_eq!(query_key(&others), None);
        let none = axum::http::Uri::from_static("/lens/ws");
        assert_eq!(query_key(&none), None);
    }

    #[test]
    fn query_decoding_is_lenient_but_never_surprising() {
        let encoded = axum::http::Uri::from_static("/lens/ws?key=a%2Bb%2Fc%3D%3D");
        assert_eq!(query_key(&encoded).as_deref(), Some("a+b/c=="));
        // A malformed escape is kept literally, not rejected: it can only ever fail to match a real key.
        let malformed = axum::http::Uri::from_static("/lens/ws?key=ab%ZZcd");
        assert_eq!(query_key(&malformed).as_deref(), Some("ab%ZZcd"));
    }

    #[test]
    fn post_bodies_must_be_json() {
        let json_request = Request::builder()
            .method(Method::POST)
            .uri("/lens/tokenize")
            .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
            .body(Body::empty())
            .unwrap();
        assert!(has_json_content_type(&json_request));
        for wrong in ["text/plain", "application/x-www-form-urlencoded", ""] {
            let request = Request::builder()
                .method(Method::POST)
                .uri("/lens/tokenize")
                .header(header::CONTENT_TYPE, wrong)
                .body(Body::empty())
                .unwrap();
            assert!(!has_json_content_type(&request), "{wrong:?} was accepted");
        }
        let missing = Request::builder()
            .method(Method::POST)
            .uri("/lens/tokenize")
            .body(Body::empty())
            .unwrap();
        assert!(!has_json_content_type(&missing));
    }
}

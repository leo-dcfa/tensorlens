//! Shared server state: the engine behind a queue, the live event feed and the configuration.

use crate::models::Models;
use std::sync::Arc;
use std::time::Duration;
use tl_api::{Engine, LensEvent, ModelInfo};
use tokio::sync::{broadcast, OwnedMutexGuard};

/// Where the server listens unless told otherwise.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Which port the server uses unless told otherwise.
pub const DEFAULT_PORT: u16 = 8090;
/// How many events a dashboard may fall behind before it is dropped.
pub const EVENT_BUFFER: usize = 512;
/// How long a streaming client may refuse to drain its channel before its request is cancelled.
pub const DEFAULT_CLIENT_STALL: Duration = Duration::from_secs(30);
/// How long one websocket frame may take to leave before that client is closed.
pub const DEFAULT_WS_SEND_TIMEOUT: Duration = Duration::from_secs(5);
/// How many events a streaming response may queue for its client.
pub const DEFAULT_STREAM_BUFFER: usize = 64;

/// How to listen and how to protect the listening socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    /// When set, every route except `/healthz` and the dashboard assets needs it.
    pub api_key: Option<String>,
    /// Serve a non-loopback address with no key. Only for a private network whose every device is trusted
    /// (a tailnet, say): anyone who can reach the port can run and steer the model.
    pub without_key: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            api_key: None,
            without_key: false,
        }
    }
}

impl ServerConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// `host:port`, as `TcpListener::bind` wants it.
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// Everything a handler needs. Cheap to clone; every clone shares the same engine and queue.
#[derive(Clone)]
pub struct AppState {
    models: Arc<Models>,
    config: ServerConfig,
    events: broadcast::Sender<LensEvent>,
    gate: Arc<tokio::sync::Mutex<()>>,
    client_stall: Duration,
    ws_send_timeout: Duration,
    stream_buffer: usize,
    probes: Arc<std::sync::Mutex<Option<ProbeSet>>>,
    /// Jobs that asked for the queue and have not got it yet.
    waiting: Arc<std::sync::atomic::AtomicUsize>,
}

/// The probes fitted by the last labelled capture: one per layer, for the model they were fitted on.
#[derive(Debug, Clone)]
pub struct ProbeSet {
    pub model: String,
    pub site: tl_api::Site,
    pub layers: Vec<u16>,
    /// A negative score reads as the first label, a positive one as the second.
    pub labels: [String; 2],
    pub probes: Vec<crate::probe::Probe>,
    /// Per layer, the mean activation of the second label's prompts minus the first's: the contrast
    /// steering vector.
    pub directions: Vec<Vec<f32>>,
}

impl AppState {
    pub fn new(engine: Arc<dyn Engine>, config: ServerConfig) -> Self {
        Self::with_models(Models::single(engine), config)
    }

    /// A server that can switch between several models.
    pub fn with_models(models: Models, config: ServerConfig) -> Self {
        let (events, _) = broadcast::channel(EVENT_BUFFER);
        Self {
            models: Arc::new(models),
            config,
            events,
            gate: Arc::new(tokio::sync::Mutex::new(())),
            client_stall: DEFAULT_CLIENT_STALL,
            ws_send_timeout: DEFAULT_WS_SEND_TIMEOUT,
            stream_buffer: DEFAULT_STREAM_BUFFER,
            probes: Arc::new(std::sync::Mutex::new(None)),
            waiting: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    /// How long a streaming client may refuse to drain before its request is cancelled. Tests shorten this.
    pub fn with_client_stall(mut self, stall: Duration) -> Self {
        self.client_stall = stall;
        self
    }

    /// How long one websocket frame may take to leave before that client is dropped.
    pub fn with_ws_send_timeout(mut self, timeout: Duration) -> Self {
        self.ws_send_timeout = timeout;
        self
    }

    /// How many events a streaming response may queue for its client.
    pub fn with_stream_buffer(mut self, buffer: usize) -> Self {
        self.stream_buffer = buffer.max(1);
        self
    }

    pub fn client_stall(&self) -> Duration {
        self.client_stall
    }

    pub fn ws_send_timeout(&self) -> Duration {
        self.ws_send_timeout
    }

    pub fn stream_buffer(&self) -> usize {
        self.stream_buffer
    }

    /// The active model.
    pub fn engine(&self) -> Arc<dyn Engine> {
        self.models.engine()
    }

    pub fn models(&self) -> &Arc<Models> {
        &self.models
    }

    /// The active model as it was when it became active. The static facts (name, sizes, limits) never change; the
    /// visit schedule can, when an intervention loops the core a different number of times, so `/lens/info`
    /// answers from `engine().info()` instead and this snapshot is only for those static facts.
    pub fn info(&self) -> Arc<ModelInfo> {
        self.models.info()
    }

    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    pub fn events(&self) -> &broadcast::Sender<LensEvent> {
        &self.events
    }

    pub fn subscribe(&self) -> broadcast::Receiver<LensEvent> {
        self.events.subscribe()
    }

    /// The one-at-a-time generation queue. Hold the guard for as long as the engine runs.
    /// Keep the probes of the last labelled capture, replacing any before.
    pub fn set_probes(&self, probes: ProbeSet) {
        *self
            .probes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(probes);
    }

    pub fn probes(&self) -> Option<ProbeSet> {
        self.probes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub async fn queue(&self) -> OwnedMutexGuard<()> {
        use std::sync::atomic::Ordering;
        /// Counts a job as waiting until it gets its turn or gives up.
        struct Waiting(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for Waiting {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let _waiting = Waiting(self.waiting.clone());
        self.gate.clone().lock_owned().await
    }

    /// Whether a job holds the engine now, and how many wait for it.
    pub fn load(&self) -> (bool, usize) {
        (
            self.gate.try_lock().is_err(),
            self.waiting.load(std::sync::atomic::Ordering::SeqCst),
        )
    }
}

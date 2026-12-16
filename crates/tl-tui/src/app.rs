//! The terminal dashboard's state, and what keys and the engine's messages do to it. Nothing here draws.

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::Duration;

use axum::http::Method;
use ratatui::crossterm::event::{
    KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::layout::{Position, Rect};
use serde::Deserialize;
use serde_json::{json, Value};
use tl_api::{
    ActiveIntervention, AttentionPattern, Attribution, Intervention, ModelInfo, PassFilter,
    PatchGrid, PatchSite, Site, TokenInfo,
};
use tl_server::models::ModelStatus;
use tl_server::AppState;
use tokio::task::JoinHandle;

use crate::link::{Ask, Link, Message};
use crate::run::{Reading, Run};

/// Tokens per sublayer the write lens is asked for: enough for the layers of a token to show more than the
/// subtitles do. The web dashboard asks for as many.
const WRITES_TOP_K: u8 = 8;
const MAX_TOKENS: u32 = 256;

/// The views, in the order of their tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Flow,
    Subtitles,
    Attention,
    Attribution,
    Patching,
    Changes,
}

impl View {
    pub const ALL: [View; 6] = [
        View::Flow,
        View::Subtitles,
        View::Attention,
        View::Attribution,
        View::Patching,
        View::Changes,
    ];

    pub fn name(self) -> &'static str {
        match self {
            View::Flow => "Token flow",
            View::Subtitles => "Subtitles",
            View::Attention => "Attention",
            View::Attribution => "Attribution",
            View::Patching => "Patching",
            View::Changes => "Changes",
        }
    }

    fn index(self) -> usize {
        View::ALL.iter().position(|view| *view == self).unwrap_or(0)
    }
}

/// Where keys go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    /// Typing the prompt.
    Prompt,
    /// Moving around the view.
    View,
    /// Typing one of the patching view's fields.
    Field,
    /// Typing how many tokens the next request may generate.
    Tokens,
}

/// What a cell of the token flow is coloured by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    Lens,
    Stream,
    Attention,
    Mlp,
}

impl Metric {
    pub fn name(self) -> &'static str {
        match self {
            Metric::Lens => "how sure the logit lens is",
            Metric::Stream => "size of the residual stream",
            Metric::Attention => "size of what attention wrote",
            Metric::Mlp => "size of what the MLP wrote",
        }
    }

    fn next(self) -> Metric {
        match self {
            Metric::Lens => Metric::Stream,
            Metric::Stream => Metric::Attention,
            Metric::Attention => Metric::Mlp,
            Metric::Mlp => Metric::Lens,
        }
    }
}

/// A line of text being typed.
#[derive(Debug, Clone, Default)]
pub struct Input {
    pub text: String,
    /// The caret, in characters from the start.
    pub caret: usize,
}

impl Input {
    pub fn new(text: &str) -> Self {
        Input {
            text: text.to_string(),
            caret: text.chars().count(),
        }
    }

    fn byte(&self, caret: usize) -> usize {
        self.text
            .char_indices()
            .nth(caret)
            .map_or(self.text.len(), |(index, _)| index)
    }

    pub fn insert(&mut self, text: &str) {
        let at = self.byte(self.caret);
        self.text.insert_str(at, text);
        self.caret += text.chars().count();
    }

    /// A key that edits the line. False when the key is not one.
    pub fn key(&mut self, key: KeyEvent) -> bool {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('u') if control => {
                self.text.clear();
                self.caret = 0;
            }
            KeyCode::Char('a') if control => self.caret = 0,
            KeyCode::Char('e') if control => self.caret = self.text.chars().count(),
            KeyCode::Char(c) if !control && !key.modifiers.contains(KeyModifiers::ALT) => {
                self.insert(c.encode_utf8(&mut [0; 4]));
            }
            KeyCode::Backspace if self.caret > 0 => {
                let (from, to) = (self.byte(self.caret - 1), self.byte(self.caret));
                self.text.replace_range(from..to, "");
                self.caret -= 1;
            }
            KeyCode::Delete if self.caret < self.text.chars().count() => {
                let (from, to) = (self.byte(self.caret), self.byte(self.caret + 1));
                self.text.replace_range(from..to, "");
            }
            KeyCode::Backspace | KeyCode::Delete => {}
            KeyCode::Left => self.caret = self.caret.saturating_sub(1),
            KeyCode::Right => self.caret = (self.caret + 1).min(self.text.chars().count()),
            KeyCode::Home => self.caret = 0,
            KeyCode::End => self.caret = self.text.chars().count(),
            _ => return false,
        }
        true
    }
}

/// Something fetched for a place in the run, and the place it was fetched for.
#[derive(Debug)]
pub struct Fetched<K, T> {
    pub key: Option<K>,
    pending: Option<K>,
    pub value: Option<T>,
    pub error: Option<String>,
}

impl<K: PartialEq + Clone, T> Fetched<K, T> {
    fn new() -> Self {
        Fetched {
            key: None,
            pending: None,
            value: None,
            error: None,
        }
    }

    /// Whether `key` has to be asked for: it is neither what is held nor on its way.
    fn wants(&self, key: &K) -> bool {
        self.key.as_ref() != Some(key) && self.pending.as_ref() != Some(key)
    }

    pub fn loading(&self) -> bool {
        self.pending.is_some()
    }

    fn arrived(&mut self, key: K, result: Result<T, String>) {
        if self.pending.as_ref() != Some(&key) {
            return; // An answer to a question that has been replaced since.
        }
        self.pending = None;
        self.key = Some(key);
        match result {
            Ok(value) => {
                self.value = Some(value);
                self.error = None;
            }
            Err(error) => {
                self.value = None;
                self.error = Some(error);
            }
        }
    }

    fn forget(&mut self) {
        *self = Fetched::new();
    }
}

/// The answer to a patching sweep.
#[derive(Debug, Clone, Deserialize)]
pub struct Patching {
    pub method: String,
    pub target_tokens: Vec<TokenInfo>,
    pub answer: TokenInfo,
    #[serde(default)]
    pub wrong: Option<TokenInfo>,
    pub source_metric: f32,
    pub target_metric: f32,
    pub grids: Vec<PatchGrid>,
}

/// The patching view: two prompts, the token to measure, and the sweep's result.
#[derive(Debug)]
pub struct PatchForm {
    /// The clean prompt, the corrupted one, the answer, and the token to compare it with.
    pub fields: [Input; 4],
    pub field: usize,
    pub site: usize,
    pub estimate: bool,
    pub pending: bool,
    pub result: Option<Patching>,
    pub error: Option<String>,
}

impl PatchForm {
    pub const LABELS: [&'static str; 4] =
        ["Clean prompt", "Corrupted prompt", "Answer", "Instead of"];
    pub const SITES: [PatchSite; 4] = [
        PatchSite::ResidPre,
        PatchSite::AttnOut,
        PatchSite::MlpOut,
        PatchSite::Head,
    ];

    pub fn site_name(site: PatchSite) -> &'static str {
        match site {
            PatchSite::ResidPre => "residual stream",
            PatchSite::AttnOut => "attention output",
            PatchSite::MlpOut => "MLP output",
            PatchSite::Head => "attention heads",
        }
    }
}

/// Something on the screen that the mouse can land on. A frame says where each one is as it draws it
/// ([`App::mark`]), so a click means what the screen shows at that cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hit {
    View(View),
    Prompt,
    Token(usize),
    Visit(usize),
    /// A token at a layer visit: a cell of the token flow, a word of the subtitles.
    Cell {
        token: usize,
        visit: usize,
    },
    Layer(usize),
    Head(usize),
    HeadOf {
        layer: usize,
        head: usize,
    },
    /// A field of the patching form.
    Field(usize),
    /// The number of tokens to generate: a click there and the number can be typed.
    Tokens,
    Change(usize),
    Model(usize),
    /// A key named on the screen, pressed by clicking its name.
    Key(KeyCode, KeyModifiers),
    /// A key of the views, whatever has the keyboard.
    ViewKey(KeyCode),
    /// Part of what is open over the dashboard, with nothing to do.
    Nothing,
    /// Beside what is open over the dashboard: a click there closes it.
    Outside,
}

/// The list of models, open over the dashboard.
#[derive(Debug)]
pub struct ModelPicker {
    pub list: Vec<ModelStatus>,
    pub at: usize,
    /// The model being switched to, while the engine loads it.
    pub switching: Option<String>,
}

/// How the dashboard was started.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Where the same engine is served over HTTP, if it is.
    pub address: Option<String>,
    /// Why there is no address, said where the address would be.
    pub note: Option<String>,
    /// The file standard error is written to while the dashboard owns the screen.
    pub log: Option<PathBuf>,
    /// A prompt to start with.
    pub prompt: Option<String>,
}

pub struct App {
    state: AppState,
    link: Link,
    messages: Receiver<Message>,
    pub options: Options,
    pub info: Arc<ModelInfo>,
    pub focus: Focus,
    pub view: View,
    pub prompt: Input,
    pub max_tokens: u32,
    /// The number being typed in place of `max_tokens`, while the keyboard is there.
    pub typed_tokens: String,
    /// Where the keyboard was before it, and goes back to.
    tokens_from: Focus,
    /// Ask the next request for the write lens, which the subtitles read.
    pub writes: bool,
    /// Send the prompt as a chat message, for a model that has a chat template.
    pub chat: bool,
    pub run: Run,
    /// The text generated by the request this dashboard started.
    pub answer: String,
    task: Option<JoinHandle<()>>,
    /// A request was sent and its first event has not arrived.
    awaiting: bool,
    /// The run on screen was started here, so `answer` is its text.
    pub own: bool,
    pub error: Option<String>,
    pub status: String,
    /// The token the cursor is on: an index into the run's columns.
    pub token: usize,
    /// The layer visit the cursor is on. Past the end means the last one.
    visit: usize,
    /// Keep the cursor on the newest token while a run arrives.
    follow: bool,
    pub metric: Metric,
    pub reading: Reading,
    pub attention: Fetched<(String, u32, u16), AttentionPattern>,
    pub head: usize,
    pub attribution: Fetched<(String, u32), Attribution>,
    pub patch: PatchForm,
    pub changes: Vec<ActiveIntervention>,
    pub change: usize,
    pub models: Option<ModelPicker>,
    pub help: bool,
    pub quit: bool,
    /// Where the last frame put what can be clicked. Later entries lie on top of earlier ones.
    hits: RefCell<Vec<(Rect, Hit)>>,
}

impl App {
    pub fn new(state: AppState, link: Link, messages: Receiver<Message>, options: Options) -> Self {
        let info = state.info();
        let prompt = Input::new(options.prompt.as_deref().unwrap_or(""));
        let app = App {
            writes: info.features.iter().any(|feature| feature == "writes"),
            info,
            state,
            link,
            messages,
            options,
            focus: Focus::Prompt,
            view: View::Flow,
            prompt,
            max_tokens: 16,
            typed_tokens: String::new(),
            tokens_from: Focus::Prompt,
            chat: false,
            run: Run::default(),
            answer: String::new(),
            task: None,
            awaiting: false,
            own: false,
            error: None,
            status: String::new(),
            token: 0,
            visit: usize::MAX,
            follow: true,
            metric: Metric::Lens,
            reading: Reading::default(),
            attention: Fetched::new(),
            head: 0,
            attribution: Fetched::new(),
            patch: PatchForm {
                fields: Default::default(),
                field: 0,
                site: 0,
                estimate: false,
                pending: false,
                result: None,
                error: None,
            },
            changes: Vec::new(),
            change: 0,
            models: None,
            help: false,
            quit: false,
            hits: RefCell::new(Vec::new()),
        };
        app.link
            .ask(Ask::Changes, Method::GET, "/lens/interventions", None);
        app
    }

    // ---- What the views read ---------------------------------------------------------------------

    pub fn has_writes(&self) -> bool {
        self.info.features.iter().any(|feature| feature == "writes")
    }

    /// Whether a request started here is still being answered.
    pub fn generating(&self) -> bool {
        self.task.is_some()
    }

    /// Whether an answer from the engine is still on its way.
    pub fn busy(&self) -> bool {
        self.generating()
            || self.run.running
            || self.attention.loading()
            || self.attribution.loading()
            || self.patch.pending
            || self
                .models
                .as_ref()
                .is_some_and(|picker| picker.switching.is_some())
    }

    /// The layer visit the cursor is on.
    pub fn visit(&self) -> usize {
        self.visit.min(self.run.visits().saturating_sub(1))
    }

    /// The layer a visit runs.
    pub fn layer_of(&self, visit: usize) -> u16 {
        self.info
            .visits
            .get(visit)
            .map_or(visit as u16, |info| info.layer)
    }

    /// The text the run on screen generated.
    pub fn generated(&self) -> String {
        if self.own {
            self.answer.clone()
        } else {
            self.run.text()
        }
    }

    /// The last line written to the log, while the engine is busy with something that reports there.
    pub fn log_line(&self) -> Option<String> {
        let path = self.options.log.as_ref()?;
        let text = std::fs::read(path).ok()?;
        let tail = &text[text.len().saturating_sub(600)..];
        String::from_utf8_lossy(tail)
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(str::to_string)
    }

    // ---- The engine's messages -------------------------------------------------------------------

    /// Take what has arrived, waiting up to `wait` for the first message. True when anything came.
    pub fn pump(&mut self, wait: Duration) -> bool {
        let mut any = false;
        if !wait.is_zero() {
            if let Ok(message) = self.messages.recv_timeout(wait) {
                self.on_message(message);
                any = true;
            }
        }
        while let Ok(message) = self.messages.try_recv() {
            self.on_message(message);
            any = true;
        }
        self.sync();
        any
    }

    fn on_message(&mut self, message: Message) {
        match message {
            Message::Event(event) => {
                let before = self.run.request_id.clone();
                self.run.apply(event);
                if self.run.request_id != before {
                    self.own = std::mem::take(&mut self.awaiting);
                    self.token = 0;
                    self.follow = true;
                    self.attention.forget();
                    self.attribution.forget();
                }
                if self.follow {
                    self.token = self.run.columns.len().saturating_sub(1);
                }
            }
            Message::Lagged => {
                self.status = "the screen fell behind the engine: some tokens are missing".into();
            }
            Message::Text(text) => {
                if self.task.is_some() {
                    self.answer.push_str(&text);
                }
            }
            Message::Generated(result) => {
                self.task = None;
                self.awaiting = false;
                if let Err(error) = result {
                    self.error = Some(error);
                }
            }
            Message::Reply(ask, result) => self.on_reply(ask, result),
        }
    }

    fn on_reply(&mut self, ask: Ask, result: Result<Value, String>) {
        fn parse<T: serde::de::DeserializeOwned>(
            result: Result<Value, String>,
        ) -> Result<T, String> {
            result.and_then(|value| {
                serde_json::from_value(value)
                    .map_err(|error| format!("the engine's answer was not understood: {error}"))
            })
        }
        match ask {
            Ask::SelectModel(name) => {
                self.models = None;
                match result {
                    Ok(_) => {
                        self.info = self.state.info();
                        self.writes = self.has_writes();
                        self.chat = self.chat && self.info.chat;
                        self.run = Run::default();
                        self.answer.clear();
                        self.token = 0;
                        self.visit = usize::MAX;
                        self.attention.forget();
                        self.attribution.forget();
                        self.patch.result = None;
                        self.status = format!("{} is loaded", self.info.name);
                        self.refresh_changes();
                    }
                    Err(error) => self.error = Some(format!("{name}: {error}")),
                }
            }
            Ask::Attention {
                request,
                position,
                visit,
            } => self
                .attention
                .arrived((request, position, visit), parse(result)),
            Ask::Attribution { request, position } => {
                self.attribution.arrived((request, position), parse(result))
            }
            Ask::Patching => {
                self.patch.pending = false;
                match parse::<Patching>(result) {
                    Ok(result) => {
                        self.patch.result = Some(result);
                        self.patch.error = None;
                    }
                    Err(error) => self.patch.error = Some(error),
                }
            }
            Ask::Changes => match parse::<Vec<ActiveIntervention>>(result) {
                Ok(changes) => {
                    self.changes = changes;
                    self.change = self.change.min(self.changes.len().saturating_sub(1));
                }
                Err(error) => self.error = Some(error),
            },
            Ask::ChangeAdded | Ask::ChangeRemoved => {
                match result {
                    Ok(_) if ask == Ask::ChangeAdded => {
                        self.status = "added: it applies to every request from now on".into();
                    }
                    Ok(_) => {}
                    Err(error) => self.error = Some(error),
                }
                // What was measured on the unchanged model no longer describes this one.
                self.attribution.forget();
                self.refresh_changes();
            }
        }
    }

    fn refresh_changes(&self) {
        self.link
            .ask(Ask::Changes, Method::GET, "/lens/interventions", None);
    }

    /// Ask for what the view on screen shows and does not have yet.
    fn sync(&mut self) {
        if self.run.running || self.run.columns.is_empty() {
            return;
        }
        let Some(column) = self.run.columns.get(self.token) else {
            return;
        };
        if column.visits.is_empty() {
            return;
        }
        let request = self.run.request_id.clone();
        match self.view {
            View::Attention => {
                let visit = self.visit() as u16;
                let key = (request.clone(), column.position, visit);
                if self.attention.wants(&key) {
                    self.attention.pending = Some(key);
                    self.link.ask(
                        Ask::Attention {
                            request,
                            position: column.position,
                            visit,
                        },
                        Method::GET,
                        &format!("/lens/attention?visit={visit}&position={}", column.position),
                        None,
                    );
                }
            }
            View::Attribution => {
                let key = (request.clone(), column.position);
                let Some(answer) = self.run.chosen(self.token).map(|token| token.id) else {
                    return;
                };
                if self.attribution.wants(&key) {
                    self.attribution.pending = Some(key);
                    let prompt: Vec<u32> = self.run.columns[..=self.token]
                        .iter()
                        .map(|column| column.token.id)
                        .collect();
                    self.link.ask(
                        Ask::Attribution {
                            request,
                            position: column.position,
                        },
                        Method::POST,
                        "/lens/attribute",
                        Some(json!({ "prompt": prompt, "answer": answer })),
                    );
                }
            }
            _ => {}
        }
    }

    // ---- What the keys do ------------------------------------------------------------------------

    /// Send the prompt to the engine.
    pub fn generate(&mut self) {
        if self.generating() {
            return;
        }
        if self.prompt.text.is_empty() {
            self.status = "type a prompt first".into();
            return;
        }
        let mut body = json!({
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "stream": true,
        });
        if self.writes && self.has_writes() {
            body["lens"] = json!({ "writes": WRITES_TOP_K });
        }
        let path = if self.chat && self.info.chat {
            body["messages"] = json!([{ "role": "user", "content": self.prompt.text }]);
            "/v1/chat/completions"
        } else {
            body["prompt"] = json!(self.prompt.text);
            "/v1/completions"
        };
        self.answer.clear();
        self.error = None;
        self.status.clear();
        self.awaiting = true;
        self.task = Some(self.link.generate(path, body));
    }

    /// Stop the request this dashboard started. The engine stops at its next token.
    pub fn cancel(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
            self.awaiting = false;
            self.status = "stopped".into();
        }
    }

    fn move_token(&mut self, by: isize) {
        let last = self.run.columns.len().saturating_sub(1);
        self.token = self.token.saturating_add_signed(by).min(last);
        self.follow = false;
    }

    fn move_visit(&mut self, by: isize) {
        let last = self.run.visits().saturating_sub(1);
        self.visit = self.visit().saturating_add_signed(by).min(last);
    }

    fn move_head(&mut self, by: isize) {
        let last = (self.info.attention_heads as usize).saturating_sub(1);
        self.head = self.head.saturating_add_signed(by).min(last);
    }

    fn add_change(&mut self, intervention: Intervention) {
        match serde_json::to_value(&intervention) {
            Ok(body) => self.link.ask(
                Ask::ChangeAdded,
                Method::POST,
                "/lens/interventions",
                Some(body),
            ),
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    /// Switch a whole sublayer of the cursor's layer off.
    fn silence(&mut self, site: Site) {
        if self.run.visits() == 0 {
            self.status = "generate something first: the cursor says which layer".into();
            return;
        }
        let layer = self.layer_of(self.visit());
        self.add_change(Intervention::ScaleSublayer {
            layer,
            site,
            factor: 0.0,
            passes: PassFilter::All,
        });
    }

    /// Switch the head under the cursor off.
    fn ablate_head(&mut self) {
        if self.run.visits() == 0 {
            self.status = "generate something first: the cursor says which layer".into();
            return;
        }
        let layer = self.layer_of(self.visit());
        self.add_change(Intervention::ScaleHead {
            layer,
            head: self.head as u16,
            factor: 0.0,
            passes: PassFilter::All,
        });
    }

    fn run_patching(&mut self) {
        if self.patch.pending {
            return;
        }
        let [clean, corrupted, answer, wrong] = &self.patch.fields;
        if clean.text.is_empty() || corrupted.text.is_empty() || answer.text.is_empty() {
            self.patch.error =
                Some("patching needs a clean prompt, a corrupted prompt and an answer".into());
            return;
        }
        let mut body = json!({
            "source": clean.text,
            "target": corrupted.text,
            "answer": answer.text,
            "method": if self.patch.estimate { "estimate" } else { "exact" },
        });
        if !wrong.text.is_empty() {
            body["wrong"] = json!(wrong.text);
        }
        self.patch.pending = true;
        self.patch.error = None;
        self.link
            .ask(Ask::Patching, Method::POST, "/lens/patch", Some(body));
    }

    /// Take the keyboard to the number of tokens to generate.
    fn type_tokens(&mut self) {
        if self.focus != Focus::Tokens {
            self.tokens_from = self.focus;
            self.focus = Focus::Tokens;
        }
        self.typed_tokens.clear();
    }

    /// Give the keyboard back, with the number that was typed if `keep` and there is one.
    fn typed(&mut self, keep: bool) {
        if self.focus != Focus::Tokens {
            return;
        }
        self.focus = self.tokens_from;
        let typed = std::mem::take(&mut self.typed_tokens);
        if !keep || typed.is_empty() {
            return;
        }
        // Only digits get in, so what does not parse is a number too large to hold.
        let asked = typed.parse::<u32>().unwrap_or(u32::MAX);
        self.max_tokens = asked.clamp(1, MAX_TOKENS);
        self.status = if asked == self.max_tokens {
            format!("the next request generates up to {asked} tokens")
        } else {
            format!(
                "up to {} tokens: 1 to {MAX_TOKENS} can be asked for",
                self.max_tokens
            )
        };
    }

    /// Put the token cursor on a token. The cursor then stays there while more tokens arrive.
    fn point_token(&mut self, token: usize) {
        self.token = token.min(self.run.columns.len().saturating_sub(1));
        self.follow = false;
    }

    fn point_visit(&mut self, visit: usize) {
        self.visit = visit.min(self.run.visits().saturating_sub(1));
    }

    /// Put the layer cursor on a layer: on the first visit that runs it.
    fn point_layer(&mut self, layer: usize) {
        if let Some(visit) =
            (0..self.run.visits()).find(|&visit| self.layer_of(visit) as usize == layer)
        {
            self.visit = visit;
        }
    }

    fn move_change(&mut self, by: isize) {
        let last = self.changes.len().saturating_sub(1);
        self.change = self.change.saturating_add_signed(by).min(last);
    }

    fn open_models(&mut self) {
        let list = self.state.models().list();
        let at = list.iter().position(|model| model.active).unwrap_or(0);
        self.models = Some(ModelPicker {
            list,
            at,
            switching: None,
        });
    }

    fn show(&mut self, view: View) {
        self.view = view;
        if self.focus == Focus::Field && view != View::Patching {
            self.focus = Focus::View;
        }
        if view == View::Changes {
            self.refresh_changes();
        }
        if view == View::Patching && self.patch.fields[0].text.is_empty() {
            // The prompt on screen is the likeliest clean prompt.
            self.patch.fields[0] = Input::new(&self.prompt.text);
        }
    }

    fn cycle_view(&mut self, by: isize) {
        let count = View::ALL.len() as isize;
        let index = (self.view.index() as isize + by).rem_euclid(count);
        self.show(View::ALL[index as usize]);
    }

    /// Text pasted into the terminal goes where typing goes.
    pub fn paste(&mut self, text: &str) {
        match self.focus {
            Focus::Prompt => self.prompt.insert(text),
            Focus::Field => {
                // A field is one line: a pasted line break would be a token of its own.
                let line = text.replace(['\r', '\n'], " ");
                self.patch.fields[self.patch.field].insert(&line);
            }
            Focus::Tokens => {
                for c in text.chars() {
                    self.tokens_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
                }
            }
            Focus::View => {}
        }
    }

    // ---- The mouse --------------------------------------------------------------------------------

    /// Forget where things were: a frame is about to say where they are now.
    pub fn unmark(&self) {
        self.hits.borrow_mut().clear();
    }

    /// A frame says that `area` of the screen is `hit`. What is marked later lies on top.
    pub fn mark(&self, area: Rect, hit: Hit) {
        if !area.is_empty() {
            self.hits.borrow_mut().push((area, hit));
        }
    }

    /// What the last frame drew at a cell of the screen.
    pub fn hit(&self, x: u16, y: u16) -> Option<Hit> {
        let at = Position::new(x, y);
        self.hits
            .borrow()
            .iter()
            .rev()
            .find(|(area, _)| area.contains(at))
            .map(|(_, hit)| *hit)
    }

    pub fn mouse(&mut self, event: MouseEvent) {
        let hit = self.hit(event.column, event.row);
        match event.kind {
            MouseEventKind::Down(MouseButton::Left) => self.click(hit),
            // Held and moved, the cursor follows over tokens, layers and heads. Nothing else is pressed
            // by passing over it.
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some(
                    Hit::Token(_)
                    | Hit::Visit(_)
                    | Hit::Cell { .. }
                    | Hit::Layer(_)
                    | Hit::Head(_)
                    | Hit::HeadOf { .. },
                ) = hit
                {
                    self.click(hit);
                }
            }
            MouseEventKind::ScrollUp => self.wheel(hit, -1),
            MouseEventKind::ScrollDown => self.wheel(hit, 1),
            MouseEventKind::ScrollLeft => self.wheel(Some(Hit::Visit(0)), -1),
            MouseEventKind::ScrollRight => self.wheel(Some(Hit::Visit(0)), 1),
            _ => {}
        }
    }

    fn click(&mut self, hit: Option<Hit>) {
        if self.help {
            self.help = false;
            return;
        }
        let Some(hit) = hit else {
            return;
        };
        if let Some(picker) = self.models.as_mut() {
            if picker.switching.is_some() {
                return; // As for the keys: nothing to choose while the engine loads a model.
            }
            match hit {
                // A click chooses a model and a second click on it switches to it.
                Hit::Model(index) if picker.at == index => {
                    self.models_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
                }
                Hit::Model(index) => picker.at = index,
                Hit::Outside => self.models = None,
                _ => {}
            }
            return;
        }
        if let Hit::Key(code, modifiers) = hit {
            return self.key(KeyEvent::new(code, modifiers));
        }
        self.error = None;
        self.status.clear();
        // A click away from a number being typed keeps the number, as it does in a form.
        self.typed(true);
        match hit {
            Hit::Tokens => return self.type_tokens(),
            Hit::ViewKey(code) => {
                return self.view_key(KeyEvent::new(code, KeyModifiers::NONE));
            }
            Hit::View(view) => return self.show(view),
            Hit::Prompt => {
                self.focus = Focus::Prompt;
                return;
            }
            Hit::Field(index) => {
                self.patch.field = index.min(self.patch.fields.len() - 1);
                self.focus = Focus::Field;
                return;
            }
            Hit::Token(token) => self.point_token(token),
            Hit::Visit(visit) => self.point_visit(visit),
            Hit::Cell { token, visit } => {
                self.point_token(token);
                self.point_visit(visit);
            }
            Hit::Layer(layer) => self.point_layer(layer),
            Hit::Head(head) => {
                self.head = head.min((self.info.attention_heads as usize).saturating_sub(1));
            }
            Hit::HeadOf { layer, head } => {
                self.point_layer(layer);
                self.head = head.min((self.info.attention_heads as usize).saturating_sub(1));
            }
            Hit::Change(change) => self.change = change.min(self.changes.len().saturating_sub(1)),
            Hit::Key(..) | Hit::Model(_) | Hit::Nothing | Hit::Outside => return,
        }
        // A click on something in a view takes the keyboard there, as a click beside a text box does.
        self.focus = Focus::View;
    }

    /// The wheel moves what it is over: layers over a list of layers, tokens anywhere else.
    fn wheel(&mut self, hit: Option<Hit>, by: isize) {
        if self.help {
            return;
        }
        if let Some(picker) = self.models.as_mut() {
            if picker.switching.is_none() {
                let last = picker.list.len().saturating_sub(1);
                picker.at = picker.at.saturating_add_signed(by).min(last);
            }
            return;
        }
        match hit {
            Some(Hit::Visit(_) | Hit::Layer(_) | Hit::HeadOf { .. }) => self.move_visit(by),
            _ if self.view == View::Changes => self.move_change(by),
            _ => self.move_token(by),
        }
    }

    pub fn key(&mut self, key: KeyEvent) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        if control && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('q')) {
            self.quit = true;
            return;
        }
        if self.help {
            self.help = false;
            return;
        }
        if self.models.is_some() {
            self.models_key(key);
            return;
        }
        self.error = None;
        self.status.clear();
        if control && key.code == KeyCode::Char('n') {
            return self.type_tokens();
        }
        if self.focus == Focus::Tokens {
            return self.tokens_key(key);
        }
        match key.code {
            KeyCode::Tab => return self.cycle_view(1),
            KeyCode::BackTab => return self.cycle_view(-1),
            KeyCode::F(n @ 1..=6) => return self.show(View::ALL[n as usize - 1]),
            _ => {}
        }
        match self.focus {
            Focus::Prompt => self.prompt_key(key),
            Focus::Field => self.field_key(key),
            Focus::View => self.view_key(key),
            Focus::Tokens => self.tokens_key(key),
        }
    }

    /// A number is being typed: digits make it, Enter keeps it, Esc leaves the number as it was.
    fn tokens_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(c) if c.is_ascii_digit() && self.typed_tokens.len() < 4 => {
                self.typed_tokens.push(c);
            }
            KeyCode::Backspace => {
                self.typed_tokens.pop();
            }
            KeyCode::Enter | KeyCode::Tab => self.typed(true),
            KeyCode::Esc => self.typed(false),
            _ => {}
        }
    }

    fn prompt_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Enter => self.generate(),
            KeyCode::Esc if self.generating() => self.cancel(),
            KeyCode::Esc => self.focus = Focus::View,
            KeyCode::Up => self.move_token(-1),
            KeyCode::Down => self.move_token(1),
            _ => {
                self.prompt.key(key);
            }
        }
    }

    fn field_key(&mut self, key: KeyEvent) {
        let count = self.patch.fields.len();
        match key.code {
            KeyCode::Enter => self.run_patching(),
            KeyCode::Esc => self.focus = Focus::View,
            KeyCode::Down => self.patch.field = (self.patch.field + 1) % count,
            KeyCode::Up => self.patch.field = (self.patch.field + count - 1) % count,
            _ => {
                self.patch.fields[self.patch.field].key(key);
            }
        }
    }

    fn models_key(&mut self, key: KeyEvent) {
        let Some(picker) = self.models.as_mut() else {
            return;
        };
        if picker.switching.is_some() {
            return; // The engine is loading a model: there is nothing to choose until it answers.
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('o') => self.models = None,
            KeyCode::Up | KeyCode::Char('k') => picker.at = picker.at.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => {
                picker.at = (picker.at + 1).min(picker.list.len().saturating_sub(1));
            }
            KeyCode::Enter => {
                let Some(model) = picker.list.get(picker.at) else {
                    return;
                };
                if model.active {
                    self.models = None;
                    return;
                }
                let name = model.name.clone();
                picker.switching = Some(name.clone());
                self.cancel();
                self.link.ask(
                    Ask::SelectModel(name.clone()),
                    Method::POST,
                    "/lens/models",
                    Some(json!({ "name": name })),
                );
            }
            _ => {}
        }
    }

    fn view_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('q') => self.quit = true,
            KeyCode::Char('?') => self.help = true,
            KeyCode::Char('i') | KeyCode::Char('/') => self.focus = Focus::Prompt,
            KeyCode::Enter if self.view == View::Patching => self.run_patching(),
            KeyCode::Enter => self.generate(),
            KeyCode::Esc => self.cancel(),
            KeyCode::Char(c @ '1'..='6') => self.show(View::ALL[c as usize - '1' as usize]),
            KeyCode::Up | KeyCode::Char('k') if self.view == View::Changes => self.move_change(-1),
            KeyCode::Down | KeyCode::Char('j') if self.view == View::Changes => self.move_change(1),
            KeyCode::Up | KeyCode::Char('k') => self.move_token(-1),
            KeyCode::Down | KeyCode::Char('j') => self.move_token(1),
            KeyCode::PageUp => self.move_token(-10),
            KeyCode::PageDown => self.move_token(10),
            KeyCode::Home | KeyCode::Char('g') => self.move_token(isize::MIN),
            KeyCode::End | KeyCode::Char('G') => self.move_token(isize::MAX),
            KeyCode::Left | KeyCode::Char('h') => self.move_visit(-1),
            KeyCode::Right | KeyCode::Char('l') => self.move_visit(1),
            KeyCode::Char('[') => self.max_tokens = self.max_tokens.saturating_sub(8).max(1),
            KeyCode::Char(']') => {
                self.max_tokens = if self.max_tokens < 8 {
                    8
                } else {
                    (self.max_tokens + 8).min(MAX_TOKENS)
                };
            }
            KeyCode::Char('n') => self.type_tokens(),
            KeyCode::Char('o') => self.open_models(),
            KeyCode::Char('w') => {
                if self.has_writes() {
                    self.writes = !self.writes;
                    self.status = if self.writes {
                        "the write lens is on for the next request".into()
                    } else {
                        "the write lens is off for the next request: faster, and no subtitles"
                            .into()
                    };
                } else {
                    self.status = format!("{} has no write lens", self.info.name);
                }
            }
            KeyCode::Char('t') => {
                if self.info.chat {
                    self.chat = !self.chat;
                    self.status = if self.chat {
                        "the prompt is sent as a chat message".into()
                    } else {
                        "the prompt is sent as it is".into()
                    };
                } else {
                    self.status = format!("{} has no chat template", self.info.name);
                }
            }
            _ => self.own_key(key),
        }
    }

    /// The keys that belong to one view.
    fn own_key(&mut self, key: KeyEvent) {
        match (self.view, key.code) {
            (View::Flow, KeyCode::Char('m')) => self.metric = self.metric.next(),
            (View::Flow, KeyCode::Char('z')) => self.silence(Site::AttnOut),
            (View::Flow, KeyCode::Char('Z')) => self.silence(Site::MlpOut),
            (View::Subtitles, KeyCode::Char('p')) => {
                self.reading.parts = self.reading.parts.next();
            }
            (View::Subtitles, KeyCode::Char('a')) => {
                self.reading.words_only = !self.reading.words_only;
            }
            (View::Subtitles, KeyCode::Char('-')) => {
                self.reading.count = self.reading.count.saturating_sub(1).max(1);
            }
            (View::Subtitles, KeyCode::Char('+') | KeyCode::Char('=')) => {
                self.reading.count = (self.reading.count + 1).min(8);
            }
            (View::Attention | View::Attribution, KeyCode::Char(',')) => self.move_head(-1),
            (View::Attention | View::Attribution, KeyCode::Char('.')) => self.move_head(1),
            (View::Attention | View::Attribution, KeyCode::Char('x')) => self.ablate_head(),
            (View::Attribution, KeyCode::Char('r')) => self.attribution.forget(),
            (View::Patching, KeyCode::Char('e')) => self.focus = Focus::Field,
            (View::Patching, KeyCode::Char('s')) => {
                self.patch.site = (self.patch.site + 1) % PatchForm::SITES.len();
            }
            (View::Patching, KeyCode::Char('m')) => {
                self.patch.estimate = !self.patch.estimate;
                self.status = if self.patch.estimate {
                    "the next sweep estimates every cell from one backward pass".into()
                } else {
                    "the next sweep runs the model once per cell".into()
                };
            }
            (View::Patching, KeyCode::Char('r')) => self.run_patching(),
            (View::Changes, KeyCode::Char('d') | KeyCode::Delete) => {
                if let Some(change) = self.changes.get(self.change) {
                    self.link.ask(
                        Ask::ChangeRemoved,
                        Method::DELETE,
                        &format!("/lens/interventions/{}", change.id),
                        None,
                    );
                }
            }
            (View::Changes, KeyCode::Char('c')) => {
                self.link.ask(
                    Ask::ChangeRemoved,
                    Method::DELETE,
                    "/lens/interventions",
                    None,
                );
            }
            _ => {}
        }
    }
}

/// A change to the model in a line: its kind, then what it applies to.
pub fn describe(change: &ActiveIntervention) -> String {
    let value = serde_json::to_value(&change.intervention).unwrap_or(Value::Null);
    let Some(fields) = value.as_object() else {
        return value.to_string();
    };
    let mut line = fields
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("change")
        .replace('_', " ");
    for (name, field) in fields {
        let shown = match field {
            _ if name == "kind" => continue,
            Value::String(text) if name == "passes" && text == "all" => continue,
            Value::Array(items) if items.len() > 8 => format!("{} values", items.len()),
            Value::Object(object) => object
                .iter()
                .map(|(name, value)| match value {
                    Value::Array(items) if items.len() > 8 => {
                        format!("{name} of {} values", items.len())
                    }
                    other => format!("{name} {other}"),
                })
                .collect::<Vec<_>>()
                .join(" "),
            Value::String(text) => text.replace('_', " "),
            other => other.to_string(),
        };
        line.push_str(&format!(" · {name} {shown}"));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::crossterm::event::KeyEventState;

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent {
            code,
            modifiers: KeyModifiers::NONE,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        }
    }

    #[test]
    fn a_line_is_edited_at_its_caret() {
        let mut input = Input::new("Pris");
        for code in [KeyCode::Home, KeyCode::Right, KeyCode::Char('a')] {
            assert!(input.key(press(code)));
        }
        assert_eq!((input.text.as_str(), input.caret), ("Paris", 2));
        input.key(press(KeyCode::End));
        input.insert(" à 9h");
        input.key(press(KeyCode::Backspace));
        input.key(press(KeyCode::Left));
        input.key(press(KeyCode::Left));
        input.key(press(KeyCode::Delete));
        assert_eq!((input.text.as_str(), input.caret), ("Paris à9", 7));
        assert!(!input.key(press(KeyCode::Enter)));
        input.key(KeyEvent {
            modifiers: KeyModifiers::CONTROL,
            ..press(KeyCode::Char('u'))
        });
        assert_eq!((input.text.as_str(), input.caret), ("", 0));
    }

    #[test]
    fn a_change_reads_as_a_line() {
        let change = ActiveIntervention {
            id: 3,
            intervention: Intervention::ScaleHead {
                layer: 9,
                head: 6,
                factor: 0.0,
                passes: PassFilter::All,
            },
        };
        assert_eq!(
            describe(&change),
            "scale head · factor 0.0 · head 6 · layer 9"
        );
        let steer = ActiveIntervention {
            id: 4,
            intervention: Intervention::Steer {
                layer: 2,
                site: Site::ResidPre,
                direction: tl_api::SteerDirection::Vector(vec![0.5; 64]),
                scale: 4.0,
                passes: PassFilter::All,
            },
        };
        assert_eq!(
            describe(&steer),
            "steer · direction vector of 64 values · layer 2 · scale 4.0 · site resid pre"
        );
    }

    #[test]
    fn what_is_fetched_is_asked_for_once_and_late_answers_are_dropped() {
        let mut fetched: Fetched<u32, &str> = Fetched::new();
        assert!(fetched.wants(&1));
        fetched.pending = Some(1);
        assert!(!fetched.wants(&1) && fetched.loading());
        // The cursor moved on before the answer came.
        fetched.pending = Some(2);
        fetched.arrived(1, Ok("old"));
        assert!(fetched.value.is_none());
        fetched.arrived(2, Ok("new"));
        assert_eq!((fetched.value, fetched.key), (Some("new"), Some(2)));
        assert!(!fetched.wants(&2) && fetched.wants(&3));
        fetched.pending = Some(3);
        fetched.arrived(3, Err("no such layer".to_string()));
        assert!(fetched.value.is_none() && !fetched.wants(&3));
        assert_eq!(fetched.error.as_deref(), Some("no such layer"));
    }
}

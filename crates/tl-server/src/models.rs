//! The models one server can run, and switching between them.
//!
//! One model is active at a time; the others stay loaded for as long as memory allows, so switching back is
//! instant. When a model that is not loaded is selected and there is not enough free memory for it, loaded
//! models are dropped, least recently used first, until it fits.

use std::sync::{Arc, Mutex};

use serde::Serialize;
use std::ops::ControlFlow;
use tl_api::{
    ActiveIntervention, ChatMessage, Engine, EngineError, GenerateRequest, GenerateSummary,
    Intervention, KernelSlot, LensEvent, ModelInfo, Site, TensorInfo, TensorStats, TokenInfo,
};

/// How a model gets into memory.
pub type Loader = Arc<dyn Fn() -> anyhow::Result<Arc<dyn Engine>> + Send + Sync>;

/// Free memory, in bytes, when the platform can say.
pub type FreeMemory = fn() -> Option<u64>;

/// Kept free on top of what a model is estimated to need.
const HEADROOM: u64 = 1 << 30;

/// One model the server can run.
#[derive(Clone)]
pub struct ModelChoice {
    pub name: String,
    /// One line for a person choosing: where it runs, how large it is.
    pub detail: String,
    /// An estimate of the main memory it takes once loaded.
    pub memory_bytes: u64,
    pub loader: Loader,
}

/// A model as `/lens/models` lists it.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModelStatus {
    pub name: String,
    pub detail: String,
    pub memory_bytes: u64,
    pub loaded: bool,
    pub active: bool,
}

/// What a switch did.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Switched {
    pub active: String,
    /// Models dropped from memory to make room, in the order they went.
    pub unloaded: Vec<String>,
}

struct Inner {
    /// Loaded models, least recently used first.
    loaded: Vec<(String, Arc<dyn Engine>)>,
    active_name: String,
    active: Arc<dyn Engine>,
    info: Arc<ModelInfo>,
}

/// The server's models. Shared by every handler.
pub struct Models {
    choices: Vec<ModelChoice>,
    inner: Mutex<Inner>,
    free_memory: FreeMemory,
}

impl Models {
    /// A server with one model and nothing to switch to.
    pub fn single(engine: Arc<dyn Engine>) -> Self {
        let name = engine.info().name;
        let kept = engine.clone();
        let choice = ModelChoice {
            name: name.clone(),
            detail: String::new(),
            memory_bytes: 0,
            loader: Arc::new(move || Ok(kept.clone())),
        };
        Self::new(vec![choice], &name, engine)
    }

    /// `choices` with `engine` (the choice named `active`) already loaded.
    pub fn new(choices: Vec<ModelChoice>, active: &str, engine: Arc<dyn Engine>) -> Self {
        let info = Arc::new(engine.info());
        Self {
            choices,
            inner: Mutex::new(Inner {
                loaded: vec![(active.to_string(), engine.clone())],
                active_name: active.to_string(),
                active: engine,
                info,
            }),
            free_memory: system_free_memory,
        }
    }

    /// Replace how free memory is measured. Tests use this.
    pub fn with_free_memory(mut self, free_memory: FreeMemory) -> Self {
        self.free_memory = free_memory;
        self
    }

    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn engine(&self) -> Arc<dyn Engine> {
        self.inner().active.clone()
    }

    /// The active model as it was when it became active (its static facts).
    pub fn info(&self) -> Arc<ModelInfo> {
        self.inner().info.clone()
    }

    pub fn list(&self) -> Vec<ModelStatus> {
        let inner = self.inner();
        self.choices
            .iter()
            .map(|choice| ModelStatus {
                name: choice.name.clone(),
                detail: choice.detail.clone(),
                memory_bytes: choice.memory_bytes,
                loaded: inner.loaded.iter().any(|(name, _)| *name == choice.name),
                active: inner.active_name == choice.name,
            })
            .collect()
    }

    pub fn free_memory(&self) -> Option<u64> {
        (self.free_memory)()
    }

    fn activate(&self, name: &str, engine: Arc<dyn Engine>) {
        let info = Arc::new(engine.info());
        let mut inner = self.inner();
        inner.loaded.retain(|(loaded, _)| loaded != name);
        inner.loaded.push((name.to_string(), engine.clone()));
        inner.active_name = name.to_string();
        inner.active = engine;
        inner.info = info;
    }

    /// Drop the least recently used loaded model; its name, or `None` when nothing is loaded.
    fn unload_oldest(&self) -> Option<String> {
        let (name, engine) = {
            let mut inner = self.inner();
            if inner.loaded.is_empty() {
                return None;
            }
            let (name, engine) = inner.loaded.remove(0);
            if inner.active_name == name {
                // Nothing may keep the model alive, so requests meanwhile meet an engine that says so.
                inner.active = Arc::new(Vacant);
            }
            (name, engine)
        };
        // Outside the lock: freeing tens of gigabytes takes a moment.
        drop(engine);
        tracing::info!(model = %name, "unloaded to make room");
        Some(name)
    }

    /// Make `name` the active model, loading it first if it is not in memory. Blocks while it loads; the
    /// caller must make sure no request is running.
    pub fn select(&self, name: &str) -> Result<Switched, EngineError> {
        let choice = self
            .choices
            .iter()
            .find(|choice| choice.name == name)
            .ok_or_else(|| EngineError::Invalid(format!("no model named {name:?}")))?;
        let previous = {
            let inner = self.inner();
            let loaded = inner
                .loaded
                .iter()
                .find(|(loaded, _)| loaded == name)
                .map(|(_, engine)| engine.clone());
            (inner.active_name.clone(), loaded)
        };
        let mut unloaded = Vec::new();
        if let Some(engine) = previous.1 {
            self.activate(name, engine);
            return Ok(Switched {
                active: name.to_string(),
                unloaded,
            });
        }
        // Make room first where free memory can be measured.
        while (self.free_memory)()
            .is_some_and(|free| free < choice.memory_bytes.saturating_add(HEADROOM))
        {
            match self.unload_oldest() {
                Some(gone) => unloaded.push(gone),
                None => break,
            }
        }
        let mut result = (choice.loader)();
        if result.is_err() {
            // What cannot be measured (GPU memory, a low estimate): free everything and try once more.
            let mut freed = false;
            while let Some(gone) = self.unload_oldest() {
                unloaded.push(gone);
                freed = true;
            }
            if freed {
                result = (choice.loader)();
            }
        }
        match result {
            Ok(engine) => {
                self.activate(name, engine);
                tracing::info!(model = %name, ?unloaded, "model selected");
                Ok(Switched {
                    active: name.to_string(),
                    unloaded,
                })
            }
            Err(error) => {
                // Do not leave the server empty: bring back the model that was active, if it went.
                if unloaded.contains(&previous.0) {
                    let back = self
                        .choices
                        .iter()
                        .find(|choice| choice.name == previous.0)
                        .and_then(|choice| (choice.loader)().ok());
                    if let Some(engine) = back {
                        self.activate(&previous.0, engine);
                    }
                }
                Err(EngineError::Internal(format!(
                    "cannot load {name}: {error:#}"
                )))
            }
        }
    }
}

/// What answers while no model is in memory (between unloading one and loading the next).
struct Vacant;

fn vacant<T>() -> Result<T, EngineError> {
    Err(EngineError::Unsupported(
        "no model is loaded right now: one is being switched in".to_string(),
    ))
}

impl Engine for Vacant {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: "none".to_string(),
            architecture: "none".to_string(),
            backend: "none".to_string(),
            hidden_size: 0,
            vocab_size: 0,
            num_layers: 0,
            visits: Vec::new(),
            num_experts: 0,
            experts_per_token: 0,
            attention_heads: 0,
            max_context: 0,
            settings: Vec::new(),
            chat: false,
            features: Vec::new(),
            dictionaries: Vec::new(),
        }
    }
    fn tokenize(&self, _text: &str) -> Result<Vec<TokenInfo>, EngineError> {
        vacant()
    }
    fn detokenize(&self, _ids: &[u32]) -> Result<String, EngineError> {
        vacant()
    }
    fn render_chat(&self, _messages: &[ChatMessage]) -> Result<String, EngineError> {
        vacant()
    }
    fn stop_ids(&self) -> Vec<u32> {
        Vec::new()
    }
    fn generate(
        &self,
        _request: &GenerateRequest,
        _sink: &mut dyn FnMut(LensEvent) -> ControlFlow<()>,
    ) -> Result<GenerateSummary, EngineError> {
        vacant()
    }
    fn interventions(&self) -> Vec<ActiveIntervention> {
        Vec::new()
    }
    fn add_intervention(&self, _intervention: Intervention) -> Result<u64, EngineError> {
        vacant()
    }
    fn remove_intervention(&self, _id: u64) -> bool {
        false
    }
    fn clear_interventions(&self) {}
    fn read_activation(
        &self,
        _visit: u16,
        _site: Site,
        _position: u32,
    ) -> Result<Vec<f32>, EngineError> {
        vacant()
    }
    fn kernels(&self) -> Vec<KernelSlot> {
        Vec::new()
    }
    fn set_kernel(&self, _op: &str, _implementation: &str) -> Result<(), EngineError> {
        vacant()
    }
    fn tensors(&self) -> Vec<TensorInfo> {
        Vec::new()
    }
    fn tensor_stats(&self, _name: &str) -> Result<TensorStats, EngineError> {
        vacant()
    }
}

/// Memory the system could hand out now without swapping: `MemAvailable` on Linux, free plus reclaimable
/// pages on macOS, unknown elsewhere.
pub fn system_free_memory() -> Option<u64> {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        return parse_meminfo(&meminfo);
    }
    if cfg!(target_os = "macos") {
        let output = std::process::Command::new("/usr/bin/vm_stat")
            .output()
            .ok()?;
        return parse_vm_stat(&String::from_utf8_lossy(&output.stdout));
    }
    None
}

fn parse_meminfo(meminfo: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

fn parse_vm_stat(report: &str) -> Option<u64> {
    let page: u64 = report
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |label: &str| -> u64 {
        report
            .lines()
            .find(|line| line.starts_with(label))
            .and_then(|line| line.rsplit(':').next())
            .and_then(|count| count.trim().trim_end_matches('.').parse().ok())
            .unwrap_or(0)
    };
    let free = pages("Pages free")
        + pages("Pages inactive")
        + pages("Pages purgeable")
        + pages("Pages speculative");
    Some(free * page)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockEngine;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn choice(name: &str, memory_bytes: u64, loads: Arc<AtomicUsize>) -> ModelChoice {
        ModelChoice {
            name: name.to_string(),
            detail: String::new(),
            memory_bytes,
            loader: Arc::new(move || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(MockEngine::new()) as Arc<dyn Engine>)
            }),
        }
    }

    fn names(models: &Models, keep: fn(&ModelStatus) -> bool) -> Vec<String> {
        models
            .list()
            .into_iter()
            .filter(keep)
            .map(|model| model.name)
            .collect()
    }

    #[test]
    fn models_stay_loaded_while_memory_allows() {
        let loads = Arc::new(AtomicUsize::new(0));
        let choices = vec![choice("a", 1, loads.clone()), choice("b", 1, loads.clone())];
        let models = Models::new(choices, "a", Arc::new(MockEngine::new()))
            .with_free_memory(|| Some(64 << 30));
        assert_eq!(models.select("b").unwrap().unloaded, Vec::<String>::new());
        assert_eq!(names(&models, |model| model.loaded), ["a", "b"]);
        assert_eq!(names(&models, |model| model.active), ["b"]);
        // Back to a loaded model: nothing is loaded again.
        models.select("a").unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(models.select("c").is_err());
    }

    #[test]
    fn the_least_recently_used_model_goes_when_memory_is_short() {
        let loads = Arc::new(AtomicUsize::new(0));
        let choices = vec![
            choice("a", 1, loads.clone()),
            choice("big", 8 << 30, loads.clone()),
        ];
        let models = Models::new(choices, "a", Arc::new(MockEngine::new()))
            .with_free_memory(|| Some(2 << 30));
        let switched = models.select("big").unwrap();
        assert_eq!(switched.unloaded, ["a"]);
        assert_eq!(names(&models, |model| model.loaded), ["big"]);
        assert_eq!(models.engine().info().name, MockEngine::new().info().name);
    }

    #[test]
    fn a_failed_load_frees_everything_once_then_restores_the_old_model() {
        let loads = Arc::new(AtomicUsize::new(0));
        let attempts = Arc::new(AtomicUsize::new(0));
        let counted = attempts.clone();
        let broken = ModelChoice {
            name: "broken".to_string(),
            detail: String::new(),
            memory_bytes: 0,
            loader: Arc::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
                anyhow::bail!("out of memory")
            }),
        };
        let models = Models::new(
            vec![choice("a", 1, loads.clone()), broken],
            "a",
            Arc::new(MockEngine::new()),
        )
        .with_free_memory(|| None);
        let error = models.select("broken").unwrap_err().to_string();
        assert!(error.contains("out of memory"), "{error}");
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        // The model that was serving is back.
        assert_eq!(names(&models, |model| model.active), ["a"]);
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_ne!(models.engine().info().name, "none");
    }

    #[test]
    fn free_memory_reports_are_parsed() {
        assert_eq!(
            parse_meminfo("MemTotal:       1000 kB\nMemAvailable:    512 kB\n"),
            Some(512 * 1024)
        );
        let report = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:        10.\nPages active:      99.\nPages inactive:     5.\nPages speculative:  1.\nPages purgeable:    2.\n";
        assert_eq!(parse_vm_stat(report), Some(18 * 16384));
        assert_eq!(parse_vm_stat("nonsense"), None);
    }
}

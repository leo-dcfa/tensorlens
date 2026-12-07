//! `PythiaEngine`: a GPT-NeoX model behind the [`tl_api::Engine`] trait, on the CPU reference backend.

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result as AnyResult;
use parking_lot::Mutex;
use tl_api::{
    ActiveIntervention, ChatMessage, Engine, EngineError, GenerateRequest, GenerateSummary,
    Intervention, KernelSlot, LensEvent, ModelInfo, PassFilter, Result, Site, SteerDirection,
    TensorInfo, TensorStats, TokenInfo, VisitInfo, VisitStage,
};

use crate::engine::{EngineOptions, MAX_STORED_POSITIONS};
use crate::inkling::browser::dense_stats;
use crate::inkling::interventions::{self, VisitIntervention};
use crate::inkling::lens::LensCandidate;
use crate::inkling::model::ForwardOutput;
use crate::ops::{self, MATMUL_IMPLEMENTATIONS};
use crate::pythia::model::{PythiaModel, PythiaState};
use crate::request::{self, internal, Driver, LastRequest, Shape};
use crate::tokenizer::TokenizerFile;

#[derive(Default)]
struct EngineState {
    interventions: Vec<ActiveIntervention>,
    last: Option<LastRequest>,
}

/// A Pythia (GPT-NeoX) model that can be watched and changed.
pub struct PythiaEngine {
    model: PythiaModel,
    tokenizer: TokenizerFile,
    name: String,
    stop_ids: Vec<u32>,
    stored_positions: usize,
    state: Mutex<EngineState>,
    next_id: AtomicU64,
}

impl std::fmt::Debug for PythiaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PythiaEngine")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl PythiaEngine {
    /// Load the engine from a checkpoint directory (`config.json`, `model.safetensors`, `tokenizer.json`).
    pub fn load(directory: impl AsRef<Path>, options: EngineOptions) -> AnyResult<Self> {
        let directory = directory.as_ref();
        if let Some(threads) = options.threads {
            if threads == 0 {
                anyhow::bail!("threads must be positive");
            }
            if let Err(error) = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()
            {
                tracing::debug!("keeping the existing rayon pool: {error}");
            }
        }
        let stored_positions = match options.stored_positions {
            Some(0) => anyhow::bail!("stored_positions must be positive"),
            Some(cap) => cap as usize,
            None => MAX_STORED_POSITIONS as usize,
        };
        let model = PythiaModel::load(directory)?;
        let tokenizer = TokenizerFile::load(directory)?;
        let name = directory
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "pythia".to_string());
        Ok(Self {
            stop_ids: vec![model.config.eos_token_id],
            model,
            tokenizer,
            name,
            stored_positions,
            state: Mutex::new(EngineState::default()),
            next_id: AtomicU64::new(1),
        })
    }

    /// The model behind the engine, for tests and tools.
    pub fn model(&self) -> &PythiaModel {
        &self.model
    }

    pub fn tokenizer(&self) -> &TokenizerFile {
        &self.tokenizer
    }

    /// One visit per layer, in order.
    fn visits(&self) -> Vec<VisitInfo> {
        (0..self.model.config.num_hidden_layers as u16)
            .map(|layer| VisitInfo {
                visit: layer,
                layer,
                pass: 0,
                stage: VisitStage::Plain,
                local_attention: false,
            })
            .collect()
    }

    /// Reject interventions this model could never apply.
    fn validate(&self, intervention: &Intervention) -> Result<()> {
        let config = &self.model.config;
        let invalid = |message: String| Err(EngineError::Invalid(message));
        let (layer, passes) = match intervention {
            Intervention::AblateExpert { .. } => {
                return Err(EngineError::Unsupported(
                    "this model has no routed experts to ablate".to_string(),
                ))
            }
            Intervention::LoopPasses { .. } => {
                return Err(EngineError::Unsupported(
                    "this model has no loop: every layer runs once".to_string(),
                ))
            }
            Intervention::ScaleDim { layer, passes, .. }
            | Intervention::ScaleSublayer { layer, passes, .. }
            | Intervention::Steer { layer, passes, .. } => (*layer, passes),
        };
        if layer as usize >= config.num_hidden_layers {
            return invalid(format!(
                "layer {layer} is out of range, the model has {} layers",
                config.num_hidden_layers
            ));
        }
        // Every layer runs once, as pass 0.
        if let PassFilter::Only(list) = passes {
            if !list.contains(&0) {
                return invalid(format!(
                    "layer {layer} runs only in pass 0, so a filter of passes {list:?} selects no visit"
                ));
            }
            if let Some(pass) = list.iter().find(|pass| **pass != 0) {
                return invalid(format!(
                    "pass {pass} is out of range, every layer runs once"
                ));
            }
        }
        let finite = |value: f32, what: &str| {
            if value.is_finite() {
                Ok(())
            } else {
                Err(EngineError::Invalid(format!(
                    "{what} must be a finite number"
                )))
            }
        };
        match intervention {
            Intervention::ScaleDim { dim, factor, .. } => {
                finite(*factor, "a scale factor")?;
                if *dim as usize >= config.hidden_size {
                    return invalid(format!(
                        "dim {dim} is out of range, the residual stream is {} wide",
                        config.hidden_size
                    ));
                }
            }
            Intervention::ScaleSublayer { site, factor, .. } => {
                finite(*factor, "a scale factor")?;
                if *site == Site::ResidPre {
                    return invalid(
                        "ScaleSublayer applies to attn_out or mlp_out, not resid_pre".to_string(),
                    );
                }
            }
            Intervention::Steer {
                direction, scale, ..
            } => {
                finite(*scale, "a steering scale")?;
                match direction {
                    SteerDirection::Token(id) => {
                        if *id as usize >= config.vocab_size {
                            return invalid(format!(
                                "token {id} is out of range, the vocabulary has {} entries",
                                config.vocab_size
                            ));
                        }
                    }
                    SteerDirection::Vector(vector) => {
                        if vector.len() != config.hidden_size {
                            return invalid(format!(
                                "a steering vector has {} entries, the residual stream is {} wide",
                                vector.len(),
                                config.hidden_size
                            ));
                        }
                        if vector.iter().any(|value| !value.is_finite()) {
                            return invalid(
                                "a steering vector must hold finite numbers".to_string(),
                            );
                        }
                    }
                }
            }
            Intervention::AblateExpert { .. } | Intervention::LoopPasses { .. } => {}
        }
        Ok(())
    }
}

/// One request on the model: its cache and its compiled interventions.
struct PythiaDriver<'a> {
    engine: &'a PythiaEngine,
    state: PythiaState,
    interventions: Vec<Option<VisitIntervention>>,
}

impl Driver for PythiaDriver<'_> {
    fn forward(&mut self, ids: &[u32]) -> AnyResult<ForwardOutput> {
        self.engine
            .model
            .forward(ids, &mut self.state, &self.interventions, true)
    }

    fn lens(
        &mut self,
        residuals: &[Vec<f32>],
        rows: usize,
        top: usize,
    ) -> Vec<Vec<Vec<LensCandidate>>> {
        self.engine.model.lens(residuals, rows, top)
    }

    fn finished(&mut self, last: Option<LastRequest>) {
        self.engine.state.lock().last = last;
    }
}

impl Engine for PythiaEngine {
    fn info(&self) -> ModelInfo {
        let config = &self.model.config;
        ModelInfo {
            name: self.name.clone(),
            architecture: "gpt_neox".to_string(),
            backend: "cpu-reference".to_string(),
            hidden_size: config.hidden_size as u32,
            vocab_size: config.vocab_size as u32,
            num_layers: config.num_hidden_layers as u16,
            visits: self.visits(),
            num_experts: 0,
            experts_per_token: 0,
            attention_heads: config.num_attention_heads as u16,
            max_context: config.max_position_embeddings as u32,
            settings: Vec::new(),
            chat: false,
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<TokenInfo>> {
        let ids = self
            .tokenizer
            .encode(text)
            .map_err(|error| EngineError::Internal(format!("tokenizing: {error:#}")))?;
        Ok(ids
            .into_iter()
            .map(|id| TokenInfo {
                id,
                text: self.tokenizer.piece(id),
            })
            .collect())
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids)
            .map_err(|error| EngineError::Internal(format!("detokenizing: {error:#}")))
    }

    /// Pythia is a base model with no chat format: the messages' texts are joined by blank lines and the
    /// model simply continues them.
    fn render_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        Ok(messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n"))
    }

    fn stop_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(LensEvent) -> ControlFlow<()>,
    ) -> Result<GenerateSummary> {
        request::check(request, self.model.config.max_position_embeddings)?;
        let active = self.state.lock().interventions.clone();
        let visits = self.visits();
        let layers: Vec<usize> = (0..visits.len()).collect();
        let passes = vec![0u8; visits.len()];
        let compiled = interventions::compile(
            &active,
            self.model.hidden_size(),
            &|id| self.model.unembedding_row(id),
            &layers,
            &passes,
        )
        .map_err(internal)?;
        let shape = Shape {
            tokenizer: &self.tokenizer,
            vocabulary: self.model.vocabulary(),
            width: self.model.hidden_size(),
            visits: &visits,
            stop_ids: &self.stop_ids,
            stored_positions: self.stored_positions,
        };
        let mut driver = PythiaDriver {
            engine: self,
            state: self.model.new_state(),
            interventions: compiled,
        };
        request::run(request, sink, &shape, &mut driver)
    }

    fn interventions(&self) -> Vec<ActiveIntervention> {
        self.state.lock().interventions.clone()
    }

    fn add_intervention(&self, intervention: Intervention) -> Result<u64> {
        self.validate(&intervention)?;
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.state
            .lock()
            .interventions
            .push(ActiveIntervention { id, intervention });
        Ok(id)
    }

    fn remove_intervention(&self, id: u64) -> bool {
        let mut state = self.state.lock();
        let before = state.interventions.len();
        state.interventions.retain(|entry| entry.id != id);
        state.interventions.len() != before
    }

    fn clear_interventions(&self) {
        self.state.lock().interventions.clear();
    }

    fn read_activation(&self, visit: u16, site: Site, position: u32) -> Result<Vec<f32>> {
        request::read_activation(self.state.lock().last.as_ref(), visit, site, position)
    }

    fn kernels(&self) -> Vec<KernelSlot> {
        vec![KernelSlot {
            op: "matmul".to_string(),
            active: ops::matmul_implementation().to_string(),
            available: MATMUL_IMPLEMENTATIONS
                .iter()
                .map(|name| name.to_string())
                .collect(),
        }]
    }

    fn set_kernel(&self, op: &str, implementation: &str) -> Result<()> {
        if op != "matmul" {
            return Err(EngineError::Invalid(format!("unknown kernel op {op:?}")));
        }
        if !ops::set_matmul_implementation(implementation) {
            return Err(EngineError::Invalid(format!(
                "kernel {op:?} has no implementation {implementation:?}"
            )));
        }
        Ok(())
    }

    fn tensors(&self) -> Vec<TensorInfo> {
        let checkpoint = self.model.checkpoint();
        let mut tensors: Vec<TensorInfo> = checkpoint
            .names()
            .filter_map(|name| checkpoint.meta(name))
            .map(|meta| TensorInfo {
                name: meta.name.clone(),
                shape: meta.shape.iter().map(|dim| *dim as u64).collect(),
                format: meta.format.name().to_ascii_lowercase(),
                bytes: meta.len as u64,
            })
            .collect();
        tensors.sort_by_key(|tensor| natural_key(&tensor.name));
        tensors
    }

    fn tensor_stats(&self, name: &str) -> Result<TensorStats> {
        let checkpoint = self.model.checkpoint();
        let meta = checkpoint
            .meta(name)
            .ok_or_else(|| EngineError::Invalid(format!("no tensor named {name:?}")))?;
        dense_stats(checkpoint, name, meta.format, meta.elements())
            .map_err(|error| EngineError::Invalid(format!("{error:#}")))
    }
}

/// Sort key that puts `layers.2.` before `layers.10.`.
fn natural_key(name: &str) -> Vec<(u8, u64, String)> {
    name.split('.')
        .map(|part| match part.parse::<u64>() {
            Ok(number) => (0, number, String::new()),
            Err(_) => (1, 0, part.to_string()),
        })
        .collect()
}

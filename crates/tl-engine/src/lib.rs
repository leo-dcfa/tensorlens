//! tensorlens' inference engine: plain, readable and correct `f32` forward passes on the CPU (the reference)
//! and, for Inkling 2 Mini, the same pass on a GPU.
//!
//! The point of the engine is mechanistic interpretability: every step between layers is a named point
//! that can be watched and changed while the model runs. This crate is the reference backend: clarity
//! and correctness first, speed second. A CUDA backend will be checked against it.
//!
//! Layers:
//! - [`weights`]: a zero-copy safetensors reader over `memmap2` and the bounded cache of decoded experts.
//! - [`quant`]: decoders for the checkpoint's stored formats (`BF16`, `F8_E4M3`, `NVFP4`, `MXFP8`) and the
//!   activation quantisers the experts were trained with.
//! - [`ops`]: small dense `f32` primitives.
//! - [`tokenizer`]: the checkpoint's own tokenizer.
//! - [`inkling`]: Inkling 2 Mini, a looped mixture-of-experts model.
//! - [`dense`]: the forward pass of a dense transformer, with attention patterns, head ablation and
//!   activation patching.
//! - [`pythia`], [`gpt2`]: the two dense families, Pythia (GPT-NeoX) and GPT-2.
//! - [`cuda`]: the GPU backend.

pub mod chat;
pub mod cuda;
pub mod dense;
pub mod engine;
pub mod gpt2;
pub mod inkling;
pub mod ops;
pub mod pythia;
pub mod quant;
mod request;
pub mod tokenizer;
pub mod weights;

pub use chat::ChatRenderer;
pub use dense::{DenseEngine, DenseModel, DenseState};
pub use engine::{Backend, EngineOptions, InklingEngine};
pub use gpt2::Gpt2Config;
pub use inkling::{ForwardOutput, Model, ModelConfig, RunState, VisitSublayers};
pub use pythia::PythiaConfig;
pub use tokenizer::TokenizerFile;
pub use weights::{Checkpoint, Safetensors};

/// Load whichever model `directory` holds, behind the [`tl_api::Engine`] trait.
///
/// A GPT-NeoX (Pythia) or GPT-2 checkpoint runs on the CPU reference; anything else is taken to be Inkling
/// 2 Mini.
pub fn load_engine(
    directory: impl AsRef<std::path::Path>,
    options: EngineOptions,
) -> anyhow::Result<std::sync::Arc<dyn tl_api::Engine>> {
    let directory = directory.as_ref();
    if !directory.join("config.json").is_file() {
        anyhow::bail!(
            "{} is not a model folder (it has no config.json)",
            directory.display()
        );
    }
    if DenseModel::matches(directory) {
        match options.backend {
            Backend::Cuda => anyhow::bail!(
                "the CUDA backend runs Inkling 2 Mini only so far; use --backend cpu for this model"
            ),
            Backend::Auto | Backend::Cpu => {}
        }
        return Ok(std::sync::Arc::new(DenseEngine::load(directory, options)?));
    }
    Ok(std::sync::Arc::new(InklingEngine::load(
        directory, options,
    )?))
}

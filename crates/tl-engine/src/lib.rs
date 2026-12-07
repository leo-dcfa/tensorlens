//! tensorlens' reference inference engine: a plain, readable and correct `f32` forward pass of the
//! Inkling 2 Mini text model on the CPU.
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
//! - [`inkling`]: the model itself.

pub mod chat;
pub mod cuda;
pub mod engine;
pub mod inkling;
pub mod ops;
pub mod quant;
pub mod tokenizer;
pub mod weights;

pub use chat::ChatRenderer;
pub use engine::{Backend, EngineOptions, InklingEngine};
pub use inkling::{ForwardOutput, Model, ModelConfig, RunState, VisitSublayers};
pub use tokenizer::TokenizerFile;
pub use weights::{Checkpoint, Safetensors};

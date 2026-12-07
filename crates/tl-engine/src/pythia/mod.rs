//! Pythia: EleutherAI's GPT-NeoX models, the small open models much interpretability work is done on.
//!
//! A plain transformer: token embedding, `num_hidden_layers` blocks of rotary self-attention and a GELU
//! MLP, both read from the same residual stream (the "parallel residual"), a final layer norm and an
//! untied unembedding. [`config`] reads the dimensions, [`model`] is the forward pass, [`engine`] puts it
//! behind the `Engine` trait.
//!
//! Every Pythia size is the same architecture, so they all load; so does any other GPT-NeoX checkpoint
//! with these tensor names.

pub mod config;
pub mod engine;
pub mod model;

pub use config::PythiaConfig;
pub use engine::PythiaEngine;
pub use model::{PythiaModel, PythiaState};

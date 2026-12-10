//! Dense decoder-only transformers: Pythia (GPT-NeoX) and GPT-2, one forward pass for both.
//!
//! [`model`] is the forward pass, [`changes`] the interventions compiled for it, [`patch`] activation
//! patching between two prompts, [`attribute`] direct logit attribution, [`capture`] one activation of each of many prompts, [`grad`] a backward pass and the attribution patching built on it, and [`engine`] puts it all behind the `Engine` trait. The families
//! themselves ([`crate::pythia`], [`crate::gpt2`]) only read a config and load weights.

pub mod attribute;
pub mod capture;
pub mod changes;
pub mod dictionary;
pub mod engine;
pub mod grad;
pub mod model;
pub mod patch;
pub mod path;

pub use engine::DenseEngine;
pub use model::{DenseModel, DenseState, Spec};

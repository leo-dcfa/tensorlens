//! The Inkling 2 Mini text model: a looped mixture-of-experts transformer with AttnRes block reads.
//!
//! One mechanism per module: [`config`] reads the model's dimensions, [`sconv`] runs the short
//! convolutions, [`attention`] runs relative attention over a per-visit cache, [`attn_res`] reads the
//! residual stream's closed blocks, [`loop_messages`] carries state between looped passes, [`moe`] runs
//! the routed experts, [`layer`] composes one visit and [`model`] drives the visit loop.

pub mod attention;
pub mod attn_res;
pub mod browser;
pub mod config;
pub mod interventions;
pub mod layer;
pub mod lens;
pub mod loop_messages;
pub mod model;
pub mod moe;
pub mod profile;
pub mod schedule;
pub mod sconv;
pub mod state;

pub use config::{ModelConfig, TextConfig};
pub use layer::{LayerWeights, VisitSublayers};
pub use model::{ForwardOutput, Model};
pub use state::{RunState, VisitState};

//! The visit schedule: which layer runs at each visit, and which loop pass it belongs to.
//!
//! The prelude layers run once, the core repeats `passes` times, the coda layers run once. `LoopPasses`
//! changes only the pass count, so the schedule (and `info().visits`) follows it.

use anyhow::{bail, Result};
use tl_api::{VisitInfo, VisitStage};

use crate::inkling::config::TextConfig;

/// One request's visit schedule.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// The layer each visit runs, in execution order.
    pub layers: Vec<usize>,
    /// The loop pass (0-based; 0 outside the core) of each visit.
    pub passes: Vec<u8>,
    /// The same schedule in the API's shape.
    pub infos: Vec<VisitInfo>,
}

impl Schedule {
    /// Build the schedule with the model's own pass count.
    pub fn model_default(cfg: &TextConfig) -> Self {
        Self::build(cfg, cfg.loop_config.num_passes as u8)
            .expect("the model's own schedule is valid")
    }

    /// Build the schedule for `passes` passes over the core.
    pub fn build(cfg: &TextConfig, passes: u8) -> Result<Self> {
        let loop_config = &cfg.loop_config;
        let own = loop_config.num_passes as u8;
        if passes == 0 || passes > own {
            bail!("loop passes must be 1..={own}, got {passes}");
        }
        let mut layers = Vec::new();
        let mut visit_passes = Vec::new();
        let mut infos = Vec::new();
        let mut push = |layer: usize, pass: u8, stage: VisitStage| {
            let visit = infos.len() as u16;
            infos.push(VisitInfo {
                visit,
                layer: layer as u16,
                pass,
                stage,
                local_attention: cfg.is_local(layer),
            });
            layers.push(layer);
            visit_passes.push(pass);
        };
        for layer in 0..loop_config.core_start {
            push(layer, 0, VisitStage::Prelude);
        }
        for pass in 0..u32::from(passes) {
            for layer in loop_config.core_start..loop_config.core_end {
                push(layer, pass as u8, VisitStage::Core);
            }
        }
        for layer in loop_config.core_end..cfg.num_hidden_layers {
            push(layer, 0, VisitStage::Coda);
        }
        Ok(Self {
            layers,
            passes: visit_passes,
            infos,
        })
    }

    /// Number of visits.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the schedule is empty (never for a valid model).
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TextConfig {
        let raw = r#"{
            "model_type": "inkling2_loop",
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 64, "num_hidden_layers": 24, "vocab_size": 128,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                "d_rel": 4, "rel_extent": 32, "rms_norm_eps": 1e-6,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "sconv_kernel_size": 4, "unpadded_vocab_size": 120,
                "final_logit_softcapping": 30.0, "sliding_window_size": 8,
                "n_layers_per_attn_res_block": 6, "attn_res_normalize_values": true,
                "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 0,
                "intermediate_size": 16, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
                "route_scale": 8.0, "use_gate_bias": true, "use_value_norm_no_gamma": true,
                "qk_l2_clip_threshold": 22.627, "rel_l2_clip_threshold": 8.0,
                "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 4}
            }
        }"#;
        let root: crate::inkling::config::RootConfig = serde_json::from_str(raw).unwrap();
        root.text_config
    }

    #[test]
    fn the_schedule_follows_the_pass_count() {
        let cfg = config();
        let three = Schedule::build(&cfg, 3).unwrap();
        assert_eq!(three.len(), 48);
        assert_eq!(three.passes[6], 0);
        assert_eq!(three.passes[18], 1);
        assert_eq!(three.passes[42], 0);
        assert_eq!(three.infos[42].stage, VisitStage::Coda);
        let one = Schedule::build(&cfg, 1).unwrap();
        assert_eq!(one.len(), 24);
        assert_eq!(one.layers, (0..24).collect::<Vec<_>>());
        assert_eq!(one.infos[6].stage, VisitStage::Core);
        assert!(Schedule::build(&cfg, 0).is_err());
        assert!(Schedule::build(&cfg, 4).is_err());
    }
}

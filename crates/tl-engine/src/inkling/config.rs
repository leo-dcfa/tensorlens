//! The model's dimensions and schedule, read from `config.json` and `hf_quant_config.json`.
//!
//! Nothing about the model is hard coded: layer counts, widths, loop bounds and the expert format of
//! each layer all come from these two files.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::quant::ExpertFormat;

/// Everything the text model needs from `config.json`'s `text_config`.
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Number of distinct layers.
    pub num_hidden_layers: usize,
    /// Padded vocabulary size (the embedding table's rows).
    pub vocab_size: usize,
    /// Number of attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value heads.
    pub num_key_value_heads: usize,
    /// Width of one attention head.
    pub head_dim: usize,
    /// Width of one relative-position profile.
    pub d_rel: usize,
    /// Number of relative distances a profile covers.
    pub rel_extent: usize,
    /// RMS normalisation epsilon.
    pub rms_norm_eps: f32,
    /// Layers that attend over a sliding window.
    pub local_layer_ids: Vec<usize>,
    /// Number of taps of each short convolution.
    pub sconv_kernel_size: usize,
    /// Number of vocabulary rows the head keeps.
    pub unpadded_vocab_size: usize,
    /// Soft cap applied to the final logits.
    pub final_logit_softcapping: f32,
    /// Sliding window size.
    pub sliding_window_size: usize,
    /// Layers per AttnRes block: every this many layers the residual is closed into a block.
    pub n_layers_per_attn_res_block: usize,
    /// Whether AttnRes reads return normalised values.
    pub attn_res_normalize_values: bool,
    /// Number of routed experts per layer.
    pub n_routed_experts: usize,
    /// Experts each token is routed to.
    pub num_experts_per_tok: usize,
    /// Number of always-on shared experts (zero for this model).
    pub n_shared_experts: usize,
    /// Width of one expert's hidden layer.
    pub intermediate_size: usize,
    /// Soft cap of the experts' gate branch.
    pub mlp_gate_softcap: f32,
    /// Soft cap of the experts' up branch.
    pub mlp_up_softcap: f32,
    /// Scale applied to the routing probabilities.
    pub route_scale: f32,
    /// Whether routing uses a learned bias.
    pub use_gate_bias: bool,
    /// Whether values are normalised without a gain.
    pub use_value_norm_no_gamma: bool,
    /// L2 clip threshold for queries and keys.
    pub qk_l2_clip_threshold: f32,
    /// L2 clip threshold for the relative profiles.
    pub rel_l2_clip_threshold: f32,
    /// Query length below which the position scale is one.
    pub log_scaling_n_floor: f32,
    /// Strength of the logarithmic position scale.
    pub log_scaling_alpha: f32,
    /// The loop schedule of the core layers.
    pub loop_config: LoopConfig,
}

/// The looped core: which layers repeat, and how often.
#[derive(Debug, Clone, Deserialize)]
pub struct LoopConfig {
    /// First layer of the core.
    pub core_start: usize,
    /// One past the last layer of the core.
    pub core_end: usize,
    /// How many times the core runs.
    pub num_passes: usize,
    /// Rank of the loop-message controllers.
    pub gate_rank: usize,
    /// Whether the loop length varies per token (not supported here).
    #[serde(default)]
    pub is_varloop: bool,
}

/// The two files a model is described by.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// The text model's dimensions and schedule.
    pub text: TextConfig,
    /// The expert format of every layer, indexed by layer.
    pub expert_formats: Vec<ExpertFormat>,
    /// The end-of-turn token id the checkpoint names.
    pub eos_token_id: u32,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RootConfig {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    pub(crate) eos_token_id: Option<u32>,
    pub(crate) text_config: TextConfig,
}

#[derive(Debug, Deserialize)]
pub(crate) struct QuantConfig {
    model: QuantGroups,
}

#[derive(Debug, Deserialize)]
struct QuantGroups {
    parameter_groups: Vec<QuantGroup>,
}

#[derive(Debug, Deserialize)]
struct QuantGroup {
    compute_dtype: String,
    tensors: Vec<String>,
}

/// Which expert format each layer stores, read from `hf_quant_config.json`'s parameter groups.
///
/// A layer no group names is an error: the model cannot be loaded without knowing how its experts are
/// stored.
pub(crate) fn expert_formats(quant: &QuantConfig, layers: usize) -> Result<Vec<ExpertFormat>> {
    let mut formats = vec![ExpertFormat::NvFp4; layers];
    let mut seen = vec![false; layers];
    for group in &quant.model.parameter_groups {
        let Some(format) = ExpertFormat::parse(&group.compute_dtype) else {
            continue;
        };
        for name in &group.tensors {
            // `model.llm.layers.<n>.mlp.experts.w13_weight`
            let parts: Vec<&str> = name.split('.').collect();
            if parts.len() != 7 || parts[0] != "model" || parts[1] != "llm" || parts[2] != "layers"
            {
                continue;
            }
            if parts[4] != "mlp" || parts[5] != "experts" || parts[6] != "w13_weight" {
                continue;
            }
            let layer: usize = parts[3]
                .parse()
                .with_context(|| format!("layer index in {name}"))?;
            if layer >= layers {
                bail!("quantisation config names layer {layer}, which does not exist");
            }
            formats[layer] = format;
            seen[layer] = true;
        }
    }
    if let Some(layer) = seen.iter().position(|value| !*value) {
        bail!("hf_quant_config.json does not say how layer {layer}'s experts are stored");
    }
    Ok(formats)
}

impl ModelConfig {
    /// Read `config.json` and `hf_quant_config.json` from a checkpoint directory.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let config_path = directory.join("config.json");
        let raw = std::fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        let root: RootConfig = serde_json::from_str(&raw)
            .with_context(|| format!("parsing {}", config_path.display()))?;
        if let Some(kind) = &root.model_type {
            if kind != "inkling2_loop" {
                bail!("expected an inkling2_loop checkpoint, found model_type {kind}");
            }
        }
        let eos_token_id = root.eos_token_id;
        let text = root.text_config;
        text.validate()?;
        let quant_path = directory.join("hf_quant_config.json");
        let quant_raw = std::fs::read_to_string(&quant_path)
            .with_context(|| format!("reading {}", quant_path.display()))?;
        let quant: QuantConfig = serde_json::from_str(&quant_raw)
            .with_context(|| format!("parsing {}", quant_path.display()))?;
        let expert_formats = expert_formats(&quant, text.num_hidden_layers)?;
        Ok(Self {
            text,
            expert_formats,
            eos_token_id: eos_token_id.unwrap_or(0),
        })
    }

    /// The order in which layers run for one token.
    ///
    /// The prelude runs once, the core repeats `num_passes` times, and the coda runs once.
    pub fn visit_order(&self) -> Vec<usize> {
        let loop_config = &self.text.loop_config;
        let mut order: Vec<usize> = (0..loop_config.core_start).collect();
        for _ in 0..loop_config.num_passes {
            order.extend(loop_config.core_start..loop_config.core_end);
        }
        order.extend(loop_config.core_end..self.text.num_hidden_layers);
        order
    }

    /// The loop pass (0-based) of a visit, and whether the visit belongs to the core.
    pub fn visit_pass(&self, visit: usize) -> Option<usize> {
        let loop_config = &self.text.loop_config;
        let core = loop_config.core_end - loop_config.core_start;
        let after_prelude = visit.checked_sub(loop_config.core_start)?;
        let pass = after_prelude / core;
        (pass < loop_config.num_passes).then_some(pass)
    }
}

impl TextConfig {
    fn validate(&self) -> Result<()> {
        if self.num_hidden_layers == 0 {
            bail!("config declares no hidden layers");
        }
        if self.hidden_size == 0 || self.head_dim == 0 {
            bail!("config declares a zero width");
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            bail!("attention head count is not a multiple of the key/value head count");
        }
        if self.n_shared_experts != 0 {
            bail!("shared experts are not supported by this engine");
        }
        if self.loop_config.is_varloop {
            bail!("variable-length loops are not supported by this engine");
        }
        let loop_config = &self.loop_config;
        if !(0 < loop_config.core_start
            && loop_config.core_start < loop_config.core_end
            && loop_config.core_end < self.num_hidden_layers)
        {
            bail!("unsupported loop configuration");
        }
        if loop_config.num_passes < 1 {
            bail!("the loop runs no passes");
        }
        if self.sconv_kernel_size < 2 {
            bail!("short convolution kernel is too small");
        }
        if self.n_layers_per_attn_res_block == 0 {
            bail!("attn-res block size is zero");
        }
        Ok(())
    }

    /// Number of query heads that share one key/value head.
    pub fn query_heads_per_kv(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    /// Whether a layer attends over a sliding window only.
    pub fn is_local(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    /// Whether a layer closes an AttnRes block (its input is appended to the block list).
    pub fn is_boundary(&self, layer: usize) -> bool {
        layer.is_multiple_of(self.n_layers_per_attn_res_block)
    }

    /// The width of the key/value state of one visit.
    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config written inline so the unit tests need no checkpoint on disk.
    const INLINE: &str = r#"{
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 64,
            "num_hidden_layers": 24,
            "vocab_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "d_rel": 4,
            "rel_extent": 32,
            "rms_norm_eps": 1e-6,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "sconv_kernel_size": 4,
            "unpadded_vocab_size": 120,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": 8,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": true,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 0,
            "intermediate_size": 16,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "use_value_norm_no_gamma": true,
            "qk_l2_clip_threshold": 22.627,
            "rel_l2_clip_threshold": 8.0,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 4,
                "is_varloop": false
            }
        }
    }"#;

    fn config() -> ModelConfig {
        let root: RootConfig = serde_json::from_str(INLINE).expect("the inline config parses");
        root.text_config
            .validate()
            .expect("the inline config is valid");
        let layers = root.text_config.num_hidden_layers;
        ModelConfig {
            expert_formats: vec![ExpertFormat::NvFp4; layers],
            text: root.text_config,
            eos_token_id: 0,
        }
    }

    #[test]
    fn visit_order_loops_the_core() {
        let cfg = config();
        let order = cfg.visit_order();
        assert_eq!(order.len(), 48);
        assert_eq!(&order[..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&order[6..18], &(6..18).collect::<Vec<_>>()[..]);
        assert_eq!(&order[18..30], &(6..18).collect::<Vec<_>>()[..]);
        assert_eq!(&order[30..42], &(6..18).collect::<Vec<_>>()[..]);
        assert_eq!(&order[42..], &(18..24).collect::<Vec<_>>()[..]);
        assert_eq!(cfg.visit_pass(6), Some(0));
        assert_eq!(cfg.visit_pass(29), Some(1));
        assert_eq!(cfg.visit_pass(30), Some(2));
        assert_eq!(cfg.visit_pass(42), None);
    }

    #[test]
    fn unsupported_configurations_are_rejected() {
        let mut text = config().text;
        text.n_shared_experts = 1;
        assert!(text.validate().is_err());

        let mut text = config().text;
        text.loop_config.is_varloop = true;
        assert!(text.validate().is_err());

        let mut text = config().text;
        text.num_key_value_heads = 3;
        assert!(text.validate().is_err());

        let mut text = config().text;
        text.n_layers_per_attn_res_block = 0;
        assert!(text.validate().is_err());

        let mut text = config().text;
        text.loop_config.core_end = text.num_hidden_layers;
        assert!(text.validate().is_err());
    }

    #[test]
    fn the_expert_format_of_every_layer_is_read_from_the_quant_config() {
        // A quantisation config naming both formats, plus a layer the config does not mention.
        let quant = r#"{"quant_method":"inkling2","model":{"parameter_groups":[
            {"compute_dtype":"nvfp4","tensors":["model.llm.layers.0.mlp.experts.w13_weight","model.llm.layers.1.mlp.experts.w13_weight"]},
            {"compute_dtype":"mxfp8","tensors":["model.llm.layers.2.mlp.experts.w13_weight"]},
            {"compute_dtype":"bfloat16","tensors":["model.llm.unembed.weight"]}
        ]}}"#;
        let parsed: QuantConfig = serde_json::from_str(quant).expect("parses");
        let formats = expert_formats(&parsed, 3).expect("three layers are named");
        assert_eq!(
            formats,
            vec![
                ExpertFormat::NvFp4,
                ExpertFormat::NvFp4,
                ExpertFormat::MxFp8
            ]
        );
        // A layer no group names is refused, and so is a layer the model does not have.
        let error = expert_formats(&parsed, 4).expect_err("layer 3 is unnamed");
        assert!(format!("{error}").contains("layer 3"), "{error}");
        let error = expert_formats(&parsed, 2).expect_err("layer 2 is outside the model");
        assert!(format!("{error}").contains("layer 2"), "{error}");
        // A tensor name that is not an expert tensor is ignored rather than misread.
        let other = r#"{"model":{"parameter_groups":[
            {"compute_dtype":"nvfp4","tensors":["model.llm.layers.0.mlp.experts.w13_weight","model.visual.proj"]},
            {"compute_dtype":"mxfp8","tensors":["model.llm.layers.1.mlp.experts.w13_weight"]}
        ]}}"#;
        let parsed: QuantConfig = serde_json::from_str(other).expect("parses");
        assert_eq!(
            expert_formats(&parsed, 2).expect("two layers"),
            vec![ExpertFormat::NvFp4, ExpertFormat::MxFp8]
        );
    }
}

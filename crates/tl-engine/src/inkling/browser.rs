//! The weights browser: every text-model tensor as stored, and its decoded statistics.
//!
//! Statistics are streamed: dense tensors are read in bounded chunks and expert matrices one expert at a
//! time, so answering a query never allocates the whole tensor.

use anyhow::{bail, Context, Result};
use tl_api::{TensorInfo, TensorStats};

use crate::inkling::config::ModelConfig;
use crate::quant::{
    bf16_to_f32, decode_mxfp8, decode_nvfp4, f8_e4m3_to_f32, ue8m0_to_f32, ExpertFormat, Format,
};
use crate::weights::Checkpoint;

/// The logical storage format of a tensor, for display: the checkpoint's own format, except that expert
/// weight tensors are named after the quantisation they hold, `fp8` names an `e4m3` value, and the MXFP8
/// layers' block scales are biased exponents (`u8-exp`) rather than bytes.
pub fn tensor_format(config: &ModelConfig, name: &str, format: Format) -> &'static str {
    if let Some(layer) = expert_layer_of(name) {
        if let Some(expert) = config.expert_formats.get(layer) {
            return expert.name();
        }
    }
    if name.ends_with("_weight_scale") {
        if let Some(layer) = scale_layer_of(name) {
            if config.expert_formats.get(layer) == Some(&ExpertFormat::MxFp8) {
                return "u8-exp";
            }
        }
    }
    match format {
        Format::F8E4M3 => "fp8",
        Format::F16 => "f16",
        Format::Bf16 => "bf16",
        Format::F32 => "f32",
        Format::U8 => "u8",
    }
}

/// The layer a block-scale tensor belongs to, if it is one.
fn scale_layer_of(name: &str) -> Option<usize> {
    // `...experts.w13_weight_scale` -> `...experts.w13_weight`, which is an expert tensor's name.
    let stem = name.strip_suffix("_scale")?;
    expert_layer_of(stem)
}

/// The layer an expert tensor belongs to, if it is one.
fn expert_layer_of(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    if parts.len() != 7 || parts[0] != "model" || parts[2] != "layers" {
        return None;
    }
    if parts[5] != "experts" || (parts[6] != "w13_weight" && parts[6] != "w2_weight") {
        return None;
    }
    parts[3].parse().ok()
}

/// Every `model.llm.*` tensor, sorted by name.
pub fn tensors(checkpoint: &Checkpoint, config: &ModelConfig) -> Vec<TensorInfo> {
    let mut names: Vec<&str> = checkpoint
        .names()
        .filter(|name| name.starts_with("model.llm."))
        .collect();
    names.sort_unstable();
    names
        .into_iter()
        .filter_map(|name| {
            let meta = checkpoint.meta(name)?;
            let format = tensor_format(config, name, meta.format).to_string();
            Some(TensorInfo {
                name: name.to_string(),
                shape: meta.shape.iter().map(|dim| *dim as u64).collect(),
                format,
                bytes: meta.len as u64,
            })
        })
        .collect()
}

/// A streaming accumulator for decoded statistics.
#[derive(Debug, Default, Clone)]
struct Accumulator {
    count: u64,
    min: f32,
    max: f32,
    sum: f64,
    sum_squares: f64,
}

impl Accumulator {
    fn new() -> Self {
        Self {
            count: 0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            sum: 0.0,
            sum_squares: 0.0,
        }
    }

    fn push(&mut self, value: f32) {
        if !value.is_finite() {
            return;
        }
        self.count += 1;
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        self.sum += f64::from(value);
        self.sum_squares += f64::from(value) * f64::from(value);
    }

    fn absorb(&mut self, values: &[f32]) {
        for value in values {
            self.push(*value);
        }
    }

    fn finish(self) -> TensorStats {
        let count = self.count.max(1) as f64;
        TensorStats {
            count: self.count,
            min: if self.count == 0 { 0.0 } else { self.min },
            max: if self.count == 0 { 0.0 } else { self.max },
            mean: (self.sum / count) as f32,
            rms: (self.sum_squares / count).sqrt() as f32,
        }
    }
}

/// Statistics of a densely stored tensor, read in chunks of at most a few million values.
pub(crate) fn dense_stats(
    checkpoint: &Checkpoint,
    name: &str,
    format: Format,
    elements: usize,
) -> Result<TensorStats> {
    let bytes = checkpoint.bytes(name)?;
    let mut accumulator = Accumulator::new();
    let chunk = 1 << 20;
    match format {
        Format::F32 => {
            for values in bytes[..elements * 4].chunks(chunk * 4) {
                let decoded = values
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect::<Vec<_>>();
                accumulator.absorb(&decoded);
            }
        }
        Format::F16 => {
            for values in bytes[..elements * 2].chunks(chunk * 2) {
                let decoded = values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                    .collect::<Vec<_>>();
                accumulator.absorb(&decoded);
            }
        }
        Format::Bf16 => {
            for values in bytes[..elements * 2].chunks(chunk * 2) {
                let decoded = values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                    .collect::<Vec<_>>();
                accumulator.absorb(&decoded);
            }
        }
        Format::F8E4M3 => {
            for values in bytes[..elements].chunks(chunk) {
                let decoded = values
                    .iter()
                    .map(|b| f8_e4m3_to_f32(*b))
                    .collect::<Vec<_>>();
                accumulator.absorb(&decoded);
            }
        }
        Format::U8 => {
            for values in bytes[..elements].chunks(chunk) {
                let decoded = values.iter().map(|b| f32::from(*b)).collect::<Vec<_>>();
                accumulator.absorb(&decoded);
            }
        }
    }
    Ok(accumulator.finish())
}

/// Decoded statistics of one tensor, streamed.
pub fn tensor_stats(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    name: &str,
) -> Result<TensorStats> {
    let meta = checkpoint
        .meta(name)
        .with_context(|| format!("no tensor named {name:?}"))?;
    if let Some(layer) = expert_layer_of(name) {
        let format = config
            .expert_formats
            .get(layer)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("layer {layer} is outside the model"))?;
        return expert_stats(checkpoint, name, format, &meta.shape);
    }
    // The MXFP8 layers' block scales are ue8m0 exponents, not bytes: report the values they stand for.
    if name.ends_with("_weight_scale") {
        if let Some(layer) = scale_layer_of(name) {
            if config.expert_formats.get(layer) == Some(&ExpertFormat::MxFp8) {
                let bytes = checkpoint.bytes(name)?;
                let mut accumulator = Accumulator::new();
                for chunk in bytes.chunks(1 << 20) {
                    accumulator.absorb(
                        &chunk
                            .iter()
                            .map(|byte| ue8m0_to_f32(*byte))
                            .collect::<Vec<_>>(),
                    );
                }
                return Ok(accumulator.finish());
            }
        }
    }
    dense_stats(checkpoint, name, meta.format, meta.elements())
}

/// Statistics of an expert weight tensor: every expert decoded on its own, one at a time.
fn expert_stats(
    checkpoint: &Checkpoint,
    name: &str,
    format: crate::quant::ExpertFormat,
    shape: &[usize],
) -> Result<TensorStats> {
    if shape.len() != 3 {
        bail!("{name} does not have an expert dimension");
    }
    let experts = shape[0];
    let rows = shape[1];
    let cols = shape[2];
    let scale_name = format!("{name}_scale");
    let codes = checkpoint.bytes(name)?;
    let scales = checkpoint.bytes(&scale_name)?;
    let block = format.block();
    let pack = if format == crate::quant::ExpertFormat::NvFp4 {
        2
    } else {
        1
    };
    let code_stride = rows * cols;
    let scale_stride = rows * (cols * pack / block);
    let mut accumulator = Accumulator::new();
    for expert in 0..experts {
        let code = &codes[expert * code_stride..(expert + 1) * code_stride];
        let scale = &scales[expert * scale_stride..(expert + 1) * scale_stride];
        let values = match format {
            ExpertFormat::NvFp4 => {
                let outer = match checkpoint.contains(&format!("{name}_amax")) {
                    true => {
                        let amax = checkpoint.decode(&format!("{name}_amax"))?;
                        let denominator =
                            checkpoint.decode(&format!("{name}_outer_scale_denominator"))?;
                        amax[expert] / denominator[0]
                    }
                    false => 1.0,
                };
                decode_nvfp4(code, scale, rows, cols * pack, outer)?
            }
            crate::quant::ExpertFormat::MxFp8 => decode_mxfp8(code, scale, rows, cols * pack)?,
        };
        accumulator.absorb(&values);
    }
    Ok(accumulator.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_tensors_are_recognised() {
        assert_eq!(
            scale_layer_of("model.llm.layers.20.mlp.experts.w13_weight_scale"),
            Some(20)
        );
        assert_eq!(
            scale_layer_of("model.llm.layers.0.mlp.experts.w2_weight_scale"),
            Some(0)
        );
        assert_eq!(scale_layer_of("model.llm.embed_norm.weight"), None);
    }

    #[test]
    fn expert_tensors_are_recognised() {
        assert_eq!(
            expert_layer_of("model.llm.layers.7.mlp.experts.w13_weight"),
            Some(7)
        );
        assert_eq!(
            expert_layer_of("model.llm.layers.7.mlp.experts.w13_weight_scale"),
            None
        );
        assert_eq!(expert_layer_of("model.llm.layers.7.mlp.gate.weight"), None);
        assert_eq!(
            expert_layer_of("model.llm.layers.20.mlp.experts.w2_weight"),
            Some(20)
        );
    }
}

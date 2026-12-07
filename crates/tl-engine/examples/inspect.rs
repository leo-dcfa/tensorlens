//! Print every text-model tensor of the checkpoint, and the decoded statistics of a few of each format.
//!
//!     cargo run --offline --release -p tl-engine --example inspect -- models/Inkling-2-Mini-b85c3cfa

use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};

use tl_engine::inkling::ModelConfig;
use tl_engine::quant::{bf16_to_f32, decode_mxfp8, decode_nvfp4, f8_e4m3_to_f32, Format};
use tl_engine::weights::Checkpoint;

/// Streaming min/max/mean/rms of a densely stored tensor, without materialising it.
struct Stats {
    count: u64,
    min: f32,
    max: f32,
    sum: f64,
    sum_squares: f64,
    non_finite: u64,
}

impl Stats {
    fn new() -> Self {
        Self {
            count: 0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            sum: 0.0,
            sum_squares: 0.0,
            non_finite: 0,
        }
    }

    fn push(&mut self, value: f32) {
        self.count += 1;
        if !value.is_finite() {
            self.non_finite += 1;
            return;
        }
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

    fn report(&self) -> String {
        let count = self.count.max(1) as f64;
        let mean = self.sum / count;
        let rms = (self.sum_squares / count).sqrt();
        format!(
            "min {:.6e} max {:.6e} mean {:.6e} rms {:.6e} ({} values, {} non-finite)",
            self.min, self.max, mean, rms, self.count, self.non_finite
        )
    }
}

fn dense_stats(bytes: &[u8], format: Format, elements: usize) -> Stats {
    let mut stats = Stats::new();
    match format {
        Format::F32 => {
            for chunk in bytes[..elements * 4].as_chunks::<4>().0 {
                stats.push(f32::from_le_bytes(*chunk));
            }
        }
        Format::F16 => {
            for chunk in bytes[..elements * 2].as_chunks::<2>().0 {
                stats.push(half::f16::from_bits(u16::from_le_bytes(*chunk)).to_f32());
            }
        }
        Format::Bf16 => {
            for chunk in bytes[..elements * 2].as_chunks::<2>().0 {
                stats.push(bf16_to_f32(u16::from_le_bytes(*chunk)));
            }
        }
        Format::F8E4M3 => {
            for byte in &bytes[..elements] {
                stats.push(f8_e4m3_to_f32(*byte));
            }
        }
        Format::U8 => {
            for byte in &bytes[..elements] {
                stats.push(f32::from(*byte));
            }
        }
    }
    stats
}

/// Decode the first expert of a quantised expert tensor and collect its statistics.
fn expert_stats(checkpoint: &Checkpoint, name: &str, format: &str) -> Result<Stats> {
    let meta = checkpoint
        .meta(name)
        .with_context(|| format!("looking up {name}"))?;
    if meta.shape.len() != 3 {
        bail!("{name} does not have an expert dimension");
    }
    let rows = meta.shape[1];
    let scale_name = format!("{name}_scale");
    let scales = checkpoint.bytes(&scale_name)?;
    let codes = checkpoint.bytes(name)?;
    let (values, scale_bytes) = match format {
        "nvfp4" => {
            let cols = meta.shape[2] * 2;
            let outer = if checkpoint.contains(&format!("{name}_amax")) {
                let amax = checkpoint.decode(&format!("{name}_amax"))?;
                let denominator = checkpoint.decode(&format!("{name}_outer_scale_denominator"))?;
                amax[0] / denominator[0]
            } else {
                1.0
            };
            let code_stride = rows * cols / 2;
            let scale_stride = rows * (cols / 16);
            (
                decode_nvfp4(
                    &codes[..code_stride],
                    &scales[..scale_stride],
                    rows,
                    cols,
                    outer,
                )?,
                scale_stride,
            )
        }
        "mxfp8" => {
            let cols = meta.shape[2];
            let code_stride = rows * cols;
            let scale_stride = rows * (cols / 32);
            (
                decode_mxfp8(&codes[..code_stride], &scales[..scale_stride], rows, cols)?,
                scale_stride,
            )
        }
        other => bail!("unknown expert format {other}"),
    };
    let _ = scale_bytes;
    let mut stats = Stats::new();
    stats.absorb(&values);
    Ok(stats)
}

fn main() -> Result<()> {
    let directory = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/Inkling-2-Mini-b85c3cfa".to_string());
    let config = ModelConfig::load(&directory)?;
    let checkpoint = Checkpoint::open(&directory)?;
    let layer_format = |name: &str| -> Option<&'static str> {
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() != 7 || parts[2] != "layers" || parts[5] != "experts" {
            return None;
        }
        if parts[6] != "w13_weight" && parts[6] != "w2_weight" {
            return None;
        }
        let layer: usize = parts[3].parse().ok()?;
        Some(config.expert_formats.get(layer)?.name())
    };

    let mut names: Vec<&str> = checkpoint
        .names()
        .filter(|name| name.starts_with("model.llm."))
        .collect();
    names.sort_unstable();
    let mut formats: BTreeMap<String, usize> = BTreeMap::new();
    println!("{} text-model tensors", names.len());
    for name in &names {
        let meta = checkpoint.meta(name).expect("listed tensor");
        let format = match layer_format(name) {
            Some(expert) => expert.to_string(),
            None => meta.format.name().to_ascii_lowercase(),
        };
        *formats.entry(format.clone()).or_default() += 1;
        let shape: Vec<String> = meta.shape.iter().map(usize::to_string).collect();
        println!("{name:<58} {format:<8} [{}]", shape.join(", "));
    }
    println!();
    let summary: Vec<String> = formats
        .iter()
        .map(|(format, count)| format!("{format}: {count}"))
        .collect();
    println!("formats: {}", summary.join(", "));
    println!();

    // Three tensors of each format, decoded and summarised.
    let mut decodable: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for name in &names {
        let meta = checkpoint.meta(name).expect("listed tensor");
        let format = match layer_format(name) {
            Some(expert) => expert.to_string(),
            None => meta.format.name().to_ascii_lowercase(),
        };
        // Statistics are only meaningful on tensors we can decode whole or by expert.
        let usable = layer_format(name).is_some()
            || matches!(meta.format, Format::F32 | Format::Bf16 | Format::F8E4M3);
        if usable {
            decodable.entry(format).or_default().push(name);
        }
    }
    for (format, candidates) in decodable {
        println!("== {format}: three of {} tensors", candidates.len());
        for name in candidates.iter().take(3) {
            let stats = match layer_format(name) {
                Some(expert) => expert_stats(&checkpoint, name, expert)?,
                None => {
                    let meta = checkpoint.meta(name).expect("listed tensor");
                    if meta.elements() > 20_000_000 {
                        // A big matrix (the embedding or the head): statistics on a bounded prefix.
                        let sample = 1_000_000usize.min(meta.elements());
                        dense_stats(checkpoint.bytes(name)?, meta.format, sample)
                    } else {
                        dense_stats(checkpoint.bytes(name)?, meta.format, meta.elements())
                    }
                }
            };
            let note = if layer_format(name).is_some() {
                " (first expert)"
            } else {
                ""
            };
            println!("   {name:<58} {}{}", stats.report(), note);
        }
    }
    Ok(())
}

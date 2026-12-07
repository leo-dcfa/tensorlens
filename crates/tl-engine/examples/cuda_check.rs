//! Run the oracle prompts on the GPU and on the CPU reference and compare them visit by visit.
//!
//!     cargo run --release -p tl-engine --example cuda_check -- <model dir> [--no-cpu]

use std::path::PathBuf;

use anyhow::{Context, Result};
use tl_engine::cuda::CudaModel;
use tl_engine::inkling::model::ForwardPlan;
use tl_engine::{ForwardOutput, Model};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        dot += f64::from(*x) * f64::from(*y);
        aa += f64::from(*x) * f64::from(*x);
        bb += f64::from(*y) * f64::from(*y);
    }
    (dot / (aa.sqrt() * bb.sqrt()).max(1e-30)) as f32
}

fn relative(a: &[f32], b: &[f32]) -> f32 {
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        diff += f64::from(x - y) * f64::from(x - y);
        norm += f64::from(*y) * f64::from(*y);
    }
    (diff.sqrt() / norm.sqrt().max(1e-30)) as f32
}

fn top(logits: &[f32]) -> (usize, f32) {
    logits
        .iter()
        .copied()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, v)| {
            if v > best.1 {
                (i, v)
            } else {
                best
            }
        })
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let directory = PathBuf::from(
        arguments
            .next()
            .context("usage: cuda_check <model dir> [--no-cpu]")?,
    );
    let with_cpu = arguments.next().as_deref() != Some("--no-cpu");
    let oracle: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        "tests/fixtures/oracle/oracle.json",
    )?)?;
    let started = std::time::Instant::now();
    let model = Model::load(&directory)?;
    eprintln!(
        "host model loaded in {:.1}s",
        started.elapsed().as_secs_f32()
    );
    let started = std::time::Instant::now();
    let gpu = CudaModel::load(&model, 0, None)?;
    let (free, total) = gpu.memory()?;
    eprintln!(
        "{}: weights copied in {:.1}s, {:.1} of {:.1} GiB in use",
        gpu.device_name(),
        started.elapsed().as_secs_f32(),
        (total - free) as f64 / 1073741824.0,
        total as f64 / 1073741824.0
    );
    let schedule = model.schedule();
    let plan = ForwardPlan {
        schedule: &schedule,
        interventions: &[],
        record: true,
        record_sublayers: true,
    };
    let vocabulary = model.vocabulary();
    let width = model.hidden_size();
    for (name, prompt) in oracle["prompts"].as_object().context("prompts")? {
        let ids: Vec<u32> = prompt["ids"]
            .as_array()
            .context("ids")?
            .iter()
            .map(|value| value.as_u64().unwrap_or(0) as u32)
            .collect();
        let rows = ids.len();
        let mut state = gpu.new_state_for(schedule.len())?;
        let step = std::time::Instant::now();
        let ours: ForwardOutput = gpu.forward(&model, &ids, &mut state, &plan)?;
        let gpu_seconds = step.elapsed().as_secs_f32();
        let tops: Vec<usize> = (0..rows)
            .map(|row| top(&ours.logits[row * vocabulary..(row + 1) * vocabulary]).0)
            .collect();
        println!("{name}: {rows} tokens, gpu {gpu_seconds:.3}s, top tokens {tops:?}");
        if let Some(expected) = prompt["top1"].as_array() {
            println!("  oracle top1: {expected:?}");
        }
        if !with_cpu {
            continue;
        }
        let mut cpu_state = model.new_state();
        let step = std::time::Instant::now();
        let reference = model.forward(&ids, &mut cpu_state, &plan)?;
        println!("  cpu {:.1}s", step.elapsed().as_secs_f32());
        let cpu_tops: Vec<usize> = (0..rows)
            .map(|row| top(&reference.logits[row * vocabulary..(row + 1) * vocabulary]).0)
            .collect();
        println!("  cpu top tokens {cpu_tops:?}");
        let mut worst = (1.0f32, 0usize, "");
        let mut first_bad: Option<(usize, &str, f32)> = None;
        for (visit, (a, b)) in ours.visits.iter().zip(&reference.visits).enumerate() {
            let sa = a.sublayers.as_ref().context("gpu sublayers")?;
            let sb = b.sublayers.as_ref().context("cpu sublayers")?;
            for (label, x, y) in [
                ("resid_pre", &a.resid_pre, &b.resid_pre),
                ("attn", &sa.attn, &sb.attn),
                ("attn_out", &a.attn_out, &b.attn_out),
                ("resid_mid", &sa.resid_mid, &sb.resid_mid),
                ("mlp_in", &sa.mlp_in, &sb.mlp_in),
                ("mlp", &sa.mlp, &sb.mlp),
                ("mlp_out", &a.mlp_out, &b.mlp_out),
            ] {
                let cos = cosine(x, y);
                if cos < worst.0 {
                    worst = (cos, visit, label);
                }
                if first_bad.is_none() && (cos < 0.9999 || cos.is_nan()) {
                    first_bad = Some((visit, label, cos));
                }
            }
            // Substitution: the GPU experts on the CPU's own expert input, against the CPU's output.
            let layer = schedule.layers[visit];
            let substituted = gpu.experts_output(layer, &sb.mlp_in, rows)?;
            let same_experts = a
                .experts
                .iter()
                .zip(&b.experts)
                .all(|(x, y)| x.iter().map(|h| h.0).eq(y.iter().map(|h| h.0)));
            if name == "capital" {
                println!(
                    "  visit {visit:2} layer {layer:2}: resid {:.6} attn {:.6} resid_mid {:.6} mlp_in {:.6} mlp {:.6} | experts on cpu input {:.7} | same routing {same_experts}",
                    cosine(&a.resid_pre, &b.resid_pre),
                    cosine(&sa.attn, &sb.attn),
                    cosine(&sa.resid_mid, &sb.resid_mid),
                    cosine(&sa.mlp_in, &sb.mlp_in),
                    cosine(&sa.mlp, &sb.mlp),
                    cosine(&substituted, &sb.mlp),
                );
            }
        }
        println!(
            "  worst cosine {:.6} at visit {} ({}); first below 0.9999: {:?}",
            worst.0, worst.1, worst.2, first_bad
        );
        println!(
            "  final hidden: cosine {:.6}, relative {:.5}; logits relative {:.5}",
            cosine(&ours.hidden, &reference.hidden),
            relative(&ours.hidden, &reference.hidden),
            relative(&ours.logits, &reference.logits)
        );
        let _ = width;
    }
    Ok(())
}

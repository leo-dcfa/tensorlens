//! Compare the engine's forward pass against MTPLX's recorded reference (`tests/fixtures/oracle`).
//!
//! Run with the release profile; it needs the checkpoint on disk:
//!
//!     timeout 3000 cargo test --offline --release -p tl-engine --test oracle -- --nocapture --test-threads=1

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use half::f16;
use serde_json::Value;

use tl_engine::{ForwardOutput, Model};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

fn model_dir() -> PathBuf {
    match std::env::var("TL_MODEL_DIR") {
        Ok(value) => PathBuf::from(value),
        Err(_) => workspace_root().join("models/Inkling-2-Mini-b85c3cfa"),
    }
}

fn oracle_dir() -> PathBuf {
    workspace_root().join("tests/fixtures/oracle")
}

/// A tiny NumPy `.npy` reader: the header is ASCII, the data is raw little-endian `f16`.
fn read_npy_f16(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("{} is not a NumPy file", path.display());
    }
    let major = bytes[6];
    let (header_len, header_start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .context("the .npy header is not ASCII")?;
    if !header.contains("<f2") {
        bail!("{} is not little-endian f16", path.display());
    }
    let shape_start = header
        .find("'shape'")
        .context("no shape in the .npy header")?;
    let open = header[shape_start..]
        .find('(')
        .context("no shape tuple in the .npy header")?
        + shape_start;
    let close = header[open..]
        .find(')')
        .context("unterminated shape tuple")?
        + open;
    let shape: Vec<usize> = header[open + 1..close]
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| part.trim().parse::<usize>())
        .collect::<Result<_, _>>()
        .context("parsing the .npy shape")?;
    let data = &bytes[header_start + header_len..];
    let count: usize = shape.iter().product();
    if data.len() < count * 2 {
        bail!("{} is shorter than its shape says", path.display());
    }
    let mut values = Vec::with_capacity(count);
    for chunk in data[..count * 2].as_chunks::<2>().0 {
        values.push(f16::from_bits(u16::from_le_bytes(*chunk)).to_f32());
    }
    Ok((shape, values))
}

/// Cosine similarity and relative L2 error of two equally sized vectors.
fn compare(ours: &[f32], reference: &[f32]) -> (f32, f32) {
    let mut dot = 0.0f64;
    let mut ours_sq = 0.0f64;
    let mut reference_sq = 0.0f64;
    let mut difference_sq = 0.0f64;
    for (a, b) in ours.iter().zip(reference) {
        let (a, b) = (f64::from(*a), f64::from(*b));
        dot += a * b;
        ours_sq += a * a;
        reference_sq += b * b;
        difference_sq += (a - b) * (a - b);
    }
    let cosine = if ours_sq > 0.0 && reference_sq > 0.0 {
        (dot / (ours_sq.sqrt() * reference_sq.sqrt())) as f32
    } else {
        1.0
    };
    let relative = if reference_sq > 0.0 {
        (difference_sq / reference_sq).sqrt() as f32
    } else {
        0.0
    };
    (cosine, relative)
}

fn row(values: &[f32], row: usize, width: usize) -> &[f32] {
    &values[row * width..(row + 1) * width]
}

/// The worst (lowest cosine, highest relative error) row of `ours` against `reference`, both `rows x width`.
fn worst(ours: &[f32], reference: &[f32], rows: usize, width: usize) -> (f32, f32) {
    let mut min_cosine = f32::INFINITY;
    let mut max_relative = 0.0f32;
    for position in 0..rows {
        let (cosine, relative) =
            compare(row(ours, position, width), row(reference, position, width));
        min_cosine = min_cosine.min(cosine);
        max_relative = max_relative.max(relative);
    }
    (min_cosine, max_relative)
}

/// Cosine similarity of the *whole* `positions x width` block (used for the substitution check).
fn cosine(ours: &[f32], reference: &[f32]) -> f32 {
    compare(ours, reference).0
}

fn top_logits(logits: &[f32]) -> (u32, f32) {
    let mut best = (f32::NEG_INFINITY, 0u32);
    for (index, value) in logits.iter().enumerate() {
        if *value > best.0 {
            best = (*value, index as u32);
        }
    }
    let mut runner_up = f32::NEG_INFINITY;
    for (index, value) in logits.iter().enumerate() {
        if index as u32 != best.1 && *value > runner_up {
            runner_up = *value;
        }
    }
    (best.1, best.0 - runner_up)
}

/// Softmax over the values of `values`, subtracting the maximum first.
fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    let exps: Vec<f32> = values.iter().map(|value| (value - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|value| value / sum).collect()
}

/// KL divergence `sum p * ln(p / q)`; `q` entries are floored at a tiny value so a zero is finite.
fn kl(p: &[f32], q: &[f32]) -> f32 {
    p.iter()
        .zip(q)
        .map(|(p, q)| {
            if *p <= 0.0 {
                0.0
            } else {
                p * (p / q.max(1e-12)).ln()
            }
        })
        .sum()
}

fn sublayer<'a>(output: &'a ForwardOutput, visit: usize, name: &str) -> Option<&'a [f32]> {
    let record = output.visits.get(visit)?;
    match name {
        "resid" => Some(&record.resid_pre),
        "attn_out" => Some(&record.attn_out),
        "mlp_out" => Some(&record.mlp_out),
        other => record.sublayers.as_ref().map(|sublayers| match other {
            "attn" => &sublayers.attn[..],
            "resid_mid" => &sublayers.resid_mid[..],
            "mlp_in" => &sublayers.mlp_in[..],
            "mlp" => &sublayers.mlp[..],
            _ => panic!("unknown sublayer {other}"),
        }),
    }
}

#[test]
fn oracle_reference_matches() -> Result<()> {
    let directory = model_dir();
    if !directory.exists() {
        eprintln!(
            "SKIPPED oracle test: no checkpoint at {} (set TL_MODEL_DIR)",
            directory.display()
        );
        return Ok(());
    }
    let oracle: Value =
        serde_json::from_str(&std::fs::read_to_string(oracle_dir().join("oracle.json"))?)?;
    let prompts = oracle["prompts"]
        .as_object()
        .context("oracle.json has no prompts")?;
    let started = std::time::Instant::now();
    eprintln!("loading {} ...", directory.display());
    let model = Model::load(&directory)?;
    let width = model.config.text.hidden_size;
    eprintln!("loaded in {:.1}s", started.elapsed().as_secs_f32());
    // `TL_BACKEND=cuda` runs the same checks through the GPU backend.
    let gpu = match std::env::var("TL_BACKEND").as_deref() {
        Ok("cuda") => {
            let gpu = tl_engine::cuda::CudaModel::load(&model, 0, None)?;
            eprintln!("backend: cuda on {}", gpu.device_name());
            Some(gpu)
        }
        _ => None,
    };

    // Every prompt: a full forward with captures and the four sublayers.
    let mut forwards: Vec<(String, Vec<u32>, ForwardOutput)> = Vec::new();
    for (name, prompt) in prompts {
        let ids: Vec<u32> = prompt["ids"]
            .as_array()
            .context("ids")?
            .iter()
            .map(|value| value.as_u64().unwrap_or(0) as u32)
            .collect();
        let step = std::time::Instant::now();
        let output = match &gpu {
            Some(gpu) => {
                let mut state = gpu.new_state_for(model.visit_order().len())?;
                gpu.forward_plain(&model, &ids, &mut state, true)?
            }
            None => model.forward_plain(&ids, &mut model.new_state(), true)?,
        };
        eprintln!(
            "{name}: {} tokens, full forward {:.1}s",
            ids.len(),
            step.elapsed().as_secs_f32()
        );
        forwards.push((name.clone(), ids, output));
    }

    let mut failures: Vec<String> = Vec::new();

    // Check 1: the residual entering every visit of `capital`, and its sublayers.
    eprintln!();
    eprintln!("check 1: residual stream and sublayers of `capital` (residual cos >= 0.98, relative <= 0.21;");
    eprintln!("          attn and resid_mid cos >= 0.99 for visits 0..=6)");
    let (_, ids, output) = forwards
        .iter()
        .find(|(name, _, _)| name == "capital")
        .context("the oracle has no `capital` prompt")?;
    let rows = ids.len();
    let prompt = &prompts["capital"];
    let (file_shape, reference) =
        read_npy_f16(&oracle_dir().join(prompt["resid_file"].as_str().context("resid_file")?))?;
    let shape: Vec<usize> = prompt["resid_shape"]
        .as_array()
        .context("resid_shape")?
        .iter()
        .map(|value| value.as_u64().unwrap_or(0) as usize)
        .collect();
    let expected_visits = output.visits.len() + 1;
    if file_shape != shape || shape != [expected_visits, rows, width] {
        bail!(
            "capture shapes disagree: file {file_shape:?}, oracle {shape:?}, ours [{expected_visits}, {rows}, {width}]"
        );
    }
    let taps: Vec<(&str, Vec<f32>)> = ["attn", "resid_mid", "mlp_in", "mlp"]
        .iter()
        .map(|what| {
            let (_, data) = read_npy_f16(&oracle_dir().join(format!("capital.sub.{what}.npy")))?;
            Ok((*what, data))
        })
        .collect::<Result<Vec<_>>>()?;
    let reference_block = |visit: usize, data: &[f32]| -> Vec<f32> {
        (0..rows)
            .flat_map(|position| {
                let base = (visit * rows + position) * width;
                data[base..base + width].to_vec()
            })
            .collect()
    };
    eprintln!(
        "{:<6} {:<22} {:<22} {:<22} {:<22} {:<22}",
        "visit", "resid", "attn", "resid_mid", "mlp_in", "mlp"
    );
    for visit in 0..expected_visits {
        let ours = if visit < output.visits.len() {
            sublayer(output, visit, "resid").context("resid")?
        } else {
            &output.hidden
        };
        let (resid_cosine, resid_relative) =
            worst(ours, &reference_block(visit, &reference), rows, width);
        let mut cells: Vec<String> = Vec::new();
        for (what, data) in &taps {
            if visit >= output.visits.len() {
                cells.push(String::new());
                continue;
            }
            let Some(values) = sublayer(output, visit, what) else {
                cells.push(String::new());
                continue;
            };
            let (cosine, relative) = worst(values, &reference_block(visit, data), rows, width);
            cells.push(format!("{cosine:.6}/{relative:.4}"));
            if (*what == "attn" || *what == "resid_mid") && visit <= 6 && cosine < 0.99 {
                failures.push(format!(
                    "visit {visit}: sublayer {what} cosine {cosine:.6} < 0.99"
                ));
            }
        }
        eprintln!(
            "{visit:<6} {:<22} {:<22} {:<22} {:<22} {:<22}",
            format!("{resid_cosine:.6}/{resid_relative:.4}"),
            cells.first().cloned().unwrap_or_default(),
            cells.get(1).cloned().unwrap_or_default(),
            cells.get(2).cloned().unwrap_or_default(),
            cells.get(3).cloned().unwrap_or_default(),
        );
        // A cosine of 0.98 between vectors of equal norm is already a relative distance of 0.20, so the
        // relative bound sits just above it: it catches a wrong norm, not a second accuracy target. (The
        // CUDA backend measured 0.982 / 0.2027 at its worst visit, the CPU 0.988 / 0.158.)
        if resid_cosine < 0.98 || resid_relative > 0.21 {
            failures.push(format!(
                "residual at visit {visit}: cosine {resid_cosine:.6}, relative {resid_relative:.4}"
            ));
        }
    }

    // Check 2: the top-1 logit at every position of every prompt.
    eprintln!();
    eprintln!("check 2: top-1 token at every position");
    for (name, ids, output) in &forwards {
        let prompt = &prompts[name];
        let top = prompt["top"].as_array().context("top")?;
        let vocabulary = output.logits.len() / ids.len();
        for (position, oracle_top) in top.iter().enumerate() {
            let (ours, margin) = top_logits(row(&output.logits, position, vocabulary));
            let oracle_ids: Vec<u32> = oracle_top["ids"]
                .as_array()
                .context("top ids")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(0) as u32)
                .collect();
            let oracle_logits: Vec<f32> = oracle_top["logits"]
                .as_array()
                .context("top logits")?
                .iter()
                .map(|value| value.as_f64().unwrap_or(0.0) as f32)
                .collect();
            let oracle_margin = oracle_logits[0] - oracle_logits[1];
            // The oracle's logits are bf16: its own ordering is only meaningful beyond its quantisation
            // step, so a near-tie within one bf16 ulp of the top logit is not a disagreement.
            let bf16_ulp = if oracle_logits[0] == 0.0 {
                0.0
            } else {
                (2.0f32).powi(oracle_logits[0].abs().log2().floor() as i32 - 7)
            };
            let expected = oracle_ids[0];
            eprintln!(
                "  {name} position {position}: ours {ours} oracle {expected} (oracle margin {oracle_margin:.3}, bf16 ulp {bf16_ulp:.3})"
            );
            if ours != expected {
                if oracle_margin < 0.05 {
                    eprintln!("    (skipped: the oracle's top two are within 0.05)");
                } else if oracle_margin < bf16_ulp {
                    eprintln!("    (skipped: the oracle's top two are within one bf16 step)");
                } else {
                    failures.push(format!(
                        "{name} position {position}: top-1 {ours} != {expected} (margin {oracle_margin:.3}, ours {margin:.3})"
                    ));
                }
            }
        }
    }

    // Check 3: greedy continuations. `code` and `count` must match all twelve tokens.
    eprintln!();
    eprintln!("check 3: greedy continuation (code and count must match 12/12)");
    for (name, ids, _) in &forwards {
        let expected: Vec<u32> = prompts[name]["greedy_ids"]
            .as_array()
            .context("greedy_ids")?
            .iter()
            .take(12)
            .map(|value| value.as_u64().unwrap_or(0) as u32)
            .collect();
        let step = std::time::Instant::now();
        let got = match &gpu {
            Some(gpu) => gpu.greedy(&model, ids, expected.len())?,
            None => model.greedy(ids, expected.len(), &mut model.new_state())?,
        };
        let matched = got
            .iter()
            .zip(&expected)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "  {name}: matched {matched}/{} ({:.1}s)\n          got      {got:?}\n          expected {expected:?}",
            expected.len(),
            step.elapsed().as_secs_f32()
        );
        let required = *name == "code" || *name == "count";
        if required && matched < expected.len() {
            failures.push(format!(
                "{name}: greedy continuation matched {matched}/{} (required)",
                expected.len()
            ));
        }
    }

    // Check 4: the KL divergence over the oracle's top ten ids, per prompt, averaged over positions.
    eprintln!();
    eprintln!("check 4: KL divergence over the oracle's top-10 ids (renormalised), averaged over positions");
    for (name, ids, output) in &forwards {
        let prompt = &prompts[name];
        let top = prompt["top"].as_array().context("top")?;
        let vocabulary = output.logits.len() / ids.len();
        let mut total = 0.0f32;
        for (position, oracle_top) in top.iter().enumerate() {
            let oracle_ids: Vec<usize> = oracle_top["ids"]
                .as_array()
                .context("top ids")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(0) as usize)
                .collect();
            let oracle_logits: Vec<f32> = oracle_top["logits"]
                .as_array()
                .context("top logits")?
                .iter()
                .map(|value| value.as_f64().unwrap_or(0.0) as f32)
                .collect();
            let ours_logits: Vec<f32> = oracle_ids
                .iter()
                .map(|index| row(&output.logits, position, vocabulary)[*index])
                .collect();
            total += kl(&softmax(&oracle_logits), &softmax(&ours_logits));
        }
        let mean = total / ids.len() as f32;
        eprintln!("  {name}: mean KL {mean:.5}");
        if mean > 0.02 {
            failures.push(format!("{name}: mean KL {mean:.5} > 0.02"));
        }
    }

    // Check 5: one mechanism at a time. Give our experts the oracle's own expert input and compare with
    // the oracle's expert output. This separates the experts from the path that produced their input.
    eprintln!();
    eprintln!(
        "check 5: the oracle's mlp_in through our experts vs the oracle's mlp (cos >= 0.999)"
    );
    let oracle_mlp_in = taps
        .iter()
        .find(|(what, _)| *what == "mlp_in")
        .map(|(_, data)| data);
    let oracle_mlp = taps
        .iter()
        .find(|(what, _)| *what == "mlp")
        .map(|(_, data)| data);
    if let (Some(oracle_mlp_in), Some(oracle_mlp)) = (oracle_mlp_in, oracle_mlp) {
        let schedule = model.schedule();
        for visit in (0..=6).chain(42..48) {
            if visit >= output.visits.len() {
                continue;
            }
            let layer = schedule.layers[visit];
            let input = reference_block(visit, oracle_mlp_in);
            let ours = match &gpu {
                Some(gpu) => gpu.experts_output(layer, &input, rows)?,
                None => model.experts_output(layer, &input, rows)?,
            };
            let theirs = reference_block(visit, oracle_mlp);
            let cosine = cosine(&ours, &theirs);
            eprintln!(
                "  visit {visit:>2} (layer {layer:>2}): cosine {cosine:.7}, relative {:.5}",
                compare(&ours, &theirs).1
            );
            if cosine < 0.999 {
                failures.push(format!(
                    "visit {visit}: our experts on the oracle's mlp_in have cosine {cosine:.7} < 0.999"
                ));
            }
        }
    } else {
        bail!("the capital sublayer dumps are missing");
    }

    eprintln!();
    eprintln!("total {:.1}s", started.elapsed().as_secs_f32());
    if !failures.is_empty() {
        eprintln!();
        eprintln!("{} checks failed:", failures.len());
        for failure in &failures {
            eprintln!("  - {failure}");
        }
        bail!("{} oracle checks failed", failures.len());
    }
    Ok(())
}

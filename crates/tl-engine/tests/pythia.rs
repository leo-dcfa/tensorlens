//! Pythia against Hugging Face transformers (`tests/fixtures/pythia-*`, made by `tools/make_pythia_oracle.py`),
//! and the engine around it.
//!
//! Needs the checkpoints in `models/` (or `TL_PYTHIA_DIR` for pythia-70m); a missing one is skipped:
//!
//!     cargo test --release -p tl-engine --test pythia -- --nocapture

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use serde_json::Value;
use tl_api::{
    Engine, EngineError, GenerateRequest, Intervention, LensEvent, LensOptions, PassFilter,
    Sampling, Site, SteerDirection, TokenPhase,
};
use tl_engine::{EngineOptions, PythiaEngine, PythiaModel, TokenizerFile};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the workspace root exists")
}

/// The checkpoint folder of `name`, if it is on this machine.
fn model_dir(name: &str) -> Option<PathBuf> {
    let folder = match (name, std::env::var("TL_PYTHIA_DIR")) {
        ("pythia-70m", Ok(folder)) => PathBuf::from(folder),
        _ => workspace_root().join("models").join(name),
    };
    if folder.join("model.safetensors").is_file() {
        Some(folder)
    } else {
        eprintln!("skipping {name}: no checkpoint at {}", folder.display());
        None
    }
}

/// A NumPy `.npy` file of little-endian `f32`: its shape and values.
fn read_npy(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(
        &bytes[..6],
        b"\x93NUMPY",
        "{} is not a NumPy file",
        path.display()
    );
    let (header_len, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[start..start + header_len]).expect("an ASCII header");
    assert!(header.contains("<f4"), "{} is not f32", path.display());
    assert!(header.contains("'fortran_order': False"));
    let open = header.find("'shape': (").expect("a shape") + "'shape': (".len();
    let close = header[open..].find(')').expect("a closed shape") + open;
    let shape: Vec<usize> = header[open..close]
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| part.trim().parse().expect("a dimension"))
        .collect();
    let values: Vec<f32> = bytes[start + header_len..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(values.len(), shape.iter().product::<usize>());
    (shape, values)
}

/// The largest relative L2 distance between matching rows of two `rows x width` arrays.
fn worst_relative(ours: &[f32], reference: &[f32], width: usize) -> f64 {
    assert_eq!(ours.len(), reference.len());
    ours.chunks(width)
        .zip(reference.chunks(width))
        .map(|(a, b)| {
            let difference: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                .sum();
            let size: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
            (difference / size.max(1e-30)).sqrt()
        })
        .fold(0.0, f64::max)
}

/// Every site of every layer, the final state, the logits and a greedy continuation, against the reference.
fn check_against_reference(name: &str) {
    let Some(folder) = model_dir(name) else {
        return;
    };
    let fixtures = workspace_root().join("tests/fixtures").join(name);
    let index: Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures.join("index.json")).unwrap())
            .unwrap();
    let model = PythiaModel::load(&folder).expect("the model loads");
    let tokenizer = TokenizerFile::load(&folder).expect("the tokenizer loads");
    let width = model.hidden_size();
    let vocabulary = model.vocabulary();
    let layers = model.config.num_hidden_layers;
    assert_eq!(index["layers"].as_u64().unwrap() as usize, layers);
    // Both sides compute in f32 from the same f16 weights, so they should agree to rounding.
    const TOLERANCE: f64 = 5e-3;
    for (prompt, entry) in index["prompts"].as_object().unwrap() {
        let ids: Vec<u32> = entry["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            tokenizer.encode(entry["text"].as_str().unwrap()).unwrap(),
            ids,
            "{name}/{prompt}: the tokenizer disagrees"
        );
        let rows = ids.len();
        let mut state = model.new_state();
        let output = model.forward(&ids, &mut state, &[], true).unwrap();
        assert_eq!(output.visits.len(), layers);
        let mut worst = [0.0f64; 4];
        for (kind, slot) in [("resid", 0), ("attn", 1), ("mlp", 2)] {
            let (shape, reference) = read_npy(&fixtures.join(format!("{prompt}.{kind}.npy")));
            assert_eq!(shape, vec![layers, rows, width]);
            for (layer, record) in output.visits.iter().enumerate() {
                let ours = match slot {
                    0 => &record.resid_pre,
                    1 => &record.attn_out,
                    _ => &record.mlp_out,
                };
                let expected = &reference[layer * rows * width..(layer + 1) * rows * width];
                let relative = worst_relative(ours, expected, width);
                assert!(
                    relative < TOLERANCE,
                    "{name}/{prompt}: {kind} of layer {layer} is off by {relative:.2e}"
                );
                if std::env::var("TL_VERBOSE").is_ok() {
                    println!(
                        "  {prompt} {kind} layer {layer}: {relative:.1e} (row norm {:.1})",
                        f64::from(tl_engine::ops::l2_norm(&ours[..width]))
                    );
                }
                worst[slot] = worst[slot].max(relative);
            }
        }
        let (_, reference) = read_npy(&fixtures.join(format!("{prompt}.final.npy")));
        worst[3] = worst_relative(&output.hidden, &reference, width);
        assert!(
            worst[3] < TOLERANCE,
            "{name}/{prompt}: final state off by {:.2e}",
            worst[3]
        );

        // The reference's ten strongest logits at every position: the same top token, the same values.
        let mut logit_gap = 0.0f32;
        for (position, top) in entry["top"].as_array().unwrap().iter().enumerate() {
            let row = &output.logits[position * vocabulary..(position + 1) * vocabulary];
            let best = (0..vocabulary)
                .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                .unwrap();
            assert_eq!(
                best as u64,
                top["ids"][0].as_u64().unwrap(),
                "{name}/{prompt}: top token at position {position}"
            );
            for (id, logit) in top["ids"]
                .as_array()
                .unwrap()
                .iter()
                .zip(top["logits"].as_array().unwrap())
            {
                let gap =
                    (row[id.as_u64().unwrap() as usize] - logit.as_f64().unwrap() as f32).abs();
                logit_gap = logit_gap.max(gap);
            }
        }
        assert!(
            logit_gap < 2e-2,
            "{name}/{prompt}: a logit is off by {logit_gap}"
        );

        // Greedy decoding through the key/value cache gives the reference's continuation (the reference
        // recomputes the whole sequence at every step).
        let expected: Vec<u32> = entry["greedy"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            model.greedy(&ids, expected.len()).unwrap(),
            expected,
            "{name}/{prompt}: greedy continuation"
        );
        println!(
            "{name}/{prompt}: {rows} tokens; worst relative error resid {:.1e} attn {:.1e} mlp {:.1e} final {:.1e}; worst logit gap {logit_gap:.1e}; greedy {} tokens equal",
            worst[0], worst[1], worst[2], worst[3], expected.len()
        );
    }
}

#[test]
fn pythia_70m_matches_transformers() {
    check_against_reference("pythia-70m");
}

#[test]
fn pythia_160m_matches_transformers() {
    check_against_reference("pythia-160m");
}

#[test]
fn reading_in_pieces_is_reading_at_once() {
    let Some(folder) = model_dir("pythia-70m") else {
        return;
    };
    let model = PythiaModel::load(&folder).unwrap();
    let ids: Vec<u32> = vec![510, 5347, 273, 6181, 310, 253, 5347, 273];
    let vocabulary = model.vocabulary();
    let mut whole_state = model.new_state();
    let whole = model.forward(&ids, &mut whole_state, &[], false).unwrap();
    let mut state = model.new_state();
    let mut pieces = Vec::new();
    for chunk in [&ids[..3], &ids[3..4], &ids[4..]] {
        pieces.extend(model.forward(chunk, &mut state, &[], false).unwrap().logits);
    }
    assert_eq!(state.len, ids.len());
    let gap = whole
        .logits
        .iter()
        .zip(&pieces)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let size = whole.logits.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    println!("cached and uncached logits differ by at most {gap} (largest logit {size})");
    assert!(
        gap < 1e-4 * size,
        "cached and uncached logits differ by {gap} of {size}"
    );
    assert_eq!(whole.logits.len(), ids.len() * vocabulary);
    // The context limit is enforced.
    let mut full = model.new_state();
    let too_long = vec![510u32; model.config.max_position_embeddings + 1];
    assert!(model.forward(&too_long[..1], &mut full, &[], false).is_ok());
    assert!(model
        .forward(&too_long, &mut model.new_state(), &[], false)
        .is_err());
}

/// Run one request and collect its token events.
fn run(engine: &PythiaEngine, prompt: &str, max_new_tokens: u32) -> (String, Vec<LensEvent>) {
    let ids: Vec<u32> = engine
        .tokenize(prompt)
        .unwrap()
        .into_iter()
        .map(|token| token.id)
        .collect();
    let request = GenerateRequest {
        request_id: "test".to_string(),
        prompt: ids,
        max_new_tokens,
        sampling: Sampling::default(),
        stop_ids: engine.stop_ids(),
        lens: LensOptions {
            trace_prompt: true,
            logit_lens_top_k: 3,
            next_top_k: 5,
        },
    };
    let mut events = Vec::new();
    let summary = engine
        .generate(&request, &mut |event| {
            if matches!(event, LensEvent::Token { .. }) {
                events.push(event);
            }
            ControlFlow::Continue(())
        })
        .unwrap();
    (summary.text, events)
}

#[test]
fn the_engine_traces_steers_and_reads_back() {
    let Some(folder) = model_dir("pythia-70m") else {
        return;
    };
    let engine = PythiaEngine::load(&folder, EngineOptions::default()).unwrap();
    let info = engine.info();
    assert_eq!(info.architecture, "gpt_neox");
    assert_eq!(info.visits.len(), 6);
    assert_eq!(
        (info.num_experts, info.hidden_size, info.max_context),
        (0, 512, 2048)
    );
    assert_eq!(engine.render_chat(&[]).unwrap(), "");

    let prompt = "The capital of France is";
    let (plain, events) = run(&engine, prompt, 8);
    assert_eq!(plain, " the capital of the country, and the");
    assert_eq!(events.len(), 5 + 8);
    for event in &events {
        let LensEvent::Token { visits, next, .. } = event else {
            unreachable!()
        };
        assert_eq!(visits.len(), 6);
        assert_eq!(next.len(), 5);
        for visit in visits {
            assert!(visit.resid_norm > 0.0 && visit.attn_norm > 0.0 && visit.mlp_norm > 0.0);
            assert!(visit.experts.is_empty() && !visit.intervened);
            assert_eq!(visit.lens.len(), 3);
        }
    }
    let LensEvent::Token { phase, .. } = &events[5] else {
        unreachable!()
    };
    assert_eq!(*phase, TokenPhase::Generated);

    // What was traced can be read back, and adds up: resid_pre of the next layer is this layer's
    // resid_pre plus what attention and the MLP added.
    let read = |visit, site| engine.read_activation(visit, site, 4).unwrap();
    let (before, attn, mlp, after) = (
        read(2, Site::ResidPre),
        read(2, Site::AttnOut),
        read(2, Site::MlpOut),
        read(3, Site::ResidPre),
    );
    assert_eq!(before.len(), 512);
    for index in 0..512 {
        let sum = before[index] + attn[index] + mlp[index];
        assert!(
            (sum - after[index]).abs() < 0.05,
            "dim {index}: {sum} vs {}",
            after[index]
        );
    }
    assert!(engine.read_activation(6, Site::ResidPre, 0).is_err());

    // Steering towards a token makes it the answer; removing the intervention restores the original.
    let paris = engine.tokenize(" Paris").unwrap();
    assert_eq!(paris.len(), 1);
    let id = engine
        .add_intervention(Intervention::Steer {
            layer: 5,
            site: Site::ResidPre,
            direction: SteerDirection::Token(paris[0].id),
            scale: 60.0,
            passes: PassFilter::All,
        })
        .unwrap();
    let (steered, events) = run(&engine, prompt, 4);
    assert!(steered.starts_with(" Paris"), "steered text: {steered:?}");
    let LensEvent::Token { visits, .. } = &events[0] else {
        unreachable!()
    };
    assert!(visits[5].intervened && !visits[4].intervened);
    assert!(engine.remove_intervention(id));
    assert_eq!(run(&engine, prompt, 8).0, plain);

    // Removing the MLP of a layer shows as a zero contribution there.
    engine
        .add_intervention(Intervention::ScaleSublayer {
            layer: 1,
            site: Site::MlpOut,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .unwrap();
    let (_, events) = run(&engine, prompt, 1);
    let LensEvent::Token { visits, .. } = &events[0] else {
        unreachable!()
    };
    assert_eq!(visits[1].mlp_norm, 0.0);
    assert!(visits[0].mlp_norm > 0.0);
    engine.clear_interventions();

    // What this model cannot do is refused, not ignored.
    for unsupported in [
        Intervention::LoopPasses { passes: 1 },
        Intervention::AblateExpert {
            layer: 0,
            expert: 0,
            passes: PassFilter::All,
        },
    ] {
        assert!(matches!(
            engine.add_intervention(unsupported),
            Err(EngineError::Unsupported(_))
        ));
    }
    for invalid in [
        Intervention::ScaleDim {
            layer: 6,
            site: Site::ResidPre,
            dim: 0,
            factor: 0.0,
            passes: PassFilter::All,
        },
        Intervention::ScaleDim {
            layer: 0,
            site: Site::ResidPre,
            dim: 512,
            factor: 0.0,
            passes: PassFilter::All,
        },
        Intervention::ScaleSublayer {
            layer: 0,
            site: Site::MlpOut,
            factor: 0.0,
            passes: PassFilter::Only(vec![1]),
        },
        Intervention::Steer {
            layer: 0,
            site: Site::ResidPre,
            direction: SteerDirection::Vector(vec![0.0; 3]),
            scale: 1.0,
            passes: PassFilter::All,
        },
    ] {
        assert!(matches!(
            engine.add_intervention(invalid),
            Err(EngineError::Invalid(_))
        ));
    }
    assert!(engine.interventions().is_empty());

    // The weights are listed in layer order and can be summarised.
    let tensors = engine.tensors();
    assert_eq!(tensors[0].name, "embed_out.weight");
    assert_eq!(tensors[0].shape, vec![50304, 512]);
    assert_eq!(tensors[0].format, "f16");
    let stats = engine
        .tensor_stats("gpt_neox.final_layer_norm.weight")
        .unwrap();
    assert_eq!(stats.count, 512);
    assert!(stats.min.is_finite() && stats.max > stats.min && stats.rms > 0.0);
    assert!(engine.tensor_stats("no.such.tensor").is_err());
    assert_eq!(engine.kernels().len(), 1);
    assert!(engine.set_kernel("expert_matmul", "blocked").is_err());
}

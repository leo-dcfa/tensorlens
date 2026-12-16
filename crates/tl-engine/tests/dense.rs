//! The dense models (Pythia, GPT-2) against Hugging Face transformers (`tests/fixtures/pythia-*`, `gpt2*`,
//! made by `tools/make_dense_oracle.py`), and the engine around them.
//!
//! `gpt2-tiny` is a small GPT-2 with random weights that lives in the fixtures, so the GPT-2 pass is always
//! checked. The others need their checkpoints in `models/` (or `TL_PYTHIA_DIR` for pythia-70m); a missing
//! one is skipped:
//!
//!     cargo test --release -p tl-engine --test dense -- --nocapture

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use serde_json::Value;
use tl_api::{
    AttributeRequest, CaptureRequest, Engine, EngineError, GenerateRequest, HeadRef, Intervention,
    LensEvent, LensOptions, PassFilter, PatchRequest, PatchSite, PathRequest, Sampling, Site,
    SteerDirection, TokenPhase,
};
use tl_engine::dense::changes::{self, Sizes};
use tl_engine::{DenseEngine, DenseModel, EngineOptions, TokenizerFile};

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
        // The tiny GPT-2 is its own fixture.
        ("gpt2-tiny", _) => workspace_root().join("tests/fixtures").join(name),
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

/// The ten strongest logits the reference recorded for one position: the same top token, and the largest
/// difference in value.
fn logit_gap(row: &[f32], top: &Value, what: &str) -> f32 {
    let best = (0..row.len())
        .max_by(|a, b| row[*a].total_cmp(&row[*b]))
        .unwrap();
    assert_eq!(best as u64, top["ids"][0].as_u64().unwrap(), "{what}");
    top["ids"]
        .as_array()
        .unwrap()
        .iter()
        .zip(top["logits"].as_array().unwrap())
        .map(|(id, logit)| {
            (row[id.as_u64().unwrap() as usize] - logit.as_f64().unwrap() as f32).abs()
        })
        .fold(0.0, f32::max)
}

/// Every site of every layer, every head's attention weights, the final state, the logits, a greedy
/// continuation and a head ablation, against the reference.
fn check_against_reference(name: &str) {
    let Some(folder) = model_dir(name) else {
        return;
    };
    let fixtures = workspace_root().join("tests/fixtures").join(name);
    let Ok(index) = std::fs::read_to_string(fixtures.join("index.json")) else {
        eprintln!("skipping {name}: no reference in {}", fixtures.display());
        return;
    };
    let index: Value = serde_json::from_str(&index).unwrap();
    let model = DenseModel::load(&folder).expect("the model loads");
    let width = model.hidden_size();
    let vocabulary = model.vocabulary();
    let layers = model.spec.layers;
    let heads = model.spec.heads;
    assert_eq!(index["layers"].as_u64().unwrap() as usize, layers);
    assert_eq!(index["heads"].as_u64().unwrap() as usize, heads);
    let ablated_layer = index["ablated_head"]["layer"].as_u64().unwrap() as u16;
    let ablated_head = index["ablated_head"]["head"].as_u64().unwrap() as u16;
    // Both sides compute in f32 from the same f16 weights, so they should agree to rounding.
    const TOLERANCE: f64 = 5e-3;
    for (prompt, entry) in index["prompts"].as_object().unwrap() {
        let ids: Vec<u32> = entry["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect();
        if let Some(text) = entry["text"].as_str() {
            let tokenizer = TokenizerFile::load(&folder).expect("the tokenizer loads");
            assert_eq!(
                tokenizer.encode(text).unwrap(),
                ids,
                "{name}/{prompt}: the tokenizer disagrees"
            );
        }
        let rows = ids.len();
        let mut state = model.new_state();
        let forward = model.forward_with(&ids, &mut state, &[], true).unwrap();
        let output = forward.output;
        assert_eq!(output.visits.len(), layers);

        // Every head's attention weights: `[layers, heads, T, T]` in the reference, and for each position
        // in turn, for each head, one weight per visible position here.
        let (shape, reference) = read_npy(&fixtures.join(format!("{prompt}.pattern.npy")));
        assert_eq!(shape, vec![layers, heads, rows, rows]);
        let mut pattern_gap = 0.0f32;
        for (layer, record) in forward.attention.iter().enumerate() {
            assert_eq!(record.weights.len(), heads * rows * (rows + 1) / 2);
            assert_eq!(record.mix.len(), rows * width);
            let mut ours = record.weights.iter();
            for query in 0..rows {
                for head in 0..heads {
                    for source in 0..=query {
                        let expected =
                            reference[((layer * heads + head) * rows + query) * rows + source];
                        pattern_gap = pattern_gap.max((ours.next().unwrap() - expected).abs());
                    }
                }
            }
        }
        // Pythia's streams are large (logits near a thousand), so a last-bit difference in a score moves a
        // weight in the third decimal; GPT-2's are small and the weights agree to rounding.
        let pattern_tolerance = if name.starts_with("pythia") {
            2e-2
        } else {
            1e-4
        };
        assert!(
            pattern_gap < pattern_tolerance,
            "{name}/{prompt}: an attention weight is off by {pattern_gap}"
        );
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
        let mut logit_gap_worst = 0.0f32;
        for (position, top) in entry["top"].as_array().unwrap().iter().enumerate() {
            let row = &output.logits[position * vocabulary..(position + 1) * vocabulary];
            let what = format!("{name}/{prompt}: top token at position {position}");
            logit_gap_worst = logit_gap_worst.max(logit_gap(row, top, &what));
        }
        assert!(
            logit_gap_worst < 2e-2,
            "{name}/{prompt}: a logit is off by {logit_gap_worst}"
        );

        // One head switched off (the reference zeroes its output before the output projection).
        let active = [tl_api::ActiveIntervention {
            id: 1,
            intervention: Intervention::ScaleHead {
                layer: ablated_layer,
                head: ablated_head,
                factor: 0.0,
                passes: PassFilter::All,
            },
        }];
        let sizes = Sizes {
            layers,
            width,
            head_size: model.spec.head_size(),
        };
        let compiled = changes::compile(
            &active,
            sizes,
            &|id| model.unembedding_row(id),
            &|_, _| unreachable!(),
        )
        .unwrap();
        let ablated = model
            .forward(&ids, &mut model.new_state(), &compiled, false)
            .unwrap();
        let last = &ablated.logits[(rows - 1) * vocabulary..];
        let ablation_gap = logit_gap(
            last,
            &entry["ablated_top"],
            &format!("{name}/{prompt}: top token with a head ablated"),
        );
        assert!(
            ablation_gap < 2e-2,
            "{name}/{prompt}: a logit with a head ablated is off by {ablation_gap}"
        );
        // The ablation changed something: these are not the unablated logits again.
        let moved = last
            .iter()
            .zip(&output.logits[(rows - 1) * vocabulary..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved > 1e-3,
            "{name}/{prompt}: ablating a head changed nothing"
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
            "{name}/{prompt}: {rows} tokens; worst relative error resid {:.1e} attn {:.1e} mlp {:.1e} final {:.1e}; worst attention weight gap {pattern_gap:.1e}; worst logit gap {logit_gap_worst:.1e} (head ablated {ablation_gap:.1e}, which moved a logit by {moved:.2}); greedy {} tokens equal",
            worst[0], worst[1], worst[2], worst[3], expected.len()
        );
    }
}

#[test]
fn a_tiny_gpt2_matches_transformers() {
    check_against_reference("gpt2-tiny");
}

#[test]
fn gpt2_matches_transformers() {
    check_against_reference("gpt2");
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
    let model = DenseModel::load(&folder).unwrap();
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
    let too_long = vec![510u32; model.spec.max_context + 1];
    assert!(model.forward(&too_long[..1], &mut full, &[], false).is_ok());
    assert!(model
        .forward(&too_long, &mut model.new_state(), &[], false)
        .is_err());
}

/// Run one request and collect its token events.
fn run(engine: &DenseEngine, prompt: &str, max_new_tokens: u32) -> (String, Vec<LensEvent>) {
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
            write_lens_top_k: 4,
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
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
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
            // The write lens: four tokens for each sublayer, the one that stands out most first.
            for written in [&visit.attn_writes, &visit.mlp_writes] {
                assert_eq!(written.len(), 4);
                assert!(written
                    .iter()
                    .all(|token| token.logit > 0.0 && token.standout > 0.0));
                assert!(written
                    .windows(2)
                    .all(|pair| pair[0].logit >= pair[1].logit));
            }
        }
    }
    assert!(info.features.iter().any(|feature| feature == "writes"));
    // A token reads the same whether it came in with the prompt (many positions at once) or was
    // generated (one at a time on the cache).
    let (_, reread) = run(&engine, &format!("{prompt}{plain}"), 1);
    for position in [5, 9, 12] {
        let (LensEvent::Token { visits: once, .. }, LensEvent::Token { visits: again, .. }) =
            (&events[position], &reread[position])
        else {
            unreachable!()
        };
        for (once, again) in once.iter().zip(again) {
            for (once, again) in [
                (&once.attn_writes, &again.attn_writes),
                (&once.mlp_writes, &again.mlp_writes),
            ] {
                assert_eq!(once[0].token, again[0].token, "position {position}");
                assert!((once[0].logit - again[0].logit).abs() < 2e-2 * once[0].logit);
            }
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
    // An MLP that wrote nothing reads as nothing, not as the absence of what it usually writes.
    assert!(visits[1].mlp_writes.is_empty());
    assert_eq!(visits[1].attn_writes.len(), 4);
    assert_eq!(visits[0].mlp_writes.len(), 4);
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

/// The token ids of `text`.
fn ids_of(engine: &DenseEngine, text: &str) -> Vec<u32> {
    engine
        .tokenize(text)
        .unwrap()
        .into_iter()
        .map(|token| token.id)
        .collect()
}

#[test]
fn attention_and_logits_of_a_request_can_be_read_back() {
    let Some(folder) = model_dir("pythia-70m") else {
        return;
    };
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    assert!(engine.read_attention(0, None).is_err(), "nothing has run");
    assert!(engine.read_logits(0, &[1]).is_err(), "nothing has run");
    let info = engine.info();
    for feature in ["attention", "heads", "patch", "logits"] {
        assert!(info.features.iter().any(|name| name == feature));
    }
    let prompt = "The capital of France is";
    let (_, events) = run(&engine, prompt, 3);
    let positions = 5 + 3;
    let heads = info.attention_heads as usize;

    // The whole pattern of a layer: every row is a distribution over the positions it can see.
    let pattern = engine.read_attention(2, None).unwrap();
    assert_eq!(
        (
            pattern.heads as usize,
            pattern.first_query,
            pattern.queries,
            pattern.sources
        ),
        (heads, 0, positions as u32, positions as u32)
    );
    assert_eq!(pattern.weights.len(), heads * positions * positions);
    for head in 0..heads {
        for query in 0..positions {
            let row = &pattern.weights[(head * positions + query) * positions..][..positions];
            let sum: f32 = row.iter().sum();
            assert!(
                (sum - 1.0).abs() < 2e-3,
                "head {head} query {query} sums to {sum}"
            );
            assert!(row[query + 1..].iter().all(|weight| *weight == 0.0));
        }
    }
    // The first token can only read itself.
    assert!((pattern.weights[0] - 1.0).abs() < 1e-3);
    // One position is the same row of the whole pattern.
    let one = engine.read_attention(2, Some(6)).unwrap();
    assert_eq!((one.first_query, one.queries, one.sources), (6, 1, 7));
    for head in 0..heads {
        assert_eq!(
            &one.weights[head * 7..][..7],
            &pattern.weights[(head * positions + 6) * positions..][..7]
        );
    }
    assert!(engine.read_attention(6, None).is_err());
    assert!(engine.read_attention(0, Some(positions as u32)).is_err());

    // The logits read back are the ones the request reported: the top candidate's probability follows
    // from them.
    let LensEvent::Token { next, .. } = &events[4] else {
        unreachable!()
    };
    let top: Vec<u32> = next.iter().map(|candidate| candidate.token.id).collect();
    let logits = engine.read_logits(4, &top).unwrap();
    assert!(
        logits.windows(2).all(|pair| pair[0] >= pair[1]),
        "{logits:?}"
    );
    let ratio = (logits[0] - logits[1]).exp();
    assert!((ratio - next[0].prob / next[1].prob).abs() < 1e-2 * ratio);
    assert!(engine.read_logits(positions as u32, &top).is_err());
    assert!(engine.read_logits(0, &[info.vocab_size]).is_err());
}

#[test]
fn a_head_can_be_ablated_and_an_activation_patched() {
    let Some(folder) = model_dir("pythia-70m") else {
        return;
    };
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    let france = ids_of(&engine, "The capital of France is");
    let italy = ids_of(&engine, "The capital of Italy is");
    assert_eq!(france.len(), italy.len());
    let last = france.len() as u32 - 1;
    let watched: Vec<u32> = [" Paris", " Rome", " the"]
        .iter()
        .map(|text| ids_of(&engine, text)[0])
        .collect();
    let logits_of = |prompt: &str| {
        run(&engine, prompt, 1);
        engine.read_logits(last, &watched).unwrap()
    };
    let plain = logits_of("The capital of Italy is");

    // Ablating a head changes the answer's logits, shows as an intervention at that layer, and goes away.
    let id = engine
        .add_intervention(Intervention::ScaleHead {
            layer: 3,
            head: 1,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .unwrap();
    let (_, events) = run(&engine, "The capital of Italy is", 1);
    let LensEvent::Token { visits, .. } = &events[0] else {
        unreachable!()
    };
    assert!(visits[3].intervened && !visits[2].intervened);
    let ablated = engine.read_logits(last, &watched).unwrap();
    assert!(ablated
        .iter()
        .zip(&plain)
        .any(|(a, b)| (a - b).abs() > 1e-2));
    assert!(engine.remove_intervention(id));
    assert_eq!(logits_of("The capital of Italy is"), plain);

    // Patching the stream entering a layer, at every position, with the other prompt's stream makes the
    // rest of the model compute the other prompt: the logits become the other prompt's. Activations are
    // read back as f16, so "become" is to about three digits.
    let source = logits_of("The capital of France is");
    let stream: Vec<Vec<f32>> = (0..=last)
        .map(|position| engine.read_activation(2, Site::ResidPre, position).unwrap())
        .collect();
    for (position, values) in stream.iter().enumerate() {
        engine
            .add_intervention(Intervention::Patch {
                layer: 2,
                site: Site::ResidPre,
                position: position as u32,
                values: values.clone(),
                passes: PassFilter::All,
            })
            .unwrap();
    }
    let (_, events) = run(&engine, "The capital of Italy is", 1);
    let patched = engine.read_logits(last, &watched).unwrap();
    for (a, b) in patched.iter().zip(&source) {
        assert!(
            (a - b).abs() < 2e-3 * b.abs().max(1.0),
            "{patched:?} vs {source:?}"
        );
    }
    let LensEvent::Token { visits, .. } = &events[0] else {
        unreachable!()
    };
    assert!(visits[2].intervened && !visits[1].intervened && !visits[3].intervened);
    engine.clear_interventions();

    // A patch at one position marks that position only.
    engine
        .add_intervention(Intervention::Patch {
            layer: 1,
            site: Site::MlpOut,
            position: 2,
            values: vec![0.0; 512],
            passes: PassFilter::All,
        })
        .unwrap();
    let (_, events) = run(&engine, "The capital of Italy is", 1);
    for (position, event) in events.iter().enumerate() {
        let LensEvent::Token { visits, .. } = event else {
            unreachable!()
        };
        assert_eq!(visits[1].intervened, position == 2);
        if position == 2 {
            assert_eq!(visits[1].mlp_norm, 0.0);
        }
    }
    engine.clear_interventions();

    // What cannot be applied is refused.
    for invalid in [
        Intervention::ScaleHead {
            layer: 0,
            head: 8,
            factor: 0.0,
            passes: PassFilter::All,
        },
        Intervention::ScaleHead {
            layer: 6,
            head: 0,
            factor: 0.0,
            passes: PassFilter::All,
        },
        Intervention::Patch {
            layer: 0,
            site: Site::ResidPre,
            position: 0,
            values: vec![0.0; 3],
            passes: PassFilter::All,
        },
        Intervention::Patch {
            layer: 0,
            site: Site::ResidPre,
            position: 2048,
            values: vec![0.0; 512],
            passes: PassFilter::All,
        },
    ] {
        assert!(matches!(
            engine.add_intervention(invalid),
            Err(EngineError::Invalid(_))
        ));
    }
}

#[test]
fn a_patching_sweep_agrees_with_patching_by_hand() {
    let Some(folder) = model_dir("pythia-70m") else {
        return;
    };
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    let source = ids_of(&engine, "The capital of France is");
    let target = ids_of(&engine, "The capital of Italy is");
    let paris = ids_of(&engine, " Paris")[0];
    let rome = ids_of(&engine, " Rome")[0];
    let (layers, heads, positions) = (6usize, 8usize, source.len());
    let last = positions as u32 - 1;
    let request = PatchRequest {
        source: source.clone(),
        target: target.clone(),
        answer: paris,
        wrong: Some(rome),
        sites: vec![
            PatchSite::ResidPre,
            PatchSite::AttnOut,
            PatchSite::MlpOut,
            PatchSite::Head,
        ],
    };
    let result = engine.patch(&request).unwrap();
    let metric_of = |prompt: &str| {
        run(&engine, prompt, 1);
        let logits = engine.read_logits(last, &[paris, rome]).unwrap();
        logits[0] - logits[1]
    };
    // The two baselines are the plain runs' own logit differences, and the source prefers its answer more.
    let (source_metric, target_metric) = (
        metric_of("The capital of France is"),
        metric_of("The capital of Italy is"),
    );
    assert!((result.source_metric - source_metric).abs() < 1e-3);
    assert!((result.target_metric - target_metric).abs() < 1e-3);
    assert!(result.source_metric > result.target_metric + 1.0);
    assert_eq!(result.grids.len(), 4);
    for (grid, columns) in result
        .grids
        .iter()
        .zip([positions, positions, positions, heads])
    {
        assert_eq!(
            (grid.rows as usize, grid.columns as usize),
            (layers, columns)
        );
        assert_eq!(grid.values.len(), layers * columns);
        assert!(grid.values.iter().all(|value| value.is_finite()));
    }
    let cell = |grid: usize, layer: usize, column: usize| {
        let grid = &result.grids[grid];
        grid.values[layer * grid.columns as usize + column]
    };
    // The two prompts share their first three tokens, so nothing before the country differs: patching
    // there changes nothing.
    for site in 0..3 {
        for layer in 0..layers {
            for position in 0..3 {
                assert!((cell(site, layer, position) - target_metric).abs() < 1e-3);
            }
        }
    }
    // Patching the stream at the country's position in the first layer swaps the country: the source's
    // answer comes back in full. At the last position in the last layer, almost in full (the last layer
    // still attends to the target's country).
    assert!((cell(0, 0, 3) - source_metric).abs() < 1e-3);
    assert!(cell(0, layers - 1, positions - 1) > target_metric + 1.0);

    // Each kind of cell, redone by hand through the engine's own interventions: read the source run's
    // activation, patch it into a target run, read the logits. (Read-back is f16, hence the tolerance.)
    for (grid, site, layer, position) in [
        (0, Site::ResidPre, 3usize, 3u32),
        (1, Site::AttnOut, 4, 4),
        (2, Site::MlpOut, 2, 3),
    ] {
        run(&engine, "The capital of France is", 1);
        let values = engine
            .read_activation(layer as u16, site, position)
            .unwrap();
        engine
            .add_intervention(Intervention::Patch {
                layer: layer as u16,
                site,
                position,
                values,
                passes: PassFilter::All,
            })
            .unwrap();
        let by_hand = metric_of("The capital of Italy is");
        engine.clear_interventions();
        let swept = cell(grid, layer, position as usize);
        assert!(
            (by_hand - swept).abs() < 2e-2,
            "{site:?} layer {layer} position {position}: by hand {by_hand}, swept {swept}"
        );
    }

    // A sweep of a prompt against itself leaves every cell at the baseline.
    let same = engine
        .patch(&PatchRequest {
            source: target.clone(),
            ..request.clone()
        })
        .unwrap();
    assert!((same.source_metric - same.target_metric).abs() < 1e-6);
    for grid in &same.grids {
        for value in &grid.values {
            assert!(
                (value - same.target_metric).abs() < 1e-3,
                "{:?}: {value}",
                grid.site
            );
        }
    }

    // Active interventions apply to every run of a sweep: with the last layer's attention removed the
    // baselines move, and a self-sweep is still flat.
    engine
        .add_intervention(Intervention::ScaleSublayer {
            layer: 5,
            site: Site::AttnOut,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .unwrap();
    let changed = engine.patch(&request).unwrap();
    assert!((changed.target_metric - result.target_metric).abs() > 1e-2);
    let by_hand = metric_of("The capital of Italy is");
    assert!((changed.target_metric - by_hand).abs() < 1e-3);
    engine.clear_interventions();

    // The sweep left the last request alone and refuses what it cannot run.
    assert!(engine.read_logits(last, &[paris]).is_ok());
    let refuse = |request: PatchRequest| {
        assert!(matches!(
            engine.patch(&request),
            Err(EngineError::Invalid(_))
        ));
    };
    refuse(PatchRequest {
        target: target[..4].to_vec(),
        ..request.clone()
    });
    refuse(PatchRequest {
        sites: Vec::new(),
        ..request.clone()
    });
    refuse(PatchRequest {
        answer: 1 << 30,
        ..request.clone()
    });
    refuse(PatchRequest {
        source: vec![1; 300],
        target: vec![1; 300],
        ..request.clone()
    });
}

/// The parts of an attribution add up to the logit difference the model itself computes, and a layer's
/// heads (with the projection's bias) add up to its attention.
fn check_attribution(name: &str) {
    let Some(folder) = model_dir(name) else {
        return;
    };
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    let prompt = "The capital of France is";
    let tokens = ids_of(&engine, prompt);
    let paris = ids_of(&engine, " Paris")[0];
    let rome = ids_of(&engine, " Rome")[0];
    let last = tokens.len() as u32 - 1;
    let request = AttributeRequest {
        tokens: tokens.clone(),
        position: None,
        answer: paris,
        wrong: Some(rome),
    };
    let result = engine.attribute(&request).unwrap();
    run(&engine, prompt, 1);
    let logits = engine.read_logits(last, &[paris, rome]).unwrap();
    let (layers, heads) = (result.layers as usize, result.heads as usize);
    assert_eq!(result.position, last);
    assert_eq!((result.attn.len(), result.mlp.len()), (layers, layers));
    assert_eq!(result.head.len(), layers * heads);
    // A sum of dozens of terms of mixed sign, each up to a few hundred: allow for the rounding.
    let size = result
        .attn
        .iter()
        .chain(&result.mlp)
        .fold(result.embed.abs(), |most, value| most.max(value.abs()));
    let slack = 1e-4 * size.max(1.0) * layers as f32;
    assert!(
        (result.total - (logits[0] - logits[1])).abs() < slack,
        "{name}: total {} but the model says {}",
        result.total,
        logits[0] - logits[1]
    );
    assert!(
        result.other.abs() < slack,
        "{name}: unexplained {}",
        result.other
    );
    for layer in 0..layers {
        let by_head: f32 = result.head[layer * heads..][..heads].iter().sum();
        assert!(
            (by_head + result.attn_bias[layer] - result.attn[layer]).abs() < slack,
            "{name}: layer {layer} heads {by_head} + bias {} is not attention {}",
            result.attn_bias[layer],
            result.attn[layer]
        );
    }
    // A single logit, at an earlier position.
    let one = engine
        .attribute(&AttributeRequest {
            tokens: tokens.clone(),
            position: Some(1),
            answer: paris,
            wrong: None,
        })
        .unwrap();
    let alone = engine.read_logits(1, &[paris]).unwrap()[0];
    assert!((one.total - alone).abs() < slack.max(1e-3 * alone.abs()));
    // A head that is switched off pushes nothing.
    let id = engine
        .add_intervention(Intervention::ScaleHead {
            layer: layers as u16 - 1,
            head: 0,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .unwrap();
    let ablated = engine.attribute(&request).unwrap();
    assert_eq!(ablated.head[(layers - 1) * heads], 0.0);
    assert!(engine.remove_intervention(id));
    // With a layer's attention scaled, its heads are still shares of what attention adds.
    for factor in [0.0, 0.5] {
        let id = engine
            .add_intervention(Intervention::ScaleSublayer {
                layer: 1,
                site: Site::AttnOut,
                factor,
                passes: PassFilter::All,
            })
            .unwrap();
        let scaled = engine.attribute(&request).unwrap();
        let by_head: f32 = scaled.head[heads..][..heads].iter().sum();
        assert!(
            (by_head + scaled.attn_bias[1] - scaled.attn[1]).abs() < slack,
            "{name}: attention scaled by {factor}: heads {by_head} + bias {} is not attention {}",
            scaled.attn_bias[1],
            scaled.attn[1]
        );
        assert!(engine.remove_intervention(id));
    }
    // A factor that overflows is refused, not answered with a number that is not one.
    let id = engine
        .add_intervention(Intervention::ScaleSublayer {
            layer: 0,
            site: Site::MlpOut,
            factor: 3e38,
            passes: PassFilter::All,
        })
        .unwrap();
    assert!(matches!(
        engine.attribute(&request),
        Err(EngineError::Invalid(_))
    ));
    let sweep = PatchRequest {
        source: tokens.clone(),
        target: tokens.clone(),
        answer: paris,
        wrong: Some(rome),
        sites: vec![PatchSite::Head],
    };
    assert!(matches!(engine.patch(&sweep), Err(EngineError::Invalid(_))));
    assert!(engine.remove_intervention(id));
    // A site or a layer named twice is refused.
    assert!(matches!(
        engine.patch(&PatchRequest {
            sites: vec![PatchSite::Head, PatchSite::Head],
            ..sweep
        }),
        Err(EngineError::Invalid(_))
    ));
    assert!(matches!(
        engine.capture(&CaptureRequest {
            prompts: vec![tokens.clone()],
            site: Site::ResidPre,
            layers: vec![0, 0],
        }),
        Err(EngineError::Invalid(_))
    ));
    // Bad requests are refused.
    for bad in [
        AttributeRequest {
            tokens: Vec::new(),
            ..request.clone()
        },
        AttributeRequest {
            position: Some(last + 1),
            ..request.clone()
        },
        AttributeRequest {
            answer: u32::MAX,
            ..request.clone()
        },
    ] {
        assert!(matches!(
            engine.attribute(&bad),
            Err(EngineError::Invalid(_))
        ));
    }
    eprintln!(
        "{name}: logit diff {:.3} = embed {:.3} + attention {:.3} + MLPs {:.3} + constant {:.3}",
        result.total,
        result.embed,
        result.attn.iter().sum::<f32>(),
        result.mlp.iter().sum::<f32>(),
        result.constant
    );
}

#[test]
fn an_attribution_adds_up_to_the_logit() {
    check_attribution("pythia-70m");
    check_attribution("gpt2");
}

#[test]
fn a_capture_keeps_each_prompts_last_activation() {
    let Some(folder) = model_dir("pythia-70m") else {
        return;
    };
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    let prompts = [
        "I loved it. Overall, the movie was",
        "I hated it. Overall, the movie was",
        "The capital of France is",
    ];
    let request = CaptureRequest {
        prompts: prompts
            .iter()
            .map(|prompt| ids_of(&engine, prompt))
            .collect(),
        site: Site::ResidPre,
        layers: Vec::new(),
    };
    let capture = engine.capture(&request).unwrap();
    let (layers, width) = (6usize, capture.width as usize);
    assert_eq!(capture.layers, (0..layers as u16).collect::<Vec<_>>());
    assert_eq!(capture.values.len(), prompts.len() * layers * width);
    let row = |capture: &tl_api::Capture, prompt: usize, layer: usize| {
        capture.values[(prompt * capture.layers.len() + layer) * width..][..width].to_vec()
    };
    // Two prompts that end with the same token enter the first layer the same, and then differ.
    assert_eq!(row(&capture, 0, 0), row(&capture, 1, 0));
    assert_ne!(row(&capture, 0, 3), row(&capture, 1, 3));
    // Each row is what a single request reads back at that prompt's last position (stored as f16).
    for (index, prompt) in prompts.iter().enumerate() {
        run(&engine, prompt, 1);
        let last = request.prompts[index].len() as u32 - 1;
        for layer in [0usize, 2, 5] {
            let single = engine
                .read_activation(layer as u16, Site::ResidPre, last)
                .unwrap();
            let size = single
                .iter()
                .fold(0.0f32, |most, value| most.max(value.abs()));
            for (got, want) in row(&capture, index, layer).iter().zip(&single) {
                assert!(
                    (got - want).abs() <= 2e-3 * size.max(1.0),
                    "{prompt} layer {layer}"
                );
            }
        }
    }
    // Chosen layers of another site, in the order asked.
    let some = engine
        .capture(&CaptureRequest {
            site: Site::MlpOut,
            layers: vec![4, 1],
            ..request.clone()
        })
        .unwrap();
    assert_eq!(some.layers, vec![4, 1]);
    assert_eq!(some.values.len(), prompts.len() * 2 * width);
    run(&engine, prompts[2], 1);
    let single = engine
        .read_activation(1, Site::MlpOut, request.prompts[2].len() as u32 - 1)
        .unwrap();
    let size = single
        .iter()
        .fold(0.0f32, |most, value| most.max(value.abs()));
    for (got, want) in row(&some, 2, 1).iter().zip(&single) {
        assert!((got - want).abs() <= 2e-3 * size.max(1.0));
    }
    for bad in [
        CaptureRequest {
            prompts: Vec::new(),
            ..request.clone()
        },
        CaptureRequest {
            prompts: vec![Vec::new()],
            ..request.clone()
        },
        CaptureRequest {
            layers: vec![6],
            ..request.clone()
        },
    ] {
        assert!(matches!(engine.capture(&bad), Err(EngineError::Invalid(_))));
    }
}

/// The estimate's change of the metric per cell is `(source - target) . gradient`. Measure the same slope
/// by patching the target a little way towards the source and a little way from it.
fn check_patch_estimate(name: &str, ablate: Option<(u16, u16)>) {
    let Some(folder) = model_dir(name) else {
        return;
    };
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    if let Some((layer, head)) = ablate {
        engine
            .add_intervention(Intervention::ScaleHead {
                layer,
                head,
                factor: 0.0,
                passes: PassFilter::All,
            })
            .unwrap();
        engine
            .add_intervention(Intervention::ScaleSublayer {
                layer,
                site: Site::MlpOut,
                factor: 0.5,
                passes: PassFilter::All,
            })
            .unwrap();
    }
    let (source_text, target_text) = ("The capital of France is", "The capital of Italy is");
    let source = ids_of(&engine, source_text);
    let target = ids_of(&engine, target_text);
    let paris = ids_of(&engine, " Paris")[0];
    let rome = ids_of(&engine, " Rome")[0];
    let positions = source.len();
    let last = positions as u32 - 1;
    let request = PatchRequest {
        source,
        target,
        answer: paris,
        wrong: Some(rome),
        sites: vec![
            PatchSite::ResidPre,
            PatchSite::AttnOut,
            PatchSite::MlpOut,
            PatchSite::Head,
        ],
    };
    let estimate = engine.patch_estimate(&request).unwrap();
    let exact = engine.patch(&request).unwrap();
    assert_eq!(estimate.source_metric, exact.source_metric);
    assert_eq!(estimate.target_metric, exact.target_metric);
    let layers = estimate.grids[0].rows as usize;
    let heads = estimate.grids[3].columns as usize;
    let base = estimate.target_metric;

    let metric_of = |prompt: &str| {
        run(&engine, prompt, 1);
        let logits = engine.read_logits(last, &[paris, rome]).unwrap();
        logits[0] - logits[1]
    };
    let step = 0.05f32;
    let mut largest = 0.0f32;
    let mut worst = 0.0f32;
    for (grid, site) in estimate
        .grids
        .iter()
        .zip([Site::ResidPre, Site::AttnOut, Site::MlpOut])
    {
        // Every layer of a small model, every other one of a larger.
        for layer in (0..layers).step_by(layers.div_ceil(6)) {
            // The token that differs and the token that is read.
            for position in [3usize, positions - 1] {
                let read = |prompt: &str| {
                    run(&engine, prompt, 1);
                    engine
                        .read_activation(layer as u16, site, position as u32)
                        .unwrap()
                };
                let (from, to) = (read(source_text), read(target_text));
                let patched = |amount: f32| {
                    let id = engine
                        .add_intervention(Intervention::Patch {
                            layer: layer as u16,
                            site,
                            position: position as u32,
                            values: from
                                .iter()
                                .zip(&to)
                                .map(|(s, t)| t + amount * (s - t))
                                .collect(),
                            passes: PassFilter::All,
                        })
                        .unwrap();
                    let metric = metric_of(target_text);
                    assert!(engine.remove_intervention(id));
                    metric
                };
                let slope = (patched(step) - patched(-step)) / (2.0 * step);
                let said = grid.values[layer * positions + position] - base;
                largest = largest.max(slope.abs());
                worst = worst.max((slope - said).abs());
                assert!(
                    (slope - said).abs() <= 0.03 * slope.abs().max(said.abs()) + 0.02,
                    "{name} {site:?} layer {layer} position {position}: measured {slope}, estimated {said}"
                );
            }
        }
    }
    assert!(largest > 0.5, "{name}: nothing moved the metric");
    println!("{name}: largest slope {largest}, worst gap {worst}");

    // What the heads of a layer are estimated to move adds up to what its attention is, position by
    // position: the output projection is linear and its bias is the same in both runs.
    for layer in 0..layers {
        let by_head: f32 = (0..heads)
            .map(|head| estimate.grids[3].values[layer * heads + head] - base)
            .sum();
        let by_position: f32 = (0..positions)
            .map(|position| estimate.grids[1].values[layer * positions + position] - base)
            .sum();
        assert!(
            (by_head - by_position).abs() <= 2e-3 * by_position.abs().max(1.0),
            "{name} layer {layer}: heads {by_head}, attention {by_position}"
        );
    }

    // Where the exact sweep finds a large effect, the estimate has the same sign: check the largest cell
    // of what attention and the MLP wrote.
    for index in [1usize, 2] {
        let (cell, moved) = exact.grids[index]
            .values
            .iter()
            .map(|value| value - base)
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let said = estimate.grids[index].values[cell] - base;
        assert!(
            moved * said > 0.0,
            "{name} grid {index}: the exact sweep moved {moved}, the estimate says {said}"
        );
    }
}

#[test]
fn an_attribution_patching_estimate_is_the_metrics_slope() {
    check_patch_estimate("pythia-70m", None);
    check_patch_estimate("pythia-70m", Some((2, 3)));
    check_patch_estimate("gpt2", Some((5, 1)));
}

/// The published GPT-2 small residual-stream autoencoder of layer 8, when it is on this machine.
#[test]
fn a_dictionary_reads_features_and_changes_them() {
    let Some(folder) = model_dir("gpt2") else {
        return;
    };
    let name = "gpt2-res-jb-8";
    if !folder.join("sae").join(name).join("cfg.json").is_file() {
        eprintln!("skipping: no dictionary {name}");
        return;
    }
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    let info = engine.info();
    let listed = info.dictionaries.iter().find(|d| d.name == name).unwrap();
    assert_eq!(
        (listed.layer, listed.site, listed.features),
        (8, Site::ResidPre, 24576)
    );

    let prompt = "The Eiffel Tower is in Paris, the capital of France. The judge ruled that the";
    let positions = ids_of(&engine, prompt).len() as u32;
    run(&engine, prompt, 1);
    // After the first token (the dictionary never saw a text without a start token) the dictionary
    // rebuilds most of each activation from a small share of its features.
    let mut explained = 0.0f32;
    let mut active = 0u32;
    for position in 1..positions {
        let reading = engine.read_features(name, position, 5).unwrap();
        assert!(reading.hits.len() <= 5 && reading.active >= reading.hits.len() as u32);
        assert!(reading
            .hits
            .windows(2)
            .all(|pair| pair[0].activation >= pair[1].activation));
        explained += reading.explained;
        active += reading.active;
    }
    let count = (positions - 1) as f32;
    println!(
        "rebuilds {:.3} of the activation with {:.1} features on average",
        explained / count,
        active as f32 / count
    );
    assert!(explained / count > 0.85, "rebuilt {}", explained / count);
    assert!((active as f32 / count) < 200.0);

    // Removing a feature takes it out of the stream: read again, it is (almost) gone, and the rest stays.
    let last = positions - 1;
    let before = engine.read_features(name, last, 3).unwrap();
    let (first, second) = (&before.hits[0], &before.hits[2]);
    let id = engine
        .add_intervention(Intervention::ScaleFeature {
            dictionary: name.to_string(),
            feature: first.feature,
            factor: 0.0,
        })
        .unwrap();
    run(&engine, prompt, 1);
    let after = engine.read_features(name, last, 24576).unwrap();
    let now = |feature: u32| {
        after
            .hits
            .iter()
            .find(|hit| hit.feature == feature)
            .map_or(0.0, |hit| hit.activation)
    };
    assert!(
        now(first.feature) < 0.25 * first.activation,
        "{} of {}",
        now(first.feature),
        first.activation
    );
    // Features overlap (their directions are not at right angles), so the others move too, but not all
    // of them go.
    let kept = before.hits[1..]
        .iter()
        .filter(|hit| now(hit.feature) > 0.6 * hit.activation)
        .count();
    assert!(kept >= 1, "removing one feature removed the others as well");
    assert!(engine.remove_intervention(id));

    // Steering along a feature's decoder direction raises it.
    let id = engine
        .add_intervention(Intervention::SteerFeature {
            dictionary: name.to_string(),
            feature: second.feature,
            scale: 20.0,
        })
        .unwrap();
    run(&engine, prompt, 1);
    let steered = engine.read_features(name, last, 1).unwrap();
    assert_eq!(steered.hits[0].feature, second.feature);
    assert!(steered.hits[0].activation > second.activation + 10.0);
    assert!(engine.remove_intervention(id));

    // A feature's detail: the tokens it pushes, and corpus texts it fires on.
    let detail = engine.feature(name, first.feature, 4).unwrap();
    assert_eq!(detail.promotes.len(), 4);
    assert!(detail.promotes[0].1 >= detail.promotes[3].1);
    assert!(detail.suppresses[0].1 <= detail.suppresses[3].1);
    assert!(detail.corpus > 100);
    for example in &detail.examples {
        assert_eq!(example.tokens.len(), example.activations.len());
        assert!(example.activations.iter().any(|value| *value > 0.0));
    }
    // What cannot be: an unknown dictionary, a feature past the end, and an estimate through a scaled
    // feature.
    assert!(matches!(
        engine.read_features("nope", 1, 5),
        Err(EngineError::Invalid(_))
    ));
    assert!(matches!(
        engine.feature(name, 24576, 4),
        Err(EngineError::Invalid(_))
    ));
    assert!(engine
        .add_intervention(Intervention::ScaleFeature {
            dictionary: name.to_string(),
            feature: 24576,
            factor: 0.0,
        })
        .is_err());
}

#[test]
fn path_patching_follows_one_path() {
    let Some(folder) = model_dir("pythia-70m") else {
        return;
    };
    let engine = DenseEngine::load(&folder, EngineOptions::default()).unwrap();
    let source = ids_of(&engine, "The capital of France is");
    let target = ids_of(&engine, "The capital of Italy is");
    let paris = ids_of(&engine, " Paris")[0];
    let rome = ids_of(&engine, " Rome")[0];
    let (layers, heads) = (6usize, 8usize);
    let request = |receiver: Option<HeadRef>| PathRequest {
        source: source.clone(),
        target: target.clone(),
        answer: paris,
        wrong: Some(rome),
        receiver,
    };
    let exact = engine
        .patch(&PatchRequest {
            source: source.clone(),
            target: target.clone(),
            answer: paris,
            wrong: Some(rome),
            sites: vec![PatchSite::Head],
        })
        .unwrap();
    let direct = engine.path_patch(&request(None)).unwrap();
    assert_eq!((direct.layers, direct.heads), (layers as u32, heads as u32));
    assert_eq!(direct.target_metric, exact.target_metric);
    // Nothing reads what the last layer's attention writes but the output (this model's MLP reads the
    // stream entering the layer), so for its heads the direct path is the whole effect.
    for head in 0..heads {
        let cell = (layers - 1) * heads + head;
        assert!(
            (direct.values[cell] - exact.grids[0].values[cell]).abs() < 2e-3,
            "head {head}: {} on the direct path, {} patched",
            direct.values[cell],
            exact.grids[0].values[cell]
        );
    }
    // Earlier heads also act through later ones, so some direct effect differs from the whole.
    assert!((0..(layers - 1) * heads)
        .any(|cell| (direct.values[cell] - exact.grids[0].values[cell]).abs() > 0.05));

    // Into a receiver: only earlier heads have a path, and some path moves the answer.
    let receiver = HeadRef { layer: 4, head: 2 };
    let through = engine.path_patch(&request(Some(receiver))).unwrap();
    for cell in 4 * heads..layers * heads {
        assert_eq!(through.values[cell], through.target_metric);
    }
    assert!(through.values.iter().all(|value| value.is_finite()));
    assert!(through.values[..4 * heads]
        .iter()
        .any(|value| (value - through.target_metric).abs() > 1e-3));

    // The same prompt twice: no path changes anything.
    let same = engine
        .path_patch(&PathRequest {
            source: target.clone(),
            ..request(Some(receiver))
        })
        .unwrap();
    for value in &same.values {
        assert!((value - same.target_metric).abs() < 1e-4);
    }
    assert!(matches!(
        engine.path_patch(&request(Some(HeadRef { layer: 9, head: 0 }))),
        Err(EngineError::Invalid(_))
    ));
}

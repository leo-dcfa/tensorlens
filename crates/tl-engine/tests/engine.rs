//! Engine-level tests against the real checkpoint (skipped when it is absent).
//!
//! One engine is loaded once and shared by every test; run with `--test-threads=1`.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use tl_api::{
    ChatMessage, Engine, FinishReason, GenerateRequest, Intervention, LensEvent, LensOptions,
    PassFilter, Site, SteerDirection,
};
use tl_engine::{Backend, EngineOptions, InklingEngine};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

fn model_dir() -> Option<PathBuf> {
    let directory = match std::env::var("TL_MODEL_DIR") {
        Ok(value) => PathBuf::from(value),
        Err(_) => workspace_root().join("models/Inkling-2-Mini-b85c3cfa"),
    };
    directory.exists().then_some(directory)
}

static ENGINE: OnceLock<Option<InklingEngine>> = OnceLock::new();
static SERIAL: Mutex<()> = Mutex::new(());

/// The shared engine (or `None` when the checkpoint is absent) and a lock that serialises the tests.
/// The backend under test: `TL_BACKEND=cuda` runs every test on the GPU, anything else on the CPU.
fn backend() -> Backend {
    match std::env::var("TL_BACKEND").as_deref() {
        Ok("cuda") => Backend::Cuda,
        _ => Backend::Cpu,
    }
}

/// A folder for replacement kernels, private to this test run.
fn kernel_dir() -> PathBuf {
    let directory = std::env::temp_dir().join(format!("tl-kernels-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("a temporary kernel folder");
    directory
}

fn engine() -> (Option<&'static InklingEngine>, MutexGuard<'static, ()>) {
    let guard = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let engine = ENGINE.get_or_init(|| {
        model_dir().map(|directory| {
            InklingEngine::load(
                &directory,
                EngineOptions {
                    expert_cache_gib: Some(24.0),
                    threads: None,
                    stored_positions: None,
                    backend: backend(),
                    kernel_dir: Some(kernel_dir()),
                    ..EngineOptions::default()
                },
            )
            .expect("the engine loads")
        })
    });
    (engine.as_ref(), guard)
}

/// A request that traces generated tokens but skips the (expensive) logit lens.
fn request(prompt: &[u32], max_new: u32, stop: Vec<u32>) -> GenerateRequest {
    GenerateRequest {
        request_id: "test".to_string(),
        prompt: prompt.to_vec(),
        max_new_tokens: max_new,
        sampling: tl_api::Sampling::default(),
        stop_ids: stop,
        lens: LensOptions {
            trace_prompt: false,
            logit_lens_top_k: 0,
            next_top_k: 5,
            write_lens_top_k: 0,
        },
    }
}

/// Run a request, returning the summary and every `Token` event.
fn run(
    engine: &InklingEngine,
    request: &GenerateRequest,
) -> (tl_api::GenerateSummary, Vec<LensEvent>) {
    let mut events = Vec::new();
    let summary = engine
        .generate(request, &mut |event| {
            events.push(event);
            ControlFlow::Continue(())
        })
        .expect("the request runs");
    (summary, events)
}

/// Every generated position's per-visit residual norms, as bits (for exact comparison).
fn traces(events: &[LensEvent]) -> Vec<Vec<(f32, f32, f32)>> {
    events
        .iter()
        .filter_map(|event| match event {
            LensEvent::Token {
                phase: tl_api::TokenPhase::Generated,
                visits,
                ..
            } => Some(
                visits
                    .iter()
                    .map(|trace| (trace.resid_norm, trace.attn_norm, trace.mlp_norm))
                    .collect(),
            ),
            _ => None,
        })
        .collect()
}

fn tokens_of(events: &[LensEvent]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|event| match event {
            LensEvent::Token {
                phase: tl_api::TokenPhase::Generated,
                token,
                ..
            } => Some(token.id),
            _ => None,
        })
        .collect()
}

#[test]
fn a_breaking_sink_cancels_the_request() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    let prompt: Vec<u32> = engine
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 12, Vec::new());
    let mut seen = 0usize;
    let summary = engine
        .generate(&request, &mut |_event| {
            seen += 1;
            if seen == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(summary.finish_reason, FinishReason::Cancelled);
    assert!(
        summary.generated.len() <= 1,
        "cancelled after {} tokens",
        summary.generated.len()
    );
}

#[test]
fn info_describes_the_model() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint (set TL_MODEL_DIR)");
        return;
    };
    let info = engine.info();
    assert_eq!(info.visits.len(), 48);
    assert_eq!(info.num_layers, 24);
    assert_eq!(info.num_experts, 128);
    assert_eq!(info.experts_per_token, 8);
    assert_eq!(info.hidden_size, 2304);
    if backend() == Backend::Cuda {
        assert!(info.backend.starts_with("cuda ("), "{}", info.backend);
    } else {
        assert_eq!(info.backend, "cpu-reference");
    }
    assert_eq!(info.visits[0].stage, tl_api::VisitStage::Prelude);
    assert_eq!(info.visits[18].pass, 1);
    assert_eq!(info.visits[42].stage, tl_api::VisitStage::Coda);
    assert!(info.max_context >= 8192);
}

#[test]
fn tokenizer_and_chat_template() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    let tokens = engine.tokenize("The capital of France is").unwrap();
    assert_eq!(tokens.len(), 5);
    assert!(tokens.iter().all(|token| !token.text.is_empty()));
    // One token is decoded on its own, not the byte-level piece the vocabulary stores.
    assert_eq!(tokens[0].text, "The");
    assert_eq!(tokens[1].text, " capital");
    assert!(
        !tokens
            .iter()
            .any(|token| token.text.contains('Ġ') || token.text.contains('Ċ')),
        "a token still reports its byte-level piece: {tokens:?}"
    );
    let newline = engine.tokenize("\n\nA").unwrap();
    assert_eq!(newline[0].text, "\n\n");
    let ids: Vec<u32> = tokens.iter().map(|token| token.id).collect();
    assert_eq!(engine.detokenize(&ids).unwrap(), "The capital of France is");

    let rendered = engine
        .render_chat(&[ChatMessage {
            role: "user".to_string(),
            content: "Say hello in French.".to_string(),
        }])
        .unwrap();
    assert!(
        rendered.contains("<|message_user|><|content_text|>Say hello in French.<|end_message|>")
    );
    assert!(rendered.contains("Thinking effort level:"));
    assert!(rendered.ends_with("<|message_model|>"));
    let tokens = engine.tokenize(&rendered).unwrap();
    assert!(tokens.len() >= 6);
    // A chat answer ends its turn on a stop id.
    let request = GenerateRequest {
        request_id: "chat".to_string(),
        prompt: tokens.iter().map(|token| token.id).collect(),
        // The default reasoning effort makes the model think first; give it room to finish its turn.
        max_new_tokens: 120,
        sampling: tl_api::Sampling::default(),
        stop_ids: engine.stop_ids(),
        lens: LensOptions {
            trace_prompt: false,
            logit_lens_top_k: 0,
            next_top_k: 3,
            write_lens_top_k: 0,
        },
    };
    let (summary, _events) = run(engine, &request);
    assert!(
        !summary.generated.is_empty(),
        "the chat answer produced no text"
    );
    assert_eq!(
        summary.finish_reason,
        FinishReason::Stop,
        "the chat answer did not end on a stop id"
    );
}

#[test]
fn a_plain_request_matches_the_greedy_run_and_traces_every_visit() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    let prompt: Vec<u32> = engine
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 4, Vec::new());
    let (summary, events) = run(engine, &request);
    assert_eq!(summary.generated.len(), 4);

    // The plain greedy run: the model with its own schedule, no interventions.
    let mut state = engine.model().new_state();
    let greedy = engine.model().greedy(&prompt, 4, &mut state).unwrap();
    assert_eq!(
        summary.generated, greedy,
        "the engine differs from the greedy run"
    );
    assert_eq!(tokens_of(&events), greedy);
    // Positions count from the first prompt token, generated ones included.
    let positions: Vec<u32> = events
        .iter()
        .filter_map(|event| match event {
            LensEvent::Token { position, .. } => Some(*position),
            _ => None,
        })
        .collect();
    assert_eq!(positions, (5..9).collect::<Vec<u32>>());

    // Every generated position traces every visit of the schedule, with experts and norms.
    let token_events: Vec<&LensEvent> = events
        .iter()
        .filter(|event| matches!(event, LensEvent::Token { .. }))
        .collect();
    assert_eq!(token_events.len(), 4);
    for event in &token_events {
        let LensEvent::Token { visits, .. } = event else {
            continue;
        };
        assert_eq!(visits.len(), 48);
        for (visit, trace) in visits.iter().enumerate() {
            assert_eq!(trace.visit as usize, visit);
            assert!(trace.resid_norm > 0.0);
            assert!(trace.mlp_norm >= 0.0);
            assert!(!trace.experts.is_empty());
            assert_eq!(trace.experts.len(), 8);
            assert!(
                trace
                    .experts
                    .windows(2)
                    .all(|pair| pair[0].weight >= pair[1].weight),
                "experts are not strongest first"
            );
            assert!(trace.lens.is_empty(), "the lens was off");
            assert!(!trace.intervened);
        }
    }
    // The last request's activations are readable at every site.
    for site in [Site::ResidPre, Site::AttnOut, Site::MlpOut] {
        let values = engine.read_activation(0, site, 0).unwrap();
        assert_eq!(values.len(), 2304);
        assert!(values.iter().all(|value| value.is_finite()));
    }
    assert!(engine.read_activation(48, Site::ResidPre, 0).is_err());
    assert!(engine.read_activation(0, Site::ResidPre, 99).is_err());
    // The next-token distribution is reported per position.
    let LensEvent::Token { next, .. } = token_events[0] else {
        panic!("wrong event")
    };
    assert!(next.len() <= 5);
    assert!(next[0].prob >= next[1].prob);
}

#[test]
fn ablation_and_sublayer_scaling_change_what_they_say() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    let prompt: Vec<u32> = engine
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 2, Vec::new());
    let (baseline, events) = run(engine, &request);
    // The visit's own residual enters it from the layers before, so the change shows after the visit:
    // in its expert contribution and in the stream entering the next visit.
    let baseline_mlp = engine.read_activation(10, Site::MlpOut, 4).unwrap();
    let baseline_next = engine.read_activation(11, Site::ResidPre, 4).unwrap();
    let top_expert = events
        .iter()
        .find_map(|event| match event {
            LensEvent::Token { visits, .. } => visits
                .get(10)
                .and_then(|trace| trace.experts.first())
                .map(|hit| hit.expert),
            _ => None,
        })
        .expect("layer 10 routed experts");

    engine
        .add_intervention(Intervention::AblateExpert {
            layer: 10,
            expert: top_expert,
            passes: PassFilter::All,
        })
        .unwrap();
    let (ablated, events) = run(engine, &request);
    assert!(ablated.generated.len() == 2);
    let mut checked = 0;
    for event in &events {
        if let LensEvent::Token { visits, .. } = event {
            for visit in [10usize, 22, 34] {
                let trace = &visits[visit];
                assert_eq!(trace.visits_layer(), 10);
                assert!(
                    !trace.experts.iter().any(|hit| hit.expert == top_expert),
                    "the ablated expert {top_expert} is still routed at visit {visit}"
                );
                assert_eq!(trace.experts.len(), 8);
                assert!(trace.intervened);
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
    let ablated_mlp = engine.read_activation(10, Site::MlpOut, 4).unwrap();
    let ablated_next = engine.read_activation(11, Site::ResidPre, 4).unwrap();
    assert_ne!(
        baseline_mlp, ablated_mlp,
        "ablation did not change the expert contribution"
    );
    assert_ne!(
        baseline_next, ablated_next,
        "ablation did not change the residual stream"
    );
    engine.clear_interventions();

    // Scaling the expert sublayer to zero removes it everywhere in that layer.
    engine
        .add_intervention(Intervention::ScaleSublayer {
            layer: 10,
            site: Site::MlpOut,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .unwrap();
    let (_summary, events) = run(engine, &request);
    for event in &events {
        if let LensEvent::Token { visits, .. } = event {
            for visit in [10usize, 22, 34] {
                assert_eq!(visits[visit].mlp_norm, 0.0);
                assert!(visits[visit].intervened);
            }
            assert!(visits[9].mlp_norm > 0.0, "another layer was scaled");
        }
    }
    engine.clear_interventions();
    let (restored, _events) = run(engine, &request);
    assert_eq!(
        restored.generated, baseline.generated,
        "clearing the interventions did not restore the baseline"
    );
}

/// A small extension so the tests can name the layer a trace belongs to without the schedule.
trait TraceLayer {
    fn visits_layer(&self) -> u16;
}

impl TraceLayer for tl_api::VisitTrace {
    fn visits_layer(&self) -> u16 {
        // Visit 10, 22 and 34 all run layer 10 in the three-pass schedule.
        match self.visit {
            0..=5 => self.visit,
            6..=41 => 6 + (self.visit - 6) % 12,
            _ => self.visit - 24,
        }
    }
}

#[test]
fn steering_towards_a_token_makes_it_the_next_choice() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    let prompt: Vec<u32> = engine
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let london = engine.tokenize(" London").unwrap();
    assert_eq!(london.len(), 1, "\" London\" is one token");
    let london_id = london[0].id;
    let request = request(&prompt, 1, Vec::new());
    let before = run(engine, &request).0;
    assert_ne!(before.generated[0], london_id);

    let mut steered = None;
    for scale in [30.0f32, 60.0, 120.0] {
        engine
            .add_intervention(Intervention::Steer {
                layer: 23,
                site: Site::ResidPre,
                direction: SteerDirection::Token(london_id),
                scale,
                passes: PassFilter::All,
            })
            .unwrap();
        let (summary, _events) = run(engine, &request);
        engine.clear_interventions();
        if summary.generated.first() == Some(&london_id) {
            steered = Some(scale);
            break;
        }
    }
    assert!(
        steered.is_some(),
        "no steering scale made \" London\" the next token"
    );

    // A vector direction has the same effect as the token it was built from.
    let direction = engine.model().unembedding_row(london_id).unwrap();
    let norm: f32 = direction
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let vector: Vec<f32> = direction.iter().map(|value| value / norm).collect();
    engine
        .add_intervention(Intervention::Steer {
            layer: 23,
            site: Site::ResidPre,
            direction: SteerDirection::Vector(vector),
            scale: steered.unwrap(),
            passes: PassFilter::All,
        })
        .unwrap();
    let (summary, _events) = run(engine, &request);
    engine.clear_interventions();
    assert_eq!(summary.generated.first(), Some(&london_id));
}

#[test]
fn boundary_attn_out_is_the_new_partial_stream() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    let prompt: Vec<u32> = engine
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 2, Vec::new());
    let (baseline, _events) = run(engine, &request);
    let baseline_resid = engine.read_activation(7, Site::ResidPre, 4).unwrap();

    // The model level, where the closed-block count is visible: visit 6 is the first core layer, a boundary
    // visit, and it must close exactly one block (so the expert read sees two).
    let schedule = engine.model().schedule();
    let plain: Vec<Option<tl_engine::inkling::interventions::VisitIntervention>> =
        vec![None; schedule.len()];
    let forward =
        |interventions: &[Option<tl_engine::inkling::interventions::VisitIntervention>]| {
            let mut state = engine.model().new_state();
            let plan = tl_engine::inkling::model::ForwardPlan {
                schedule: &schedule,
                interventions,
                record: true,
                record_sublayers: false,
            };
            engine
                .model()
                .forward(&prompt, &mut state, &plan)
                .expect("the forward runs")
        };
    let before = forward(&plain);
    assert_eq!(before.visits[6].closed_blocks, 2, "layer 6 closed a block");
    assert_eq!(before.visits[7].closed_blocks, 2);
    assert_eq!(
        before.visits[0].closed_blocks, 1,
        "layer 0 closes the first block"
    );
    assert_eq!(
        before.visits[5].closed_blocks, 1,
        "layers 1..5 close nothing"
    );

    let mut scaled = plain.clone();
    scaled[6] = Some(tl_engine::inkling::interventions::VisitIntervention {
        attn: vec![tl_engine::inkling::interventions::SiteOp::Scale(0.0)],
        touched: true,
        ..Default::default()
    });
    let after = forward(&scaled);
    assert_eq!(
        after.visits[6].closed_blocks, 2,
        "the block list length changed with an AttnOut intervention"
    );
    assert!(
        after.visits[6].attn_out.iter().all(|value| *value == 0.0),
        "the boundary partial is not empty"
    );
    // The partial the experts read is empty, so the expert output is the whole of the next visit's stream.
    assert_eq!(
        after.visits[7].resid_pre, after.visits[6].mlp_out,
        "the next visit's stream is not the expert output"
    );
    assert!(
        after.visits[6].mlp_out.iter().any(|value| *value != 0.0),
        "the experts should still contribute to an empty partial"
    );
    assert!(after.visits[6].intervened.iter().all(|flag| *flag));

    // And through the engine: the partial really is empty, so the next visit's stream is the expert output.
    engine
        .add_intervention(Intervention::ScaleSublayer {
            layer: 6,
            site: Site::AttnOut,
            factor: 0.0,
            passes: PassFilter::Only(vec![0]),
        })
        .unwrap();
    let (_summary, events) = run(engine, &request);
    let attn_out = engine.read_activation(6, Site::AttnOut, 4).unwrap();
    assert!(
        attn_out.iter().all(|value| *value == 0.0),
        "the boundary partial is not empty"
    );
    let mlp_out = engine.read_activation(6, Site::MlpOut, 4).unwrap();
    let next_resid = engine.read_activation(7, Site::ResidPre, 4).unwrap();
    assert_eq!(mlp_out, next_resid, "partial was not empty at the boundary");
    assert_ne!(next_resid, baseline_resid, "factor 0 changed nothing");
    let mut checked = 0;
    for event in &events {
        if let LensEvent::Token { visits, .. } = event {
            assert_eq!(visits.len(), 48, "the schedule changed");
            assert_eq!(visits[6].attn_norm, 0.0);
            assert!(visits[6].intervened);
            checked += 1;
        }
    }
    assert!(checked > 0);
    engine.clear_interventions();
    let (restored, _events) = run(engine, &request);
    assert_eq!(restored.generated, baseline.generated);
}

#[test]
fn a_request_longer_than_the_stored_window_still_completes() {
    let (shared, _guard) = engine();
    if shared.is_none() {
        eprintln!("SKIPPED: no checkpoint");
        return;
    }
    // A second engine with an eight-position window: a request of 17 positions runs past it.
    let tiny = InklingEngine::load(
        model_dir().expect("the checkpoint"),
        EngineOptions {
            expert_cache_gib: Some(2.0),
            threads: None,
            stored_positions: Some(8),
            // The stored window is backend-independent, and a second copy of the model does not fit
            // beside the first on one GPU, so this engine always runs on the CPU.
            backend: Backend::Cpu,
            ..EngineOptions::default()
        },
    )
    .expect("the engine loads");
    let prompt: Vec<u32> = tiny
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 12, Vec::new());
    let (summary, events) = run(&tiny, &request);
    assert_eq!(summary.generated.len(), 12, "the request did not finish");
    assert!(events
        .iter()
        .any(|event| matches!(event, LensEvent::RequestEnd { .. })));
    // The first eight positions are readable; the rest are `Invalid`.
    assert!(tiny.read_activation(0, Site::ResidPre, 7).is_ok());
    assert!(tiny.read_activation(0, Site::ResidPre, 8).is_err());
    assert!(tiny.read_activation(0, Site::ResidPre, 16).is_err());
}

#[test]
fn token_steering_is_the_unit_direction() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    let prompt: Vec<u32> = engine
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let london = engine.tokenize(" London").unwrap();
    assert_eq!(london.len(), 1);
    let id = london[0].id;
    let row = engine.model().unembedding_row(id).unwrap();
    let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
    let unit: Vec<f32> = row.iter().map(|value| value / norm).collect();
    let scale = 25.0f32;

    let request = request(&prompt, 1, Vec::new());
    engine
        .add_intervention(Intervention::Steer {
            layer: 23,
            site: Site::ResidPre,
            direction: SteerDirection::Token(id),
            scale,
            passes: PassFilter::All,
        })
        .unwrap();
    run(engine, &request);
    let by_token = engine.read_activation(23, Site::ResidPre, 4).unwrap();
    engine.clear_interventions();

    engine
        .add_intervention(Intervention::Steer {
            layer: 23,
            site: Site::ResidPre,
            direction: SteerDirection::Vector(unit),
            scale,
            passes: PassFilter::All,
        })
        .unwrap();
    run(engine, &request);
    let by_vector = engine.read_activation(23, Site::ResidPre, 4).unwrap();
    engine.clear_interventions();

    // Both paths add `scale * unit`, so the activations entering the last visit are identical.
    assert_eq!(
        by_token, by_vector,
        "Token(id) and the unit vector steer differently"
    );
}

#[test]
fn sampling_is_reproducible_with_a_seed_and_fresh_without_one() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    let prompt: Vec<u32> = engine
        .tokenize("Once upon a time,")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let sampled = |seed: Option<u64>, top_p: f32, temperature: f32, max_new: u32| GenerateRequest {
        request_id: "test".to_string(),
        prompt: prompt.clone(),
        max_new_tokens: max_new,
        sampling: tl_api::Sampling {
            temperature,
            top_p,
            seed,
        },
        stop_ids: Vec::new(),
        lens: LensOptions {
            trace_prompt: false,
            logit_lens_top_k: 0,
            next_top_k: 0,
            write_lens_top_k: 0,
        },
    };
    // No seed: every request is a fresh draw. Compare long continuations: two 16-token samples of this prompt
    // agreeing would be a coincidence of order 1e-6.
    let first = run(engine, &sampled(None, 1.0, 1.0, 16)).0.generated;
    let second = run(engine, &sampled(None, 1.0, 1.0, 16)).0.generated;
    assert_ne!(first, second, "unseeded sampling repeated itself");
    // A seed: the same sequence every time.
    let seeded = run(engine, &sampled(Some(7), 1.0, 1.0, 4)).0.generated;
    assert_eq!(
        seeded,
        run(engine, &sampled(Some(7), 1.0, 1.0, 4)).0.generated
    );
    // A nucleus of nothing is a request the caller must spell out, not a silent greedy run.
    for top_p in [0.0, -1.0, 2.0, f32::NAN] {
        let error = engine
            .generate(&sampled(None, top_p, 1.0, 2), &mut |_| {
                ControlFlow::Continue(())
            })
            .expect_err("top_p outside (0, 1] is refused");
        assert!(format!("{error}").contains("top_p"), "{error}");
    }
}

#[test]
fn loop_passes_one_shortens_the_schedule_and_still_talks() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    engine
        .add_intervention(Intervention::LoopPasses { passes: 1 })
        .unwrap();
    let info = engine.info();
    assert_eq!(info.visits.len(), 24);
    assert_eq!(info.visits[6].stage, tl_api::VisitStage::Core);
    assert_eq!(info.visits[23].stage, tl_api::VisitStage::Coda);
    let prompt: Vec<u32> = engine
        .tokenize("The capital of France is")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 3, Vec::new());
    let (summary, events) = run(engine, &request);
    assert_eq!(summary.generated.len(), 3);
    for event in &events {
        if let LensEvent::Token { visits, .. } = event {
            assert_eq!(visits.len(), 24, "traces follow the schedule in force");
        }
    }
    engine.clear_interventions();
    assert_eq!(engine.info().visits.len(), 48);
    // Invalid pass counts are refused.
    assert!(engine
        .add_intervention(Intervention::LoopPasses { passes: 0 })
        .is_err());
    assert!(engine
        .add_intervention(Intervention::LoopPasses { passes: 9 })
        .is_err());
}

/// On the GPU every kernel is a slot, and a replacement is a source file compiled while the engine runs.
fn gpu_kernels_swap(engine: &InklingEngine) {
    let slots = engine.kernels();
    assert!(slots.len() >= 20, "every kernel is a slot");
    assert!(slots.iter().all(|slot| slot.active == "builtin"));
    let prompt: Vec<u32> = engine
        .tokenize("1, 2, 3, 4, 5, 6,")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 4, Vec::new());
    let (baseline, baseline_events) = run(engine, &request);

    // A plain one-accumulator product: the same mathematics in a different summation order.
    let plain = r#"
TL_KERNEL void tl_matmul_nt(float* out, const float* x, const float* w, int rows, int inner, int outdim) {
  // The built-in's launch shape (one warp per output and group of 8 rows), but lane 0 does every sum
  // alone, one row after another.
  int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if ((threadIdx.x & 31) != 0 || o >= outdim) return;
  for (int r = blockIdx.y * TL_MATMUL_ROWS; r < rows && r < (blockIdx.y + 1) * TL_MATMUL_ROWS; r++) {
    float sum = 0.0f;
    for (int i = 0; i < inner; i++) sum += x[(size_t)r * inner + i] * w[(size_t)o * inner + i];
    out[(size_t)r * outdim + o] = sum;
  }
}
"#;
    std::fs::write(kernel_dir().join("matmul_nt.plain.cu"), plain).unwrap();
    // A replacement that zeroes the expert output: the model must visibly change.
    let zero = r#"
TL_KERNEL void tl_expert_down(float* out, const float* actq, const float* act_outer,
                              const int* pair_expert, const float* pair_prob,
                              const unsigned char* codes, const unsigned char* scales,
                              const float* expert_outer, const float* e4m3, const float* ue8m0,
                              int rows, int top_k, int hidden, int inter, int fp8) {
  int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int row = blockIdx.y;
  if ((threadIdx.x & 31) == 0 && h < hidden && row < rows) out[(size_t)row * hidden + h] = 0.0f;
}
"#;
    std::fs::write(kernel_dir().join("expert_down.zero.cu"), zero).unwrap();
    std::fs::write(kernel_dir().join("matmul_nt.broken.cu"), "this is not CUDA").unwrap();

    let slot = |name: &str| {
        engine
            .kernels()
            .into_iter()
            .find(|slot| slot.op == name)
            .expect("the slot exists")
    };
    assert!(slot("matmul_nt").available.contains(&"plain".to_string()));
    engine.set_kernel("matmul_nt", "plain").unwrap();
    assert_eq!(slot("matmul_nt").active, "plain");
    let (plain_run, _) = run(engine, &request);
    assert_eq!(
        plain_run.generated, baseline.generated,
        "the plain product changed the tokens"
    );

    // A file that does not compile is refused with the compiler's message, and the slot keeps running.
    let error = engine.set_kernel("matmul_nt", "broken").unwrap_err();
    assert!(
        format!("{error}").contains("matmul_nt.broken.cu"),
        "{error}"
    );
    assert_eq!(slot("matmul_nt").active, "plain");
    engine.set_kernel("matmul_nt", "builtin").unwrap();
    assert_eq!(slot("matmul_nt").active, "builtin");

    // Zeroing the expert product removes every expert contribution, in the trace and in the output.
    engine.set_kernel("expert_down", "zero").unwrap();
    let (_, zero_events) = run(engine, &request);
    assert!(traces(&zero_events)
        .iter()
        .flatten()
        .all(|(_, _, mlp)| *mlp == 0.0));
    engine.set_kernel("expert_down", "builtin").unwrap();
    let (restored, restored_events) = run(engine, &request);
    assert_eq!(restored.generated, baseline.generated);
    assert_eq!(traces(&restored_events), traces(&baseline_events));

    assert!(engine.set_kernel("matmul_nt", "missing").is_err());
    assert!(engine.set_kernel("matmul_nt", "../escape").is_err());
    assert!(engine.set_kernel("nonsense", "builtin").is_err());
}

#[test]
fn kernels_swap_without_changing_the_tokens() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    if backend() == Backend::Cuda {
        gpu_kernels_swap(engine);
        return;
    }
    let slots = engine.kernels();
    assert_eq!(slots.len(), 3);
    assert_eq!(slots[0].op, "matmul");
    assert_eq!(slots[1].op, "expert_matmul");
    assert!(slots[0].available.contains(&"blocked".to_string()));
    assert!(slots[0].available.contains(&"reference".to_string()));
    assert_eq!(slots[2].op, "expert_decode");
    assert!(slots[2].available.contains(&"fused".to_string()));
    assert!(slots[2].available.contains(&"cached".to_string()));
    assert!(slots[2].available.contains(&"direct".to_string()));

    let prompt: Vec<u32> = engine
        .tokenize("1, 2, 3, 4, 5, 6,")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let request = request(&prompt, 4, Vec::new());
    let baseline = run(engine, &request).0.generated;

    engine.set_kernel("matmul", "reference").unwrap();
    assert_eq!(engine.kernels()[0].active, "reference");
    let reference = run(engine, &request).0.generated;
    engine.set_kernel("matmul", "blocked").unwrap();
    assert_eq!(
        reference, baseline,
        "the reference matmul changed the tokens"
    );

    engine.set_kernel("expert_matmul", "reference").unwrap();
    assert_eq!(engine.kernels()[1].active, "reference");
    let expert_reference = run(engine, &request).0.generated;
    engine.set_kernel("expert_matmul", "blocked").unwrap();
    assert_eq!(
        expert_reference, baseline,
        "the reference expert product changed the tokens"
    );

    // Every `expert_decode` implementation produces the same tokens and the same residual norms.
    let baseline_traces = traces(&run(engine, &request).1);
    for implementation in ["fused", "direct", "cached"] {
        engine.set_kernel("expert_decode", implementation).unwrap();
        assert_eq!(engine.kernels()[2].active, implementation);
        let (summary, events) = run(engine, &request);
        assert_eq!(
            summary.generated, baseline,
            "{implementation} changed the tokens"
        );
        assert_eq!(
            traces(&events),
            baseline_traces,
            "{implementation} changed the residual norms"
        );
    }
    assert!(engine.set_kernel("matmul", "nonsense").is_err());
    assert!(engine.set_kernel("expert_matmul", "nonsense").is_err());
    assert!(engine.set_kernel("nonsense", "blocked").is_err());
}

#[test]
fn the_weights_browser_lists_and_summarises_tensors() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    let tensors = engine.tensors();
    assert!(tensors.len() > 800, "only {} tensors", tensors.len());
    let embed = tensors
        .iter()
        .find(|tensor| tensor.name == "model.llm.embed.weight")
        .expect("the embedding is listed");
    assert_eq!(embed.format, "bf16");
    assert_eq!(embed.shape, vec![201_024, 2304]);
    let expert = tensors
        .iter()
        .find(|tensor| tensor.name == "model.llm.layers.0.mlp.experts.w13_weight")
        .expect("an expert tensor is listed");
    assert_eq!(expert.format, "nvfp4");
    let mxfp8 = tensors
        .iter()
        .find(|tensor| tensor.name == "model.llm.layers.20.mlp.experts.w13_weight")
        .expect("a layer-20 expert tensor is listed");
    assert_eq!(mxfp8.format, "mxfp8");
    // Format names: `fp8` for an e4m3 value, `u8-exp` for an MXFP8 block scale.
    let fp8 = tensors
        .iter()
        .find(|tensor| tensor.name == "model.llm.layers.0.mlp.experts.w13_weight_scale")
        .expect("an NVFP4 scale tensor is listed");
    assert_eq!(fp8.format, "fp8");
    let exponent = tensors
        .iter()
        .find(|tensor| tensor.name == "model.llm.layers.20.mlp.experts.w13_weight_scale")
        .expect("an MXFP8 scale tensor is listed");
    assert_eq!(exponent.format, "u8-exp");

    let norm = engine
        .tensor_stats("model.llm.norm.weight")
        .expect("norm statistics");
    assert!(norm.count > 2000);
    assert!(norm.rms > 0.0 && norm.rms.is_finite());
    assert!(norm.min <= norm.mean && norm.mean <= norm.max);
    let expert_stats = engine
        .tensor_stats("model.llm.layers.0.mlp.experts.w2_weight")
        .expect("expert statistics");
    assert_eq!(expert_stats.count, 128 * 2304 * 1152);
    assert!(expert_stats.rms > 0.0 && expert_stats.rms < 1.0);
    assert!(engine.tensor_stats("no.such.tensor").is_err());
    // MXFP8 block scales are ue8m0 exponents; their statistics are the values they stand for, not bytes.
    let scales = engine
        .tensor_stats("model.llm.layers.20.mlp.experts.w13_weight_scale")
        .expect("a layer-20 scale tensor");
    assert!(
        scales.max <= 1024.0 && scales.min > 0.0 && scales.rms < 16.0,
        "ue8m0 scales look like raw bytes: min {} max {} rms {}",
        scales.min,
        scales.max,
        scales.rms
    );
}

#[test]
fn invalid_requests_and_interventions_are_refused() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    let empty = request(&[], 1, Vec::new());
    assert!(engine
        .generate(&empty, &mut |_| ControlFlow::Continue(()))
        .is_err());

    let prompt: Vec<u32> = engine
        .tokenize("hi")
        .unwrap()
        .iter()
        .map(|t| t.id)
        .collect();
    let too_long = request(&prompt, 10_000, Vec::new());
    assert!(engine
        .generate(&too_long, &mut |_| ControlFlow::Continue(()))
        .is_err());

    // Bad interventions.
    assert!(engine
        .add_intervention(Intervention::ScaleDim {
            layer: 99,
            site: Site::AttnOut,
            dim: 0,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .is_err());
    assert!(engine
        .add_intervention(Intervention::ScaleDim {
            layer: 1,
            site: Site::AttnOut,
            dim: 9999,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .is_err());
    assert!(engine
        .add_intervention(Intervention::ScaleSublayer {
            layer: 1,
            site: Site::ResidPre,
            factor: 0.0,
            passes: PassFilter::All,
        })
        .is_err());
    assert!(engine
        .add_intervention(Intervention::ScaleSublayer {
            layer: 1,
            site: Site::MlpOut,
            factor: f32::NAN,
            passes: PassFilter::All,
        })
        .is_err());
    assert!(engine
        .add_intervention(Intervention::AblateExpert {
            layer: 1,
            expert: 999,
            passes: PassFilter::All,
        })
        .is_err());
    assert!(engine
        .add_intervention(Intervention::Steer {
            layer: 1,
            site: Site::ResidPre,
            direction: SteerDirection::Vector(vec![0.0; 3]),
            scale: 1.0,
            passes: PassFilter::All,
        })
        .is_err());
    assert!(engine
        .add_intervention(Intervention::AblateExpert {
            layer: 1,
            expert: 0,
            passes: PassFilter::Only(vec![7]),
        })
        .is_err());
    // Layer 2 is in the prelude: it only runs in pass 0, so a filter of pass 1 selects no visit.
    assert!(engine
        .add_intervention(Intervention::AblateExpert {
            layer: 2,
            expert: 0,
            passes: PassFilter::Only(vec![1]),
        })
        .is_err());
    // The same filter on a core layer is fine.
    assert!(engine
        .add_intervention(Intervention::AblateExpert {
            layer: 7,
            expert: 0,
            passes: PassFilter::Only(vec![1]),
        })
        .is_ok());
    engine.clear_interventions();
    let id = engine
        .add_intervention(Intervention::AblateExpert {
            layer: 1,
            expert: 0,
            passes: PassFilter::Only(vec![0, 2]),
        })
        .unwrap();
    assert_eq!(engine.interventions().len(), 1);
    assert!(engine.remove_intervention(id));
    assert!(!engine.remove_intervention(id));
    assert!(engine.interventions().is_empty());
}

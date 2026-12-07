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
use tl_engine::{EngineOptions, InklingEngine};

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
    assert_eq!(info.backend, "cpu-reference");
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

#[test]
fn kernels_swap_without_changing_the_tokens() {
    let (engine, _guard) = engine();
    let Some(engine) = engine else {
        eprintln!("SKIPPED: no checkpoint");
        return;
    };
    engine.clear_interventions();
    let slots = engine.kernels();
    assert_eq!(slots.len(), 2);
    assert_eq!(slots[0].op, "matmul");
    assert!(slots[0].available.contains(&"blocked".to_string()));
    assert!(slots[0].available.contains(&"reference".to_string()));
    assert_eq!(slots[1].op, "expert_decode");
    assert!(slots[1].available.contains(&"cached".to_string()));
    assert!(slots[1].available.contains(&"direct".to_string()));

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

    engine.set_kernel("expert_decode", "direct").unwrap();
    assert_eq!(engine.kernels()[1].active, "direct");
    let direct = run(engine, &request).0.generated;
    engine.set_kernel("expert_decode", "cached").unwrap();
    assert_eq!(
        direct, baseline,
        "decoding without the cache changed the tokens"
    );
    assert!(engine.set_kernel("matmul", "nonsense").is_err());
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

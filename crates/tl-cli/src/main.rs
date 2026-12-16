//! `tensorlens` — the command line front door.
//!
//! With no verb it starts the engine and draws the dashboard in the terminal. Three verbs do one thing each:
//! serve the API and the web dashboard, generate from a prompt, or inspect the weights. A model is fetched
//! once, on first use (see [`fetch`]).

mod fetch;
mod progress;

use std::io::IsTerminal;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use tl_api::{ChatMessage, Engine, GenerateRequest, LensEvent, LensOptions, Sampling};
use tl_engine::{Backend, EngineOptions};
use tl_server::models::{ModelChoice, Models};
use tl_server::{serve_models, ServerConfig, DEFAULT_HOST, DEFAULT_PORT};

#[derive(Parser)]
#[command(
    name = "tensorlens",
    version,
    about = "Watch and change a model while it runs",
    long_about = "Watch and change a model while it runs.\n\nWith no command, tensorlens starts the engine \
                  and draws the dashboard in this terminal; the same engine is served over HTTP, so the web \
                  dashboard and the Python client reach it too. `tensorlens --web` (or `tensorlens serve`) \
                  starts the engine without the terminal dashboard.",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Start the engine for the web dashboard only, as `tensorlens serve` does, and draw nothing in the
    /// terminal. This is also what happens when the output is not a terminal.
    #[arg(long)]
    web: bool,
    #[command(flatten)]
    launch: ServeArgs,
}

/// Which dashboard the engine is started for. The web one is served either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ui {
    Terminal,
    Web,
}

impl Cli {
    /// The dashboard a bare `tensorlens` opens: the terminal one when there is a terminal to draw on.
    fn ui(&self, terminal: bool) -> Ui {
        if self.web || !terminal {
            Ui::Web
        } else {
            Ui::Terminal
        }
    }
}

/// Where the model runs, shared by every command that loads it.
#[derive(clap::Args, Debug, Clone)]
struct BackendArgs {
    /// Where the forward pass runs: auto (the GPU when there is one), cpu or cuda.
    #[arg(long, default_value = "auto", env = "TL_BACKEND")]
    backend: Backend,
    /// Which GPU the CUDA backend uses.
    #[arg(long, default_value_t = 0)]
    gpu: u32,
    /// A folder of replacement CUDA kernels, named <slot>.<variant>.cu, that the kernel slots can switch to.
    #[arg(long, env = "TL_KERNEL_DIR")]
    kernel_dir: Option<std::path::PathBuf>,
}

/// What starts the engine and its server: the options of `tensorlens serve`, and of `tensorlens` alone.
#[derive(clap::Args, Debug, Clone)]
struct ServeArgs {
    /// A model folder, or the name of a model TensorLens fetches itself (pythia-70m up to
    /// pythia-12b, gpt2). Default: pythia-1.4b, downloaded from Hugging Face on first use.
    ///
    /// Give it more than once (or comma-separated) to choose between models in the dashboard: the first
    /// is loaded at start-up, the others when they are selected. Fetched models already in the cache
    /// are offered too.
    #[arg(long, env = "TENSORLENS_MODEL", value_delimiter = ',')]
    model: Vec<String>,
    /// A sparse autoencoder to fetch for one of the models: gpt2-res-jb-0 to gpt2-res-jb-11 (the
    /// residual stream entering each layer of gpt2). Repeat for several. Your own dictionaries need
    /// no flag: put their folders under sae/ in the model's folder.
    #[arg(long, value_delimiter = ',')]
    sae: Vec<String>,
    /// Serve the deterministic mock engine instead of a real model.
    #[arg(long)]
    mock: bool,
    /// Address to bind.
    #[arg(long, default_value = DEFAULT_HOST)]
    host: String,
    /// Port to bind.
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,
    /// Require this key on every route. Also read from TENSORLENS_API_KEY.
    ///
    /// A blank value (including an empty TENSORLENS_API_KEY in a .env file) is no key at all, so an
    /// explicit --api-key with nothing in it is still an error but the environment cannot stop a loopback
    /// server from starting.
    #[arg(long, value_parser = clap::builder::NonEmptyStringValueParser::new())]
    api_key: Option<String>,
    /// Serve a non-loopback --host with no API key. Only on a private network whose every device you
    /// trust (a tailnet, say): anyone who can reach the port can run and steer the model.
    #[arg(long)]
    without_key: bool,
    /// Budget of the decoded-expert cache, in GiB (default 24).
    #[arg(long)]
    expert_cache_gib: Option<f64>,
    #[command(flatten)]
    backend: BackendArgs,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the HTTP API, the live lens feed and the web dashboard, with no dashboard in the terminal.
    Serve(ServeArgs),
    /// Generate a continuation and report its speed.
    Generate {
        /// A model folder or a fetchable model's name (default: pythia-70m).
        #[arg(long, env = "TENSORLENS_MODEL")]
        model: Option<String>,
        /// The prompt. With --chat it is one user turn.
        prompt: String,
        /// How many tokens to generate.
        #[arg(long, default_value_t = 32)]
        max_tokens: u32,
        /// Wrap the prompt in the model's chat template.
        #[arg(long)]
        chat: bool,
        /// Sampling temperature (0 is greedy).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-k logit lens per visit (0 turns the lens off).
        #[arg(long, default_value_t = 0)]
        lens: u8,
        /// Write lens: for every token, the strongest things a layer's attention or MLP wrote, as the
        /// tokens they raise, this many per write (0 turns it off; Pythia and GPT-2 only).
        #[arg(long, default_value_t = 0)]
        writes: u8,
        /// Budget of the decoded-expert cache, in GiB (default 24).
        #[arg(long)]
        expert_cache_gib: Option<f64>,
        #[command(flatten)]
        backend: BackendArgs,
    },
    /// List the text-model tensors, or print one tensor's decoded statistics.
    Inspect {
        /// A model folder or a fetchable model's name (default: pythia-70m).
        #[arg(long, env = "TENSORLENS_MODEL")]
        model: Option<String>,
        /// Print statistics for this tensor instead of the list.
        #[arg(long)]
        stats: Option<String>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let ui = cli.ui(std::io::stdout().is_terminal() && std::io::stdin().is_terminal());
    let command = match cli.command {
        Some(command) => command,
        None => return run_serve(cli.launch, ui),
    };
    match command {
        Command::Serve(args) => run_serve(args, Ui::Web),
        Command::Generate {
            model,
            prompt,
            max_tokens,
            chat,
            temperature,
            lens,
            writes,
            expert_cache_gib,
            backend,
        } => run_generate(
            model.as_deref(),
            &prompt,
            max_tokens,
            chat,
            temperature,
            lens,
            writes,
            expert_cache_gib,
            backend,
        ),
        Command::Inspect { model, stats } => run_inspect(model.as_deref(), stats.as_deref()),
    }
}

fn load_engine(
    model: Option<&str>,
    expert_cache_gib: Option<f64>,
    backend: BackendArgs,
) -> Result<Arc<dyn Engine>, String> {
    let folder = fetch::resolve(model)?;
    eprintln!("loading {}", folder.display());
    let started = std::time::Instant::now();
    let name = folder
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| folder.display().to_string());
    let loading = progress::Activity::start(move |elapsed| {
        format!(
            "loading {name} into memory, {}",
            progress::duration(elapsed.as_secs_f64())
        )
    });
    let engine = tl_engine::load_engine(
        &folder,
        EngineOptions {
            expert_cache_gib,
            threads: None,
            stored_positions: None,
            backend: backend.backend,
            gpu: backend.gpu,
            kernel_dir: backend.kernel_dir,
        },
    )
    .map_err(|error| format!("cannot load the engine: {error:#}"));
    drop(loading);
    let engine = engine?;
    eprintln!(
        "loaded in {:.1}s on {}",
        started.elapsed().as_secs_f32(),
        engine.info().backend
    );
    Ok(engine)
}

/// Fetch the dictionaries named with `--sae` into the folders of the models they read. A model reads a
/// dictionary when its folder is called what the dictionary's model is.
fn fetch_dictionaries(names: &[String], models: &[String]) -> Result<(), String> {
    for name in names {
        let Some(wanted) = fetch::dictionary_model(name) else {
            return Err(format!(
                "{name:?} is not a dictionary TensorLens can fetch ({})",
                fetch::known_dictionaries()
            ));
        };
        let spec = models
            .iter()
            .find(|spec| {
                Path::new(spec.as_str())
                    .file_name()
                    .is_some_and(|folder| folder == wanted)
            })
            .ok_or_else(|| format!("{name} reads {wanted}: serve it too, with --model {wanted}"))?;
        let folder = fetch::resolve(Some(spec))?;
        fetch::resolve_dictionary(name, &folder)?;
    }
    Ok(())
}

fn run_serve(args: ServeArgs, ui: Ui) -> ExitCode {
    let ServeArgs {
        model,
        sae,
        mock,
        host,
        port,
        api_key,
        without_key,
        expert_cache_gib,
        backend,
    } = args;
    let config = ServerConfig {
        host,
        port,
        api_key: resolve_key(api_key, std::env::var("TENSORLENS_API_KEY").ok()),
        without_key,
    };
    // Refuse a bad address or a taken port now, not after a model was fetched and loaded. The terminal
    // dashboard does not need the port: with it taken, the engine runs for the terminal alone.
    let address = config.bind_addr();
    let free = tl_server::check_config(&config).and_then(|()| {
        if ui == Ui::Terminal {
            return Ok(());
        }
        std::net::TcpListener::bind(&address)
            .map(drop)
            .map_err(|error| anyhow::anyhow!("cannot bind {address}: {error}"))
    });
    if let Err(error) = free {
        eprintln!("TensorLens cannot serve on {address}: {error}");
        return ExitCode::FAILURE;
    }
    let model = if model.is_empty() {
        vec![fetch::SERVE_DEFAULT_MODEL.to_string()]
    } else {
        model
    };
    if !mock {
        // Fetching and loading come before the server listens: say where it will be, so a browser that
        // cannot connect yet is not taken for a broken engine.
        let host = if config.host.contains(':') {
            format!("[{}]", config.host)
        } else {
            config.host.clone()
        };
        eprintln!(
            "TensorLens will serve {} on http://{host}:{} once it is loaded",
            model[0], config.port
        );
    }
    let models = if mock {
        Models::single(Arc::new(tl_server::mock::MockEngine::new()))
    } else {
        if let Err(message) = fetch_dictionaries(&sae, &model) {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
        let first = model.first().cloned();
        let engine = match load_engine(first.as_deref(), expert_cache_gib, backend.clone()) {
            Ok(engine) => engine,
            Err(message) => {
                eprintln!("{message}");
                return ExitCode::FAILURE;
            }
        };
        let info = engine.info();
        eprintln!(
            "{} on {} visits, context {}",
            info.name,
            info.visits.len(),
            info.max_context
        );
        let choices = model_choices(&model, &info.name, expert_cache_gib, &backend);
        if choices.len() > 1 {
            let names: Vec<&str> = choices.iter().map(|choice| choice.name.as_str()).collect();
            eprintln!("models to choose from: {}", names.join(", "));
        }
        Models::new(choices, &info.name, engine)
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("cannot start the async runtime: {error}");
            return ExitCode::FAILURE;
        }
    };
    if ui == Ui::Terminal {
        return run_terminal(models, config, runtime);
    }
    runtime.block_on(async move {
        tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| "tl_server=info,tensorlens=info".into()),
            )
            .init();
        let address = config.bind_addr();
        match serve_models(models, config).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("TensorLens cannot serve on {address}: {error}");
                ExitCode::FAILURE
            }
        }
    })
}

/// Where the engine reports while the terminal dashboard owns the screen.
fn log_path() -> PathBuf {
    std::env::temp_dir().join(format!("tensorlens-{}.log", std::process::id()))
}

/// Draw the dashboard in the terminal, on an engine that is also served over HTTP.
fn run_terminal(
    models: Models,
    config: ServerConfig,
    runtime: tokio::runtime::Runtime,
) -> ExitCode {
    let log = log_path();
    // Log lines go to standard error, which the dashboard sends to the log file while it has the screen.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "tl_server=info,tensorlens=info".into()),
        )
        .init();
    let options = tl_tui::Options {
        log: Some(log.clone()),
        ..tl_tui::Options::default()
    };
    let result = tl_tui::run(models, config, options, &runtime);
    // Quitting is at once: a model still loading, or a request at its last token, is not waited for.
    runtime.shutdown_background();
    match result {
        Ok(()) => {
            let _ = std::fs::remove_file(&log);
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("the terminal dashboard stopped: {error:#}");
            eprintln!("what the engine reported is in {}", log.display());
            ExitCode::FAILURE
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_generate(
    model: Option<&str>,
    prompt: &str,
    max_tokens: u32,
    chat: bool,
    temperature: f32,
    lens: u8,
    writes: u8,
    expert_cache_gib: Option<f64>,
    backend: BackendArgs,
) -> ExitCode {
    let engine = match load_engine(model, expert_cache_gib, backend) {
        Ok(engine) => engine,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    let info = engine.info();
    if writes > 0 && !info.features.iter().any(|feature| feature == "writes") {
        eprintln!("{} has no write lens: leave --writes out", info.name);
        return ExitCode::FAILURE;
    }
    let text = if chat {
        let rendered = match engine.render_chat(&[ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }]) {
            Ok(rendered) => rendered,
            Err(error) => {
                eprintln!("cannot render the chat template: {error}");
                return ExitCode::FAILURE;
            }
        };
        rendered
    } else {
        prompt.to_string()
    };
    let prompt_tokens = match engine.tokenize(&text) {
        Ok(tokens) => tokens,
        Err(error) => {
            eprintln!("cannot tokenize the prompt: {error}");
            return ExitCode::FAILURE;
        }
    };
    let ids: Vec<u32> = prompt_tokens.iter().map(|token| token.id).collect();
    let request = GenerateRequest {
        request_id: "cli".to_string(),
        prompt: ids,
        max_new_tokens: max_tokens,
        sampling: Sampling {
            temperature,
            top_p: 1.0,
            seed: Some(7),
        },
        stop_ids: engine.stop_ids(),
        lens: LensOptions {
            // What was written is worth reading on the prompt too: that is where the model takes it in.
            trace_prompt: writes > 0,
            logit_lens_top_k: lens,
            next_top_k: 5,
            write_lens_top_k: writes,
        },
    };
    let mut written_rows: Vec<String> = Vec::new();
    // Collect the generated tokens and, for the lens table, each visit's top lens candidate at that
    // position (the lens there predicts the token that follows).
    let mut lens_rows: Vec<(u32, u32, String, String, Vec<u32>)> = Vec::new();
    let mut prompt_seconds = 0.0f32;
    let mut generation_seconds = 0.0f32;
    let outcome = engine.generate(&request, &mut |event| {
        match event {
            LensEvent::RequestEnd {
                prompt_seconds: read,
                generation_seconds: generated,
                ..
            } => {
                prompt_seconds = read;
                generation_seconds = generated;
            }
            LensEvent::Token {
                position,
                token,
                visits,
                phase,
                ..
            } => {
                if writes > 0 {
                    written_rows.push(format!(
                        "{position:<8} {:<16} {}",
                        escape(&token.text),
                        strongest_writes(&visits, &info.visits)
                    ));
                }
                if phase != tl_api::TokenPhase::Generated {
                    return ControlFlow::Continue(());
                }
                let tops: Vec<u32> = visits
                    .iter()
                    .map(|trace| {
                        trace
                            .lens
                            .first()
                            .map(|candidate| candidate.token.id)
                            .unwrap_or(u32::MAX)
                    })
                    .collect();
                let last_top = visits
                    .iter()
                    .rev()
                    .find_map(|trace| trace.lens.first())
                    .map(|candidate| candidate.token.text.clone())
                    .unwrap_or_default();
                lens_rows.push((position, token.id, token.text.clone(), last_top, tops));
            }
            _ => {}
        }
        ControlFlow::Continue(())
    });
    let summary = match outcome {
        Ok(summary) => summary,
        Err(error) => {
            eprintln!("generation failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    print!("{}", summary.text);
    println!();
    println!();
    let seconds = generation_seconds.max(1e-6);
    println!(
        "{} prompt tokens read in {:.2}s; {} tokens generated in {:.2}s ({:.2} tokens/s)",
        summary.prompt_tokens,
        prompt_seconds,
        summary.generated.len(),
        generation_seconds,
        summary.generated.len() as f32 / seconds
    );
    println!(
        "finish: {:?}   ids: {:?}",
        summary.finish_reason, summary.generated
    );
    if lens > 0 {
        println!();
        println!("lens: the first visit whose top logit-lens candidate is the token produced next");
        println!(
            "{:<8} {:<16} {:<16} {:<12} {:<16}",
            "position", "token", "next token", "first visit", "last visit top-1"
        );
        for (index, (position, _id, text, last_top, tops)) in lens_rows.iter().enumerate() {
            let produced = lens_rows.get(index + 1).map(|row| row.1);
            let produced_text = lens_rows
                .get(index + 1)
                .map(|row| escape(&row.2))
                .unwrap_or_else(|| "<end>".to_string());
            let first = produced.and_then(|produced| {
                tops.iter()
                    .position(|top| *top == produced)
                    .map(|visit| visit.to_string())
            });
            println!(
                "{position:<8} {:<16} {:<16} {:<12} {:<16}",
                escape(text),
                produced_text,
                first.unwrap_or_else(|| "-".to_string()),
                escape(last_top),
            );
        }
    }
    if writes > 0 {
        println!();
        println!(
            "writes: per token, the {WRITES_SHOWN} writes of a layer's attention (a) or MLP (m) that are most \
             about a few tokens,"
        );
        println!(
            "in layer order: the tokens each raised most, the logits it added to the first, and how \
             many times"
        );
        println!("the spread of what it added across the vocabulary that is");
        println!("{:<8} {:<16} writes", "position", "token");
        for row in &written_rows {
            println!("{row}");
        }
    }
    ExitCode::SUCCESS
}

/// How many writes of a token the write lens table shows.
const WRITES_SHOWN: usize = 4;

/// One token's strongest writes, in the order the model made them: `L3m " Paris" " France" +4.2`.
fn strongest_writes(visits: &[tl_api::VisitTrace], schedule: &[tl_api::VisitInfo]) -> String {
    let mut writes: Vec<(usize, char, &[tl_api::Written])> = Vec::new();
    for (index, trace) in visits.iter().enumerate() {
        for (part, written) in [('a', &trace.attn_writes), ('m', &trace.mlp_writes)] {
            if !written.is_empty() {
                writes.push((index, part, written));
            }
        }
    }
    writes.sort_by(|a, b| b.2[0].standout.total_cmp(&a.2[0].standout));
    writes.truncate(WRITES_SHOWN);
    writes.sort_by_key(|(index, part, _)| (*index, *part));
    writes
        .iter()
        .map(|(index, part, written)| {
            let layer = schedule
                .get(*index)
                .map(|visit| visit.layer as usize)
                .unwrap_or(*index);
            let tokens: Vec<String> = written
                .iter()
                .map(|entry| format!("{:?}", entry.token.text))
                .collect();
            format!(
                "L{layer}{part} {} {:+.1} ({:.0}x)",
                tokens.join(" "),
                written[0].logit,
                written[0].standout
            )
        })
        .collect::<Vec<_>>()
        .join("   ")
}

fn run_inspect(model: Option<&str>, stats: Option<&str>) -> ExitCode {
    let engine = match load_engine(
        model,
        None,
        // Listing tensors reads the checkpoint only; there is nothing for a GPU to do.
        BackendArgs {
            backend: Backend::Cpu,
            gpu: 0,
            kernel_dir: None,
        },
    ) {
        Ok(engine) => engine,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(name) = stats {
        match engine.tensor_stats(name) {
            Ok(stats) => {
                println!(
                    "{name}\n  count {} min {:.6e} max {:.6e} mean {:.6e} rms {:.6e}",
                    stats.count, stats.min, stats.max, stats.mean, stats.rms
                );
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("{error}");
                ExitCode::FAILURE
            }
        }
    } else {
        let tensors = engine.tensors();
        for tensor in &tensors {
            let shape: Vec<String> = tensor.shape.iter().map(u64::to_string).collect();
            println!(
                "{:<58} {:<8} [{}] {:.1} MiB",
                tensor.name,
                tensor.format,
                shape.join(", "),
                tensor.bytes as f64 / (1024.0 * 1024.0)
            );
        }
        println!("{} tensors", tensors.len());
        ExitCode::SUCCESS
    }
}

/// The fetchable models offered without being asked for or fetched: none when downloading is forbidden.
fn offered(offline: bool) -> &'static [&'static str] {
    if offline {
        &[]
    } else {
        &fetch::SERVE_OFFERED
    }
}

/// The models the server offers: every `--model` given (the first is the one already loaded, under the name
/// it reports), then the fetched models already in the cache, then GPT-2, which is fetched when first chosen.
fn model_choices(
    given: &[String],
    loaded_name: &str,
    expert_cache_gib: Option<f64>,
    backend: &BackendArgs,
) -> Vec<ModelChoice> {
    let cached = fetch::cached();
    // A model named, not given as a folder, that is already fetched is its folder in the cache: what it takes
    // in memory is then read from its files, and the list does not say that it is still to be downloaded.
    let local = |spec: &str| -> String {
        if Path::new(spec).is_dir() {
            return spec.to_string();
        }
        cached
            .iter()
            .find(|(name, _)| *name == spec)
            .map(|(_, folder)| folder.to_string_lossy().into_owned())
            .unwrap_or_else(|| spec.to_string())
    };
    let mut specs: Vec<(String, String)> = Vec::new();
    let first = given
        .first()
        .cloned()
        .unwrap_or_else(|| fetch::SERVE_DEFAULT_MODEL.to_string());
    specs.push((loaded_name.to_string(), local(&first)));
    for spec in given.iter().skip(1) {
        let name = Path::new(spec)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| spec.clone());
        specs.push((name, local(spec)));
    }
    for (name, folder) in &cached {
        specs.push((name.to_string(), folder.to_string_lossy().into_owned()));
    }
    for name in offered(fetch::offline()) {
        specs.push((name.to_string(), name.to_string()));
    }
    let mut choices: Vec<ModelChoice> = Vec::new();
    for (name, spec) in specs {
        if choices.iter().any(|choice| choice.name == name) {
            continue;
        }
        let (memory_bytes, detail) = estimate(&spec, backend.backend);
        let (expert_cache_gib, backend) = (expert_cache_gib, backend.clone());
        choices.push(ModelChoice {
            name,
            detail,
            memory_bytes,
            loader: Arc::new(move || {
                load_engine(Some(&spec), expert_cache_gib, backend.clone())
                    .map_err(|message| anyhow::anyhow!(message))
            }),
        });
    }
    choices
}

/// A rough figure for the main memory a model takes once loaded, and a line saying where it runs.
fn estimate(spec: &str, backend: Backend) -> (u64, String) {
    const GIB: u64 = 1 << 30;
    let folder = Path::new(spec);
    if !folder.is_dir() {
        // A fetchable model that is not downloaded yet.
        let weights = fetch::known_loaded_bytes(spec).unwrap_or(0);
        return (
            weights + GIB / 4,
            "CPU, downloaded when first selected".to_string(),
        );
    }
    if tl_engine::DenseModel::matches(folder) {
        // Pythia stores f16 and GPT-2 f32; both are held as f32.
        let widening = if tl_engine::Gpt2Config::matches(folder) {
            1
        } else {
            2
        };
        let weights: u64 = std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|ext| ext == "safetensors")
            })
            .filter_map(|entry| entry.metadata().ok())
            .map(|meta| meta.len())
            .sum();
        return (weights * widening + GIB / 4, "CPU".to_string());
    }
    match backend {
        Backend::Cpu => (45 * GIB, "CPU, about 45 GB of memory".to_string()),
        Backend::Auto | Backend::Cuda => (
            8 * GIB,
            "GPU when there is one (about 20 GB of GPU memory)".to_string(),
        ),
    }
}

/// A token's text on one line: control characters are made visible (`\n` for a newline, `\t` for a tab).
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

/// The key in force: the flag wins, then the environment. A blank value from either is no key at all, so the
/// non-loopback check still applies (and `export TENSORLENS_API_KEY=` does not stop a loopback server).
fn resolve_key(flag: Option<String>, environment: Option<String>) -> Option<String> {
    flag.or(environment)
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blank_key_from_the_environment_is_no_key() {
        assert_eq!(resolve_key(None, Some(String::new())), None);
        assert_eq!(resolve_key(None, Some("   ".to_string())), None);
        assert_eq!(
            resolve_key(None, Some("  secret ".to_string())),
            Some("secret".to_string())
        );
        assert_eq!(resolve_key(None, None), None);
    }

    #[test]
    fn the_flag_beats_the_environment() {
        assert_eq!(
            resolve_key(Some("flag".to_string()), Some("env".to_string())),
            Some("flag".to_string())
        );
        assert_eq!(resolve_key(Some("  ".to_string()), None), None);
    }

    #[test]
    fn gpt2_is_offered_unless_downloading_is_forbidden() {
        assert_eq!(offered(false), ["gpt2"]);
        assert!(offered(true).is_empty());
        // What is offered has to be something the engine can fetch.
        for name in offered(false) {
            assert!(
                fetch::known_loaded_bytes(name).is_some(),
                "{name} is not fetchable"
            );
        }
    }

    #[test]
    fn cli_parses_serve_mock() {
        let cli = Cli::try_parse_from(["tensorlens", "serve", "--mock"]);
        assert!(cli.is_ok());
    }

    #[test]
    fn cli_parses_the_real_engine_verbs() {
        let serve = Cli::try_parse_from([
            "tensorlens",
            "serve",
            "--model",
            "/models/m",
            "--port",
            "9000",
            "--expert-cache-gib",
            "8",
        ]);
        assert!(serve.is_ok());
        let generate = Cli::try_parse_from([
            "tensorlens",
            "generate",
            "--model",
            "/models/m",
            "hello",
            "--max-tokens",
            "4",
            "--chat",
            "--temperature",
            "0.7",
            "--lens",
            "3",
        ]);
        assert!(generate.is_ok());
        let inspect = Cli::try_parse_from([
            "tensorlens",
            "inspect",
            "--model",
            "/models/m",
            "--stats",
            "model.llm.norm.weight",
        ]);
        assert!(inspect.is_ok());
    }

    #[test]
    fn cli_rejects_unknown_command() {
        assert!(Cli::try_parse_from(["tensorlens", "dance"]).is_err());
    }

    #[test]
    fn alone_it_starts_the_engine_with_the_terminal_dashboard() {
        // No verb: the engine and the dashboard in the terminal, with the options `serve` takes.
        let bare = Cli::try_parse_from(["tensorlens"]).unwrap();
        assert!(bare.command.is_none());
        assert_eq!(bare.ui(true), Ui::Terminal);
        assert_eq!(bare.launch.port, DEFAULT_PORT);
        assert!(bare.launch.model.is_empty());
        let chosen =
            Cli::try_parse_from(["tensorlens", "--model", "gpt2,pythia-70m", "--port", "9000"])
                .unwrap();
        assert_eq!(chosen.launch.model, ["gpt2", "pythia-70m"]);
        assert_eq!(chosen.launch.port, 9000);
        assert_eq!(chosen.ui(true), Ui::Terminal);
        // The web dashboard only: asked for, or because there is no terminal to draw on (a pipe, a service).
        let web = Cli::try_parse_from(["tensorlens", "--web", "--mock"]).unwrap();
        assert_eq!(web.ui(true), Ui::Web);
        assert!(web.launch.mock);
        assert_eq!(bare.ui(false), Ui::Web);
        // A verb takes its own options: the launch options before it are a mistake, not ignored.
        assert!(Cli::try_parse_from(["tensorlens", "--web", "serve"]).is_err());
        assert!(Cli::try_parse_from(["tensorlens", "--port", "9000", "generate", "hi"]).is_err());
        let serve = Cli::try_parse_from(["tensorlens", "serve", "--port", "9000"]).unwrap();
        assert!(matches!(serve.command, Some(Command::Serve(ref args)) if args.port == 9000));
    }

    #[test]
    fn cli_refuses_an_empty_api_key() {
        assert!(Cli::try_parse_from(["tensorlens", "serve", "--mock", "--api-key", ""]).is_err());
        let parsed = Cli::try_parse_from(["tensorlens", "serve", "--mock", "--api-key", "secret"]);
        assert!(parsed.is_ok());
    }
}

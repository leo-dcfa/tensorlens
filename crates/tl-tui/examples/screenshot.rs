//! A picture of the terminal dashboard, taken without a terminal: the dashboard is driven on an engine, the
//! bytes it writes are read by Ghostty's emulator (libghostty-vt), and the emulator's screen is saved as SVG.
//!
//!     cargo run --release -p tl-tui --features ghostty --example screenshot -- \
//!         --model ~/.cache/tensorlens/models/pythia-70m --prompt "The Louvre is in the city of" \
//!         --keys "<esc>2" --out docs/terminal.svg
//!
//! `--keys` are typed after the answer has arrived: characters as they are, and `<esc>`, `<enter>`, `<tab>`,
//! `<up>`, `<down>`, `<left>`, `<right>` for the keys with names. `--replay FILE` skips the dashboard and
//! reads bytes that a terminal session recorded instead. Without `--out` the screen is printed as text.

use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tl_api::Engine;
use tl_server::{AppState, ServerConfig};
use tl_tui::app::{App, Options};
use tl_tui::capture::Capture;
use tl_tui::ghostty::Replay;
use tl_tui::link::Link;

struct Args {
    model: Option<String>,
    prompt: String,
    keys: String,
    out: Option<String>,
    replay: Option<String>,
    width: u16,
    height: u16,
    max_tokens: u32,
}

fn args() -> anyhow::Result<Args> {
    let mut args = Args {
        model: None,
        prompt: "The capital of France is".to_string(),
        keys: String::new(),
        out: None,
        replay: None,
        width: 132,
        height: 38,
        max_tokens: 0,
    };
    let mut given = std::env::args().skip(1);
    while let Some(flag) = given.next() {
        let mut value = || {
            given
                .next()
                .with_context(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--model" => args.model = Some(value()?),
            "--prompt" => args.prompt = value()?,
            "--keys" => args.keys = value()?,
            "--out" => args.out = Some(value()?),
            "--replay" => args.replay = Some(value()?),
            "--width" => args.width = value()?.parse()?,
            "--height" => args.height = value()?.parse()?,
            "--max-tokens" => args.max_tokens = value()?.parse()?,
            other => bail!("unknown argument {other}"),
        }
    }
    Ok(args)
}

/// `--keys` as key presses.
fn keys(text: &str) -> anyhow::Result<Vec<KeyCode>> {
    let mut keys = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if c == '<' {
            if let Some(end) = rest.find('>') {
                let code = match &rest[1..end] {
                    "esc" => KeyCode::Esc,
                    "enter" => KeyCode::Enter,
                    "tab" => KeyCode::Tab,
                    "up" => KeyCode::Up,
                    "down" => KeyCode::Down,
                    "left" => KeyCode::Left,
                    "right" => KeyCode::Right,
                    other => bail!("unknown key <{other}>"),
                };
                keys.push(code);
                rest = &rest[end + 1..];
                continue;
            }
        }
        keys.push(KeyCode::Char(c));
        rest = &rest[c.len_utf8()..];
    }
    Ok(keys)
}

fn settle(app: &mut App) -> anyhow::Result<()> {
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        let any = app.pump(Duration::from_millis(50));
        if !any && !app.busy() {
            return Ok(());
        }
        if Instant::now() > deadline {
            bail!("the engine never answered");
        }
    }
}

fn main() -> anyhow::Result<()> {
    let args = args()?;
    let mut replay = Replay::new(args.width, args.height)?;
    if let Some(path) = &args.replay {
        replay.write(&std::fs::read(path).with_context(|| format!("cannot read {path}"))?);
    } else {
        let engine: Arc<dyn Engine> = match &args.model {
            Some(folder) => tl_engine::load_engine(
                std::path::Path::new(folder),
                tl_engine::EngineOptions::default(),
            )
            .with_context(|| format!("cannot load {folder}"))?,
            None => Arc::new(tl_server::mock::MockEngine::with_token_delay(0)),
        };
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;
        let state = AppState::new(engine, ServerConfig::new());
        let (sender, receiver) = mpsc::channel();
        let link = Link::new(state.clone(), runtime.handle().clone(), sender);
        let options = Options {
            address: Some("http://127.0.0.1:8090".to_string()),
            prompt: Some(args.prompt.clone()),
            ..Options::default()
        };
        let mut app = App::new(state, link, receiver, options);
        if args.max_tokens > 0 {
            app.max_tokens = args.max_tokens;
        }
        let mut capture = Capture::new(args.width, args.height)?;
        settle(&mut app)?;
        app.generate();
        settle(&mut app)?;
        // A frame between keys, as on a real screen: what Ghostty reads is a first full draw and then the
        // partial redraws that follow it.
        capture.frame(&app)?;
        for key in keys(&args.keys)? {
            app.key(KeyEvent::new(key, KeyModifiers::NONE));
            settle(&mut app)?;
            capture.frame(&app)?;
        }
        if let Some(error) = &app.error {
            bail!("the dashboard reports: {error}");
        }
        replay.write(&capture.take());
    }
    match &args.out {
        Some(path) => {
            std::fs::write(path, replay.svg()?).with_context(|| format!("cannot write {path}"))?;
            eprintln!("wrote {path}");
        }
        None => print!("{}", replay.text()?),
    }
    Ok(())
}

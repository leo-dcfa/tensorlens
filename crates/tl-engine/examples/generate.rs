//! Continue a prompt greedily and report the speed.
//!
//!     cargo run --offline --release -p tl-engine --example generate -- \
//!         models/Inkling-2-Mini-b85c3cfa "The capital of France is" 16

use anyhow::{bail, Result};

use tl_engine::{Model, TokenizerFile};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .unwrap_or_else(|| "models/Inkling-2-Mini-b85c3cfa".to_string());
    let prompt = args
        .next()
        .unwrap_or_else(|| "The capital of France is".to_string());
    let max_new: usize = match args.next() {
        Some(value) => value.parse()?,
        None => 16,
    };
    let load_started = std::time::Instant::now();
    let model = Model::load(&directory)?;
    let tokenizer = TokenizerFile::load(&directory)?;
    eprintln!(
        "model loaded in {:.1}s (expert cache budget {} GiB)",
        load_started.elapsed().as_secs_f32(),
        model.expert_cache_budget() / (1024 * 1024 * 1024)
    );
    let ids = tokenizer.encode(&prompt)?;
    if ids.is_empty() {
        bail!("the prompt tokenizes to nothing");
    }
    let mut state = model.new_state();
    tl_engine::inkling::profile::reset();
    let read_started = std::time::Instant::now();
    let mut output = model.forward_plain(&ids, &mut state, false)?;
    let read_seconds = read_started.elapsed().as_secs_f64();
    let mut generated = Vec::with_capacity(max_new);
    let started = std::time::Instant::now();
    let mut rows = ids.len();
    for _ in 0..max_new {
        let token = Model::argmax_last(&output.logits, rows)?;
        generated.push(token);
        output = model.forward_plain(&[token], &mut state, false)?;
        rows = 1;
    }
    let seconds = started.elapsed().as_secs_f64();
    let text = tokenizer.decode(&generated)?;
    println!("{prompt}{text}");
    println!();
    println!(
        "{} prompt tokens read in {:.2}s; {} tokens generated in {:.2}s ({:.2} tokens/s)",
        ids.len(),
        read_seconds,
        generated.len(),
        seconds,
        generated.len() as f64 / seconds
    );
    println!("ids: {generated:?}");
    if tl_engine::inkling::profile::enabled() {
        eprintln!("{}", tl_engine::inkling::profile::report());
    }
    Ok(())
}

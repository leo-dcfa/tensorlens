# tensorlens

An inference engine where looking inside the model is the main feature, not an afterthought.

Most engines fuse everything between input and output for speed, so the inside of the model is invisible while
it serves. tensorlens goes the other way: every step between layers is a named point that can be **watched**
(live, while tokens are generated) and **changed** (switch an expert off, scale a dimension, steer the residual
stream, run the loop fewer times) without restarting anything.

> **Status: day one.** Nothing here is fast yet and the first backend runs on the CPU. See "What works".

## The idea

- **Visits, sites, taps.** A model is a schedule of layer *visits* (a looped model runs some layers several
  times). Inside each visit there are *sites*: the residual stream entering it, what attention adds, what the
  MLP or the routed experts add. The engine reports on every site and accepts changes at every site.
- **One seam.** `crates/tl-api` defines the `Engine` trait and plain data types (`LensEvent`, `Intervention`,
  `KernelSlot`). The server, the dashboard and the tests only know that seam, so a backend can be replaced
  without touching them.
- **Standard checkpoints.** tensorlens reads the model's own safetensors files as published. It has no model
  format of its own and ships no quantised weights.
- **A reference backend first.** The CPU backend is written to be read and to be right. Faster backends (CUDA
  on NVIDIA Blackwell is the target) must reproduce it, and can be swapped in per operation at runtime.

## Layout

| path | what |
|---|---|
| `crates/tl-api` | the seam: `Engine` trait, lens events, interventions |
| `crates/tl-engine` | weights, quant decoding, tokenizer, the model, the CPU reference backend |
| `crates/tl-server` | OpenAI-compatible HTTP API, live lens WebSocket, intervention API, a mock engine |
| `crates/tl-cli` | the `tensorlens` binary |
| `web/` | the dashboard (plain HTML/JS, embedded in the binary, no network requests) |
| `tests/fixtures/oracle` | reference activations from an independent implementation |
| `tools/make_oracle.py` | how those fixtures were made |

## First model

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a looped mixture-of-experts
transformer (24 layers, the 12 core layers run three times, 128 routed experts per layer, 8 per token). A loop
is a good thing to look inside: the same weights visit each token three times.

## What works

See the commit history; this section is updated only with things that have been checked.

## Building

    source ./env.sh      # if you use the project-local toolchain in .toolchain/
    cargo build --release

## Licence

Apache-2.0. See `NOTICE` for what this was checked against.

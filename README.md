# tensorlens

An inference engine where looking inside the model is the main feature, not an afterthought.

Most engines fuse everything between input and output for speed, so the inside of the model is invisible while
it serves. tensorlens goes the other way: every step between layers is a named point that can be **watched**
(live, while tokens are generated) and **changed** (switch an expert off, scale a dimension, steer the residual
stream, run the loop fewer times) without restarting anything.

> **Status: early.** One model, a CPU reference backend, about 3 tokens/s. See "What works".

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

Checked on an Apple M5 Max (CPU only), Inkling 2 Mini as published:

- **The model runs and is right.** Against an independent implementation on the same weights
  (`tests/fixtures/oracle`): the top token agrees at 65 of 66 positions over four prompts, the residual stream
  entering each of the 48 layer visits has cosine similarity >= 0.9876, and the next-token KL divergence is
  <= 0.003. The remaining difference comes from the model's own 4-bit activation quantiser, which amplifies
  bf16-versus-f32 rounding; `cargo test -p tl-engine --test oracle` shows it mechanism by mechanism.
- **Looking inside, live.** For every token and every visit: the norm of the residual stream, what attention
  and the experts added, which 8 of 128 experts were routed and with what weight, and a logit lens (what the
  model would say if it stopped there). The dashboard draws this as tokens are produced. Any activation of the
  last request can be read back.
- **Changing it while it runs.** Ablate an expert, scale a dimension or a whole sublayer, steer the residual
  stream towards a token, or run the loop one or two times instead of three. Example on the real model:
  "The capital of France is" -> " Paris."; steering layer 20 towards " London" -> " London London ..."; with
  one loop pass -> " Paris. The capital of France"; interventions removed -> the exact original tokens.
- **Swappable kernels.** `matmul`, `expert_matmul` and `expert_decode` each have more than one implementation,
  switched at runtime from the dashboard or `POST /lens/kernels`, with tests that the tokens do not change.
- **An OpenAI-compatible endpoint** (`/v1/chat/completions`, `/v1/completions`, streaming).

![dashboard](docs/dashboard.png)

*Colour: the probability the logit lens at each visit gives to the token the model finally chose. The answer
" Paris" becomes visible at the end of each loop pass and settles in the coda.*

## What does not work yet

- **It is slow**: about 3 tokens/s generating, 9 tokens/s reading a prompt. This is a CPU reference. The GPU
  backend does not exist yet; "adjust things straight in GPU memory" today means "in the engine's memory".
- Text only (no vision tower), no draft head, one request at a time, context capped at 8192.
- Special-token text typed inside a chat message is tokenised as control tokens.
- One model. Attention patterns are not exposed yet, and there is no activation patching between two prompts.

## Running

    cargo build --release
    ./target/release/tensorlens serve --model /path/to/Inkling-2-Mini      # dashboard on http://127.0.0.1:8090
    ./target/release/tensorlens generate --model /path/to/Inkling-2-Mini "The capital of France is" --lens 3
    ./target/release/tensorlens serve --mock                               # the dashboard without a model

It listens on loopback only unless you pass `--host` together with `--api-key`. It needs about 45 GB of RAM.

## Building

    source ./env.sh      # if you use the project-local toolchain in .toolchain/
    cargo build --release

## Licence

Apache-2.0. See `NOTICE` for what this was checked against.

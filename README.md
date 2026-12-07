# tensorlens

An inference engine where looking inside the model is the main feature, not an afterthought.

Most engines fuse everything between input and output for speed, so the inside of the model is invisible while
it serves. tensorlens goes the other way: every step between layers is a named point that can be **watched**
(live, while tokens are generated) and **changed** (switch an expert off, scale a dimension, steer the residual
stream, run the loop fewer times) without restarting anything.

> **Status: early.** One model, two backends: a CPU reference (about 3 tokens/s) and CUDA (about 50 tokens/s
> on an RTX 5090, 36 with the lens drawn for every layer visit). See "What works".

## See it

All four recordings are the real engine serving Inkling 2 Mini on one RTX 5090, at real speed.

**Watch tokens go through the model.** Columns are tokens, rows are the 48 layer visits. Colour is the logit
lens: how much the model, stopped at that visit, already agrees with what it finally said. The answer shows up
at the end of each loop pass and settles in the last layers.

![the live lens](docs/lens.gif)

**Change it while it runs.** Steer the residual stream towards a token, run the loop once instead of three
times, take it all back. No restart, same weights.

![interventions](docs/interventions.gif)

**Drive it from Python.** Traces and activations come back as numpy arrays ([`python/`](python/README.md)).

![the Python client](docs/python.gif)

**Replace a GPU kernel.** Every step of the forward pass is a CUDA kernel in a source file. Write your own,
select it, and the running engine compiles it and uses it from the next token.

![swapping a kernel](docs/kernels.gif)

## The idea

- **Visits, sites, taps.** A model is a schedule of layer *visits* (a looped model runs some layers several
  times). Inside each visit there are *sites*: the residual stream entering it, what attention adds, what the
  MLP or the routed experts add. The engine reports on every site and accepts changes at every site.
- **One seam.** `crates/tl-api` defines the `Engine` trait and plain data types (`LensEvent`, `Intervention`,
  `KernelSlot`). The server, the dashboard and the tests only know that seam, so a backend can be replaced
  without touching them.
- **Standard checkpoints.** tensorlens reads the model's own safetensors files as published. It has no model
  format of its own and ships no quantised weights.
- **A reference backend first.** The CPU backend is written to be read and to be right. The CUDA backend is
  the same forward pass, mechanism for mechanism, and is checked against it.
- **Kernels are source.** On the GPU every step is one CUDA kernel in one readable file, compiled when the
  engine starts. Any of them can be replaced while the engine runs by a file you write.

## Layout

| path | what |
|---|---|
| `crates/tl-api` | the seam: `Engine` trait, lens events, interventions |
| `crates/tl-engine` | weights, quant decoding, tokenizer, the model, the CPU reference backend |
| `crates/tl-engine/src/cuda` | the CUDA backend: driver bindings, `kernels.cu`, the forward pass on the GPU |
| `kernels/` | an example replacement kernel |
| `crates/tl-server` | OpenAI-compatible HTTP API, live lens WebSocket, intervention API, a mock engine |
| `crates/tl-cli` | the `tensorlens` binary |
| `web/` | the dashboard (plain HTML/JS, embedded in the binary, no network requests) |
| `python/` | the Python client: traces and activations as numpy arrays, interventions, kernels |
| `tools/demos` | how the recordings in this README are made |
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
- **Swappable kernels.** On the CPU, `matmul`, `expert_matmul` and `expert_decode` each have more than one
  implementation, switched at runtime from the dashboard or `POST /lens/kernels`.
- **A GPU backend** (checked on an RTX 5090, driver 595, CUDA 13.2 runtime compiler). The whole model sits in
  19.6 GiB of GPU memory: the routed experts stay in the 4- and 8-bit form the checkpoint stores and are
  decoded inside the product. 51 tokens/s generating with every visit traced, 36 with a top-5 logit lens at all
  48 visits, 167 tokens/s reading a prompt.
  - *It is the same model.* Each GPU kernel mirrors one function of the CPU reference. Given the CPU's own
    expert inputs, the GPU experts reproduce the CPU's outputs at every visit (cosine 1.0000000), and the first
    four visits of a full forward agree to six decimals. After that the two drift apart exactly as the CPU
    drifts from the oracle (the activation quantiser turns a last-bit difference into a different 4-bit code);
    against the oracle the GPU scores like the CPU (next-token KL <= 0.005, the same top tokens except where
    the oracle's own top two are within one rounding step).
  - *Interventions run in GPU memory.* The same ablations, scalings, steering and loop changes, applied by
    kernels to the activations where they live. The engine tests pass on both backends.
  - *Every kernel is a slot.* All 26 kernels are listed in the dashboard. Drop `<slot>.<variant>.cu` into the
    folder given by `--kernel-dir`, select it, and it is compiled and takes over between two tokens; select it
    again after an edit to recompile; `builtin` puts the original back. A file that does not compile is
    refused with the compiler's message and the running kernel stays. `kernels/matmul_nt.plain.cu` is an
    example.
- **An OpenAI-compatible endpoint** (`/v1/chat/completions`, `/v1/completions`, streaming). With
  `"lens": {"trace": true}` in the request, the response carries the trace of every token.
- **A Python client** (`python/`): `tensorlens.connect().generate(...)` returns the text with per-visit
  norms, routed experts and the lens as numpy arrays; interventions are context managers.


## What does not work yet

- **The GPU backend is not tuned.** The kernels are written to be read; a tuned engine serves this model
  several times faster. Reading long prompts is limited by the expert products (167 tokens/s).
- **Weights cannot be edited in place yet.** Activations can be changed at every site and kernels replaced,
  but there is no API yet to overwrite a weight tensor in GPU memory.
- The CPU reference is slow: about 3 tokens/s generating, 9 tokens/s reading a prompt.
- A replacement kernel is trusted code: it must take the built-in kernel's parameters, and nothing checks
  that it does. Kernel files are only ever read from the folder the operator names at start-up.
- Text only (no vision tower), no draft head, one request at a time, context capped at 8192.
- Special-token text typed inside a chat message is tokenised as control tokens.
- One model. Attention patterns are not exposed yet, and there is no activation patching between two prompts.
- Python code cannot run inside a forward pass (no custom hooks): the client drives the engine's own
  interventions over HTTP.

## Running

    cargo build --release
    ./target/release/tensorlens serve --model /path/to/Inkling-2-Mini      # dashboard on http://127.0.0.1:8090
    ./target/release/tensorlens generate --model /path/to/Inkling-2-Mini "The capital of France is" --lens 3
    ./target/release/tensorlens serve --mock                               # the dashboard without a model

It listens on loopback only unless you pass `--host` together with `--api-key`.

`--backend auto|cpu|cuda` picks where the model runs (auto: the GPU when one can be opened). The CPU backend
needs about 45 GB of RAM. The CUDA backend needs about 20 GB of GPU memory, 8 GB of RAM, an NVIDIA driver, and
the CUDA runtime compiler: `libnvrtc.so` and `libnvrtc-builtins.so` from a CUDA 12 or 13 toolkit, on the
loader path or in the folder named by `TL_CUDA_LIB_DIR`. Nothing CUDA is needed to build.

    TL_CUDA_LIB_DIR=/usr/local/cuda/lib64 ./target/release/tensorlens serve --model /path/to/Inkling-2-Mini \
        --kernel-dir kernels

`TL_CUDA_PROFILE=1` prints the GPU time of each stage after a request.

## Building

    source ./env.sh      # if you use the project-local toolchain in .toolchain/
    cargo build --release

## Licence

Apache-2.0. See `NOTICE` for what this was checked against.

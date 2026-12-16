<p><img src="docs/logo-wordmark.svg" alt="TensorLens" width="420"></p>

An inference engine where looking inside the model is the main feature, not an afterthought.

Most engines fuse everything between input and output for speed, so the inside of the model is invisible while
it serves. TensorLens goes the other way: every step between layers is a named point that can be **watched**
(live, while tokens are generated) and **changed** (switch an expert off, scale a dimension, steer the residual
stream, run the loop fewer times) without restarting anything.

![the model in 3D: a token travelling through Pythia-1.4b](docs/model3d.gif)

Type `tensorlens` and the engine starts with its dashboard drawn in the terminal; the same engine serves the
web dashboard on a local port. One engine, one API, two ways to look at it.

> **Status: early.** The focus is interpretability research on small models, not serving every model. Pythia
> (the default, fetched on first run) and GPT-2 run on the CPU with subtitles (what each layer wrote, read
> as words), attention patterns, head ablation, activation and path patching, attribution, probes, steering
> and sparse autoencoder features. Inkling 2 Mini runs on a CPU reference (about 3 tokens/s) or CUDA (about 50 tokens/s on
> an RTX 5090, 36 with the lens drawn for every layer visit). See "What works".

## See it

### A small research model on a laptop

These recordings are the real engine serving Pythia-1.4b on a CPU (the default model of `serve`), at real speed
apart from one cut that the caption names.

**The model in 3D.** The model laid out left to right as it runs: the token coming in, its embedding, one
plate of light per layer, the output head and the token that came next. Each plate is a field of dots, attention
on top and the MLP below, and the more a part wrote for this token the more of its dots are lit; the threads
between plates are the residual stream. Under each plate is the logit lens. Beside it, the token inspector shows
what each layer wrote, the lens where the token is, and the next-token probabilities. Play, step, turn it, point
at a plate, click to pin it everywhere else. Plain WebGL, no library. It is the first panel of the dashboard
and the recording at the top of this page.

**Subtitles: what was written, as words.** Under the 3D view, one row per token as the model reads or
produces it, and on it the words its layers wrote into that token's stream: what each layer's attention and
MLP added, read through the model's own output head. After "The Louvre is in the city of", the token " is"
carries " museum" (written by attention in layer 16), " France" (17), " gallery" (18) and " Paris" (19),
before the model says " Paris". A gold edge marks the write that named the token that came next. A click
on a token digs: every layer of it opens beside the rows, with all the tokens each of its writes raised.

![subtitles: the words each layer of Pythia-1.4b wrote into every token](docs/subtitles.gif)

**The lens, and what the model finally says.** Pin a token at a layer: the lens candidates are the state
entering that layer, read early; the output choices under them are what the model says after its last layer.
Here " Paris" appears in the lens at layer 16, is buried again by layers 21 and 22, and is brought back by the
last layer.

![the lens on Pythia](docs/pythia-lens.gif)

**Where it looks, and which activations carry the answer.** The attention panel shows what one token read,
head by head. The patching panel takes one activation from "The capital of France is", puts it into "The
capital of Italy is", and measures how far the answer moves from " Rome" to " Paris": the country stays on its
own token until layer 15, and one head, 7 in layer 15, carries 44% of it to the last token.

![attention and patching](docs/circuits.gif)

**More than one way to look.** The stream follows one token through the layers as circles the data flows
through, and the neurons panel shows the strongest neurons of every layer for that token. Click a neuron to
follow it across all the layers; ablate a neuron or a whole layer with a click.

![the stream and the neurons](docs/views.gif)

**Where the weights are, and what everything means.** The parameters panel splits the model's size between its
parts and its layers, from the checkpoint's own tensors. The field guide (`?`, or the button at the top) has a
short tour, a page for every panel and a glossary; every panel heading has an `i` with the same words.

### The same engine in a terminal

`tensorlens` with no verb draws the dashboard as text, where the command was typed. These pictures are that
dashboard on Pythia-1.4b: the bytes it writes to a terminal were read by Ghostty's terminal emulator
([libghostty-vt](https://github.com/ghostty-org/ghostty)), and what the emulator had on its screen was saved.

**Subtitles, and every layer of a token.** On the left, each token with the words its layers wrote into it,
blue for attention and violet for the MLP, the layer as a small number, gold for the token that came next. On
the right, the token under the cursor layer by layer. The cursor is on " is" at layer 19, where attention
writes " Paris".

![the terminal dashboard: subtitles of Pythia-1.4b and every layer of one token](docs/terminal-subtitles.svg)

**Token flow.** One row per token, one cell per layer, coloured by how sure the logit lens is there (`m`
colours it by the size of the stream, or of what attention or the MLP wrote). Beside it, the cell under the
cursor: the lens, what the layer's attention and MLP wrote, and what the model says comes next. A model of a
few layers leaves room to write the lens's first token in every cell.

![the terminal dashboard: the token flow of Pythia-1.4b](docs/terminal-flow.svg)

### A larger model on a GPU

These four recordings are the real engine serving Inkling 2 Mini on one RTX 5090, at real speed. The two of
the dashboard were made before it took the colours of the 3D view.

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
- **Standard checkpoints.** TensorLens reads the model's own safetensors files as published. It has no model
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
| `crates/tl-engine/src/dense` | the forward pass Pythia and GPT-2 share, its backward pass, and what is built on them: patching, path patching, attribution, capture, sparse autoencoders |
| `crates/tl-engine/src/pythia`, `gpt2` | the two families: reading a config and loading weights |
| `crates/tl-engine/src/cuda` | the CUDA backend: driver bindings, `kernels.cu`, the forward pass on the GPU |
| `kernels/` | an example replacement kernel |
| `crates/tl-server` | OpenAI-compatible HTTP API, live lens WebSocket, intervention API, a mock engine |
| `crates/tl-tui` | the terminal dashboard: the same API as the web one, called in the engine's own process |
| `crates/tl-tui/src/ghostty.rs` | what the terminal dashboard writes, replayed through Ghostty's emulator (libghostty-vt) for tests and pictures |
| `tools/ghostty` | the Zig that builds libghostty-vt, wrapped for Macs whose SDK it cannot read |
| `crates/tl-cli` | the `tensorlens` binary |
| `web/` | the dashboard (plain HTML/JS, embedded in the binary, no network requests) |
| `web/subtitles.js` | its subtitles panel: what each layer wrote into every token, as words |
| `web/circuits.js` | its panels for attention, attribution, patching, the circuit graph, prompt sets, probes, steering and features |
| `python/` | the Python client: traces and activations as numpy arrays, interventions, kernels |
| `tools/demos` | how the recordings in this README are made |
| `tests/fixtures/oracle` | reference activations from an independent implementation |
| `tools/make_oracle.py` | how those fixtures were made |
| `tests/fixtures/pythia-*`, `gpt2` | activations, attention weights and logits from Hugging Face transformers |
| `tests/fixtures/gpt2-tiny` | a small GPT-2 with random weights, and the same from transformers for it |
| `tools/make_dense_oracle.py` | how those fixtures were made |

## Models

**[Pythia](https://github.com/EleutherAI/pythia)** (EleutherAI, Apache-2.0) is the default: the small
GPT-NeoX models much interpretability work is done on. `tensorlens serve` with no `--model` fetches
`pythia-1.4b` (2.9 GB) on first run, and `generate` and `inspect` the much smaller `pythia-70m` (168 MB);
`--model pythia-70m`, `-160m`, `-410m`, `-1b`, `-2.8b`, `-6.9b` and `-12b` are known too (the CPU holds weights as f32: about 4 bytes of memory per parameter, so 48 GB for the largest). A download
comes from Hugging Face at a pinned revision, is checked against SHA-256 sums compiled into the binary, and is
kept in `~/.cache/tensorlens` (or `$TENSORLENS_HOME`). `TENSORLENS_OFFLINE=1` forbids downloading. Pythia has
no experts, no loop and no chat format: it continues text.

**[GPT-2](https://huggingface.co/openai-community/gpt2)** (OpenAI, MIT): the model most published circuits
were found in. `--model gpt2` fetches GPT-2 small (124M parameters, 548 MB) the same way, pinned and checked,
and so does choosing it in the dashboard, where it is always in the list;
the larger sizes load from a folder with their files. It shares Pythia's forward pass and everything that
comes with it. Like Pythia it has no chat format: it continues text. `--sae gpt2-res-jb-0` to
`gpt2-res-jb-11` fetch [Joseph Bloom's sparse autoencoders](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted)
(MIT, 151 MB each) for the stream entering each layer, into `sae/` in the model's folder.

**[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**: a looped mixture-of-experts
transformer (24 layers, the 12 core layers run three times, 128 routed experts per layer, 8 per token). A loop
is a good thing to look inside: the same weights visit each token three times.

## What works

Pythia, checked on an Apple M5 Max:

- **It is the published model.** Against Hugging Face transformers on the same weights
  (`tests/fixtures/pythia-70m`, `pythia-160m`): the residual stream, attention output and MLP output of every
  layer agree to a relative error below 3e-3 (both sides compute in f32; the difference is rounding order),
  the top token agrees at every position, and 24 greedy tokens are identical on three prompts.
  `cargo test --release -p tl-engine --test dense`.
- The lens, activation read-back, scaling a dimension or a sublayer and steering work as below; ablating an
  expert and changing loop passes are refused, since the model has neither. About 120 tokens/s for
  pythia-70m on the CPU.

The circuit tools, on Pythia and GPT-2 (checked on pythia-70m and pythia-160m):

- **Subtitles (the write lens).** The logit lens reads the stream; this reads what one layer added to it.
  With `"lens": {"writes": 4}` in a request (`lens.generate(..., writes=4)`, `generate --writes 4` on the
  command line, and the dashboard by itself), every layer visit of every token comes with the tokens its
  attention raised most and the tokens its MLP raised most, each with the logits the write added to it and
  how far it stands out: that logit over the spread of what the write added across the whole vocabulary.
  A write that is about a few tokens stands out; one that moves every logit a little does not, and that is
  what the writes of different layers are ranked by.
  - *How a write is read.* Like the stream by the final norm: centred, times the norm's gain, over the
    spread of the stream leaving the layer, then through the unembedding. Only that division depends on
    the rest of the stream, so a layer's two writes add up to the logit lens leaving the layer minus the
    lens entering it (checked on a small GPT-2 to 1e-4 of the largest logit).
  - *Over the usual write.* A sublayer adds much the same large vector on every token, and read as tokens
    that vector hides the rest: the last MLP of pythia-1.4b "writes" the same three rare word pieces
    everywhere. So a write is read as what it adds over that sublayer's mean write, measured once, the
    first time it is needed, on 400 tokens of the built-in corpus (6 s on pythia-1.4b, 0.2 s on
    pythia-70m). With that, the same MLP after "The capital of" writes " Guatem", " Nepal" and " Kazakh".
  - *In the dashboard* the subtitles panel keeps, for each token, the few writes that stand out most and
    shows them as words in the order the layers made them, blue from attention and violet from the MLP,
    with a gold edge on the write that named the token that came next. That write is always shown where
    there is one, as one more word: often it raised other tokens more, which is why the dashboard asks for
    the eight tokens each write raised most. Words only passes over tokens that are punctuation, spaces or
    bytes.
  - *Digging.* A click on a token or on one of its words pins that token at that layer and opens every
    layer of it beside the rows: one line per layer, the four tokens its attention raised most and the four
    its MLP raised most, the ones on the token's row in bold and the token that came next in gold wherever
    a write raised it. Another token clicked shows the same layer of its own. The cell detail lists both
    writes of the pinned cell in full.
  - *What it shows.* On pythia-1.4b, "The capital of France is": at " is", attention in layer 14 writes
    " city" and in layers 15 and 17 " French" and " France"; the first MLP writes "istic" and "ists"
    after " capital" and "ians" and "ienne" after " Paris".
  - *What it costs.* Two more passes over the vocabulary per layer, done as one product for all layers of
    a token. pythia-1.4b generates 25 tokens/s with nothing read, 11 with the lens the dashboard asks for,
    and 6.5 with the writes as well; pythia-70m 123, 79 and 50. The panel can switch it off.
- **Attention patterns.** For every layer and head, how much each token read from each earlier token, kept for
  the last request (`GET /lens/attention`, `lens.attention(visit)` as `[head, query, source]`). Against
  transformers the weights agree to 1e-2 on Pythia (its streams are large, so a last-bit difference moves a
  weight in the third decimal). The dashboard shows the pinned token's row for every head of its layer.
- **Heads.** One head can be scaled or switched off (`scale_head`, `lens.ablate_head(layer, head)`, or a click
  on the head's name in the dashboard). With a head off, the logits agree with transformers running the same
  ablation.
- **Patching.** `patch` replaces a site's activation at one token position by any vector. A sweep between two
  prompts runs inside the engine (`POST /lens/patch`, `lens.patching(source, target, answer, wrong)`): it runs
  the target once per cell with one activation taken from the source, for the stream, attention and MLP of
  every layer and position, and for every head. On pythia-70m, "The capital of France is" into "The capital of
  Italy is" takes 0.2 s for all four grids and shows the country at its own position until layer 2, then
  moving to the last position. A sweep agrees with the same patch done by hand through the interventions.
- **Attribution.** Direct logit attribution splits an answer's logit (or the difference between two
  answers) into what the embedding, every layer's attention and MLP, and every head pushed by what it wrote
  (`POST /lens/attribute`, `lens.attribution(prompt, answer, wrong)`). The parts add up to the logit the
  model computes. The dashboard shows it for the pinned token as a grid of layers by attention, MLP and
  heads; a click on a head switches it off. On pythia-1.4b, " Paris" after "The capital of France is" comes
  mostly from head 7 of layer 15 (+3.5 logits) and the last layer's MLP (+3.3). It is the direct effect only:
  a part that matters because a later part reads it shows up under the later part.
- **Prompt sets.** Run many prompts and keep one activation of each: a site at the prompt's last token, at
  every layer (`POST /lens/capture`, `lens.capture(prompts)` as `[prompt, layer, hidden]`). The dashboard takes
  a list of labelled prompts and shows each as a dot on the two directions in which the set varies most,
  layer by layer: sixteen film reviews that all end in "Overall, the movie was" are one dot at layer 0 of
  pythia-1.4b, mixed at layer 10, and apart by label at layer 23.
- **Probes.** Give the prompts of a set two labels and a linear probe is fitted at every layer (ridge
  regression, `lens.probe(prompts, labels)`, or `labels` on `POST /lens/capture`). It reports how often each
  layer's probe is right about prompts held out of its fit, and the engine keeps the probes, so the last
  request can be read with one (`GET /lens/probe/scores`, `lens.probe_scores(layer, positions)`). In the
  dashboard the prompt-set panel draws that accuracy as a curve over the layers and colours the last
  generated text token by token. On the sixteen reviews, pythia-1.4b goes from a coin toss at layer 0 to 94%
  at layer 9. A probe that works shows the label is readable, not that the model uses it.
- **Attribution patching.** The same grids, estimated instead of measured: the change in each activation
  times the gradient of the metric on the target run, from two forward passes and one backward pass
  whatever the number of cells (`"method": "estimate"` on `POST /lens/patch`, `lens.patching(...,
  estimate=True)`). The engine has its own backward pass for this, checked against finite differences on
  Pythia and GPT-2. In the dashboard the estimate fills the patching panel at once and the exact grid
  replaces it when the sweep is done; the method switch shows either, or their difference, with the
  correlation between the two. On pythia-1.4b (France into Italy) the estimate takes 1.4 s against 41 s
  and follows the exact sweep at 0.99 on heads and on what attention wrote, 0.94 on what the MLPs wrote
  and 0.86 on the stream, where one patch moves the answer furthest and a straight line fits worst.
- **Path patching.** How the heads are wired, not only which matter: a sender head's output is swapped for
  the one it had on the source prompt along one path only, straight to the output or into one receiver
  head, with everything between held at the target run's values (`POST /lens/path`,
  `lens.path_patching(source, target, answer, wrong, receiver=(layer, head))`). The dashboard's circuit
  panel traces it as a graph: a column per layer, a dot per head, a line per path, weighted by how much of
  the gap between the prompts it closes; click a head to trace what feeds it. On GPT-2 small with "When Mary
  and John went to the store, John gave a drink to" it draws the published indirect-object circuit: heads
  9.9 and 9.6 write " Mary" to the output and 10.7 writes against it, and 8.10, 8.6, 7.9 and 7.3
  feed 9.9. A sweep into one receiver takes half a second. Everything between a sender and its receiver is
  held at the target run's values, MLPs included: a path is the direct one only.
- **Sparse autoencoder features.** A dictionary of features for one layer's activation, each standing for
  one thing where a neuron mixes several. `serve --model gpt2 --sae gpt2-res-jb-8` fetches a published one
  (Joseph Bloom's residual-stream autoencoders for GPT-2 small, 24,576 features per layer, layers 0 to 11,
  pinned and checked like the models); your own, in the SAELens layout, go under `sae/` in the model's
  folder. `GET /lens/features` (`lens.features(position)`) lists the features firing on a token of the last
  request, `GET /lens/feature` (`lens.feature(id)`) says what one does: the tokens its direction pushes and
  the texts of a small built-in corpus it fires on most. `scale_feature` and `steer_feature` are
  interventions like the others (`lens.ablate_feature(id)`, `lens.steer_feature(id, scale)`). The
  dashboard's features panel shows all of this for the pinned token, with remove and steer on each feature.
  On GPT-2 small at layer 8 the dictionary rebuilds 93% of an activation from 63 features on average;
  feature 1442 fires on "capital" and "city", and adding 60 of it turns "I went for a walk and saw a lot of
  people" into "saw a city, but it was not a city".
- **Contrast steering.** The same labelled set gives a direction at every layer: the mean activation of one
  label's prompts minus the other's. `POST /lens/steer/compare` (`lens.steer_compare(prompt, layer,
  strength)`) continues a text without and with that direction added at every token, both greedily, and
  removes it again; `GET /lens/contrast` (`lens.contrast_vector(layer)`) hands out the vector. In the dashboard
  the prompt-set panel has a strength slider with the plain and the steered continuation side by side, and
  Keep makes the steering one of the active changes. On the reviews at layer 14 of pythia-1.4b, "I just
  watched the new film and I think it was" continues "a good film" plain, "a bad idea" at strength 4 and "a
  great movie" at -4.
- **Logits.** The logits of any tokens at any position of the last request (`POST /lens/logits`,
  `lens.logits(position, [" Paris", " Rome"])`), which is what a logit difference is measured with.

GPT-2:

- **It is the published model.** Against transformers on the same weights (`tests/fixtures/gpt2`): every site
  of every layer agrees to a relative error below 2e-5, every attention weight to 3e-5, the top token agrees
  at every position, a head ablation gives the same logits, and 24 greedy tokens are identical on three
  prompts. A small GPT-2 with random weights (`tests/fixtures/gpt2-tiny`) is checked the same way and needs no
  download, so the GPT-2 pass is always tested.
- **A published circuit shows up.** Indirect object identification (Wang et al., 2022) on "When Mary and John
  went to the store, John gave a drink to": the model answers " Mary"; from the last token, heads 9.9, 9.6 and
  10.0 (the paper's name movers) read " Mary"; and a patching sweep against the same sentence with "Mary gave"
  ranks heads 8.10, 7.3, 7.9 and 8.6 (its S-inhibition heads) and 5.5 (induction) highest, with 10.7 (a
  negative name mover) pushing the other way. The sweep takes about 5 s.

Inkling 2 Mini as published, checked on an Apple M5 Max (CPU only):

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
- **Several models, one server.** The dashboard's model selector (`GET`/`POST /lens/models`,
  `lens.select_model(...)` in Python) lists every `--model` given, the models already fetched, and GPT-2
  small, which is fetched the first time it is chosen (548 MB; not offered with `TENSORLENS_OFFLINE=1`).
  Models stay in memory while it lasts, so
  switching back is instant; when a model that is not loaded would not fit in free memory, the least recently
  used ones are unloaded first. Main memory is measured (Linux and macOS); GPU memory is not, so a load that
  fails is retried once with every other model unloaded.
- **The model's own settings.** `/lens/info` lists the settings a model's chat format takes, read from its
  template. For Inkling that is `reasoning_effort` (`none` to `max`): send it with a chat request, or pick it
  in the dashboard. A setting the model does not have is refused.
- **A Python client** (`python/`): `tensorlens.connect().generate(...)` returns the text with per-visit
  norms, routed experts and the lens as numpy arrays; interventions are context managers.


## What does not work yet

- **The terminal dashboard has six of the web dashboard's panels.** Token flow, subtitles, attention,
  attribution, patching and the list of changes are there. The 3D view, the neurons, sparse autoencoder
  features, path patching and the circuit graph, prompt sets with probes and steering, the parameters map,
  the kernels and the field guide are in the web dashboard only, which the same `tensorlens` serves.
- **The GPU backend is not tuned.** The kernels are written to be read; a tuned engine serves this model
  several times faster. Reading long prompts is limited by the expert products (167 tokens/s).
- **Weights cannot be edited in place yet.** Activations can be changed at every site and kernels replaced,
  but there is no API yet to overwrite a weight tensor in GPU memory.
- The CPU reference is slow: about 3 tokens/s generating, 9 tokens/s reading a prompt.
- A replacement kernel is trusted code: it must take the built-in kernel's parameters, and nothing checks
  that it does. Kernel files are only ever read from the folder the operator names at start-up.
- Text only (no vision tower), no draft head, one request at a time, context capped at 8192.
- Special-token text typed inside a chat message is tokenised as control tokens.
- Pythia and GPT-2 run on the CPU only (the GPU backend knows Inkling), and only their `matmul` kernel is a
  slot.
- The subtitles are a reading, not what the model means. A write shows only if it already looks like
  output tokens: the early layers mostly do not, and pythia-70m hardly reads at all. The first token of a
  text reads as noise, and so does a token the model treats as the start of one. What is written to be
  read by a later layer in some other form is invisible here; sparse autoencoder features would name it,
  and the panel does not use them yet. The usual write is measured on the plain model, so with an
  intervention on, a write is still read over what the unchanged model usually writes.
- Subtitles, attention patterns, head ablation, patching, attribution, prompt sets, probes, steering from a
  contrast, path patching and features are for Pythia and GPT-2; Inkling refuses them. Attribution is the direct
  effect only.
- The fetchable sparse autoencoders are for GPT-2 small only, and only the standard ReLU kind loads. The
  texts a feature "fires most on" come from 182 built-in sentences, which is thin for a rare feature.
- Attribution patching refuses to run while a feature is scaled or removed; the exact sweep still works.
  Path patching treats a receiver head as a whole (it does not tell its queries, keys and values apart)
  and has heads only as senders.
- An exact patching sweep or a circuit trace cannot be stopped once it runs, and the engine does one job at
  a time: a sweep that would take more than about a quarter of an hour is refused. Path patching does not
  pass a sender's change through interventions on the stream between it and its receiver.
- A sparse autoencoder in a model's `sae/` folder is trusted to belong to that model. How much of an
  activation the features rebuild is 1 − the squared error over the squared size of the centred
  activation at that token, which is not SAELens's explained variance over a batch.
- `stop` in the OpenAI routes cuts a finished answer and is refused with `stream: true`; `n` must be 1.
- The recordings above do not show the panels for attribution, prompt sets, probes, steering, features or
  the circuit graph yet.
- A patching sweep reads at most 256 tokens, and attention weights are kept for the first positions of a long
  request only (256 MiB of them). Activations are read back as 16-bit floats, so a patch done by hand
  through `patch` differs from the engine's own sweep in the third digit.
- Python code cannot run inside a forward pass (no custom hooks): the client drives the engine's own
  interventions over HTTP.

## Roadmap

The first roadmap is built: direct logit attribution, prompt sets, linear probes, contrast steering,
attribution patching, sparse autoencoder features and path patching, each with its view in the dashboard.
What is not there yet:

- Subtitles from sparse autoencoder features: for each feature that fires on a token, which layer's write
  put it there, shown by the feature's name instead of by output tokens. That needs names for the features.
- Autoencoders for the Pythia models, and kinds other than the standard ReLU one (JumpReLU, top-k,
  transcoders).
- Path patching that tells a receiver's queries, keys and values apart, and MLPs as senders.
- A gradient through a scaled feature, so that attribution patching works while one is active.
- A larger corpus for the features' examples, or your own.

## Running

    cargo build --release
    ./target/release/tensorlens                                            # pythia-1.4b, dashboard in this terminal and on http://127.0.0.1:8090
    ./target/release/tensorlens --model pythia-70m                         # any option of serve
    ./target/release/tensorlens --web                                      # no terminal dashboard: the same as serve
    ./target/release/tensorlens serve                                      # pythia-1.4b, dashboard on http://127.0.0.1:8090
    ./target/release/tensorlens serve --model pythia-70m                   # the smallest, under 1 GB of RAM
    ./target/release/tensorlens serve --model gpt2                         # GPT-2 small, fetched on first use
    ./target/release/tensorlens serve --model gpt2 --sae gpt2-res-jb-8     # with a sparse autoencoder for layer 8
    ./target/release/tensorlens serve --model /path/to/Inkling-2-Mini
    ./target/release/tensorlens serve --model /path/to/Inkling-2-Mini --model pythia-160m   # choose in the dashboard
    ./target/release/tensorlens generate --model /path/to/Inkling-2-Mini "The capital of France is" --lens 3
    ./target/release/tensorlens generate --model pythia-1.4b "The Eiffel Tower is in the city of" --writes 3   # what each layer wrote
    ./target/release/tensorlens serve --mock                               # the dashboard without a model

To type `tensorlens` and nothing else, link the binary into a folder that is on your `PATH`:

    ln -s "$PWD/target/release/tensorlens" ~/.local/bin/tensorlens

The binary is all there is to it: the dashboards are inside it, and `env.sh` is only for building. The
link follows the build, so `cargo build --release` is also how the command is updated.

It listens on this machine only, and nothing has to be set up: open the address in a browser. To use it from
another machine, forward the port (`ssh -L 8090:127.0.0.1:8090 that-machine`); `tensorlens serve --help` lists
the options for serving on a network.

**The terminal dashboard.** `tensorlens` alone loads the model, then takes the screen. Type a prompt and
press Enter; Esc leaves the prompt for the view, `i` goes back to it.

| keys | what |
|---|---|
| `1` to `6`, Tab | Token flow, Subtitles, Attention, Attribution, Patching, Changes |
| arrows, or `h` `j` `k` `l` | the cursor: up and down over tokens, left and right over layers. Every view shows the cell it is on |
| `n` | how many tokens to generate: type the number, then Enter (ctrl+n while typing the prompt). 1 to 256 |
| `[` `]` | eight tokens fewer, eight more |
| `w` | the write lens on or off (the subtitles need it; a request without it is faster) |
| `o` | the list of models: the ones `--model` named, the ones already fetched, and GPT-2 |
| `m` | Token flow: what the cells are coloured by |
| `z` `Z` | Token flow: silence the attention or the MLP of the cursor's layer |
| `p` `a` `-` `+` | Subtitles: which sublayer, every token or words only, words per token |
| `,` `.` `x` | Attention and Attribution: choose a head, switch it off |
| `e` `s` `m` | Patching: fill in the two prompts and the answer, another site, exact or estimated |
| `d` `c` | Changes: remove one, remove all |
| `?` | all of the above |
| `q`, ctrl+c | quit; the engine stops with the dashboard |

**The mouse does the same.** A click on a tab opens the view. A click on a token, a cell of a grid, a layer, a
head or a word of the subtitles puts the cursor there, and dragging moves it along. The wheel walks the
tokens, and the layers when it is over a list of layers. Every key named on the bottom line is pressed by a
click on its name, so are `‹` and `›` around the number of tokens and "write lens on" under the prompt (a
click on the number itself and it can be typed), and
the model's name at the top opens the list of models (a click chooses one, a second click switches to it).
A click on the prompt takes the keyboard back to it. Since the mouse now belongs to the dashboard, the
terminal selects text only with a modifier held: shift in Ghostty and most others, option in iTerm, fn in
Terminal.

A change made here (a head switched off, a layer silenced) is the engine's: it applies to requests from the
web dashboard and the Python client too, and theirs are listed here. A request from any client is drawn as it
runs. If the port is taken, the dashboard still opens and says that this engine is not served over HTTP.
While the dashboard has the screen, what the engine would print goes to a log file in the temporary folder.
With no terminal to draw on (a pipe, a service), `tensorlens` alone does what `tensorlens serve` does.

Pythia and GPT-2 need nothing but a CPU: `pythia-70m` runs in under 1 GB of RAM, `pythia-1.4b` in about 6 GB.

`--backend auto|cpu|cuda` is for Inkling 2 Mini and picks where it runs (auto: the GPU when one can be
opened). Its CPU backend needs about 45 GB of RAM. Its CUDA backend needs about 20 GB of GPU memory, 8 GB of RAM, an NVIDIA driver, and
the CUDA runtime compiler: `libnvrtc.so` and `libnvrtc-builtins.so` from a CUDA 12 or 13 toolkit, on the
loader path or in the folder named by `TL_CUDA_LIB_DIR`. Nothing CUDA is needed to build.

    TL_CUDA_LIB_DIR=/usr/local/cuda/lib64 ./target/release/tensorlens serve --model /path/to/Inkling-2-Mini \
        --kernel-dir kernels

`TL_CUDA_PROFILE=1` prints the GPU time of each stage after a request.

## Building

    source ./env.sh      # if you use the project-local toolchain in .toolchain/
    cargo build --release

**The terminal dashboard through Ghostty's emulator.** The dashboard's tests read the cells it draws. A
second set reads the bytes: what the dashboard writes is given to libghostty-vt, the terminal emulation
library of Ghostty, and the screen the emulator ends up with is compared with the one that was meant, cell
by cell, text and colours, through every view and the partial redraws between them. That needs Zig, which
builds libghostty-vt from Ghostty's source (cloned at the commit the `libghostty-vt-sys` crate pins, on the
first build):

    # Zig 0.15.2 from https://ziglang.org/download/, unpacked as .toolchain/zig
    source ./env.sh
    cargo test -p tl-tui --features ghostty
    cargo run --release -p tl-tui --features ghostty --example screenshot -- \
        --model ~/.cache/tensorlens/models/pythia-1.4b --prompt "The Louvre is in the city of" \
        --max-tokens 6 --keys "<esc>2" --out docs/terminal-subtitles.svg

`env.sh` puts `tools/ghostty/zig` on the path as `zig`. On Linux it is Zig; on a Mac whose SDK Zig 0.15
cannot link against (macOS 26 and later) it gives Zig a stand-in SDK first, and the script says how. Nothing
of this is needed to build or run `tensorlens`: without the `ghostty` feature there is no Zig and no C.

## Licence

Apache-2.0. See `NOTICE` for what this was checked against.

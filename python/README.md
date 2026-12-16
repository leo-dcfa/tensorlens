# TensorLens for Python

A small client for a running TensorLens engine. The engine does the work (in Rust and CUDA); this package
speaks its HTTP API and hands back numpy arrays. It needs Python 3.9+ and numpy, nothing else.

    pip install ./python                  # from the repository root
    tensorlens serve --model /path/to/model      # the engine, in another terminal

The numbers in the examples belong to the model they were run on: the first two blocks to Inkling 2 Mini
(24 layers visited 48 times, with experts and a loop), the circuits block to `pythia-1.4b` (24 layers, 16
heads) and GPT-2 small (12 layers, 12 heads). On a smaller model, name layers and visits it has:
`lens.info` and `lens.visits` say which.

```python
import tensorlens

lens = tensorlens.connect()               # http://127.0.0.1:8090; api_key="..." for a remote engine
run = lens.generate("The capital of France is", max_tokens=8)

run.text                                  # ' Paris.\n\nA. Simple\nB'
run.tokens                                # the token read at each position
run.resid_norm                            # [position, visit] norm of the residual stream
run.attn_norm, run.mlp_norm               # what attention and the experts added
ids, weights = run.experts                # [position, visit, k] routed experts
run.lens(position=4, visit=47)            # [(' Paris', 0.62), (' the', 0.06), ...]
run.lens_prob()                           # [position, visit] probability of the token that came next
run.decided_at()                          # first visit whose top lens candidate is the next token

run = lens.generate("The Eiffel Tower is in the city of", max_tokens=1, writes=4)   # Pythia and GPT-2
run.writes(position=5, visit=17)          # {'attention': [(' France', 2.7, 16.5), ...], 'mlp': [...]}
run.subtitles()                           # per token, the writes that stand out most, in layer order

lens.activation(visit=20, position=4)     # any activation of the last request: float32 [hidden_size]
lens.activations(position=4)              # [visit, hidden_size]
```

Changing the model while it runs. Each call returns a handle; use it as a context manager, or call
`remove()`:

```python
with lens.steer(layer=20, towards=" London", scale=16):
    lens.generate("The capital of France is").text      # ' London. London is the capital of London...'

lens.ablate_expert(layer=7, expert=42)
lens.scale_dim(layer=3, dim=100, factor=0.0, site="attn_out")
lens.scale_sublayer(layer=21, site="mlp_out", factor=0.0)
lens.steer(layer=12, towards=my_vector, scale=2.0)      # your own direction, length hidden_size
lens.loop_passes(1)                                     # run the looped core once
lens.clear()
```

Circuits, on the models that offer them (Pythia and GPT-2; `lens.info["features"]` says):

```python
lens.generate("The capital of France is", max_tokens=1)
lens.attention(visit=3)                   # [head, query, source]: who read from whom in layer 3
lens.attention(visit=3, position=4)       # one token's row: [head, source]
lens.logits(4, [" Paris", " Rome"])       # the model's logits for those tokens at position 4

with lens.ablate_head(layer=3, head=1):   # or lens.scale_head(3, 1, 0.5)
    lens.generate("The capital of France is", max_tokens=1)

result = lens.patching("The capital of France is", "The capital of Italy is", " Paris", " Rome")
result.restored("resid_pre")              # [layer, position]: 0 = no effect, 1 = the source's answer is back
result.restored("head")                   # [layer, head], each head patched at every position
result.top("head")                        # [(layer, head, restored), ...] strongest first
fast = lens.patching("The capital of France is", "The capital of Italy is", " Paris", " Rome",
                     estimate=True)       # attribution patching: the same grids from one backward pass

direct = lens.path_patching(clean, corrupted, " Mary", " John")              # [layer, head]: straight to the output
into = lens.path_patching(clean, corrupted, " Mary", " John", receiver=(9, 9))   # through head 9 of layer 9

values = lens.activation(visit=3, position=3)             # from the run just made
with lens.patch(layer=3, position=3, values=values):      # the same patch, by hand
    lens.generate("The capital of Italy is", max_tokens=1)
```

A patching sweep takes two prompts with the same number of tokens. It runs the target once per cell with one
activation replaced by the source's, and measures the logit of the answer at the last position (minus the
logit of the other token, when given).

Direct logit attribution splits a logit, or the difference between two, into what each part of the model
pushed by what it wrote:

```python
result = lens.attribution("The capital of France is", " Paris", " Rome")
result                # Attribution(logit(' Paris') - logit(' Rome') = 7.27: embed +0.01, attention +7.84, ...)
result.top(3)         # [('15.7', 3.27), ('17.6', 1.56), ('15.3', 1.48)]: head 7 of layer 15, ...
result.heads          # [layer, head]; result.attn and result.mlp are per layer
```

A capture runs many prompts and keeps one activation of each, at the prompt's last token:

```python
x = lens.capture(["I loved it. The movie was", "I hated it. The movie was"])   # [prompt, layer, hidden]
x[:, 12]                                                  # every prompt at layer 12
lens.capture(prompts, site="mlp_out", layers=[4, 8])      # another site, some layers
```

A probe asks whether two labels can be told apart from those activations with a straight line, layer by
layer:

```python
probe = lens.probe(reviews, ["positive"] * 8 + ["negative"] * 8)
probe.accuracy                            # per layer, on prompts held out of the fit; 0.5 is a coin toss
run = lens.generate("The dessert was wonderful", max_tokens=4)
lens.probe_scores(probe.best_layer, run.prompt_tokens)    # that run read by the probe, token by token
```

The same call measures a steering direction at every layer, the second label's mean activation minus the
first's. Steering with it tests whether the model uses what the probe reads:

```python
plain, steered = lens.steer_compare("I think the film was", layer=14, strength=4)   # both greedy
vector = lens.contrast_vector(14)         # the direction itself, [hidden]
handle = lens.steer(14, vector, scale=4)  # keep it active for every later request
```

With a sparse autoencoder loaded (`serve --model gpt2 --sae gpt2-res-jb-8`), a token's activation reads as
a few features, and a feature can be removed or steered like any other intervention:

```python
run = lens.generate("The Eiffel Tower is in Paris, the capital of", max_tokens=1)
reading = lens.features(run.prompt_tokens - 1)     # the features firing on the last token, strongest first
top = reading["hits"][0]                           # feature, activation, promotes, examples
lens.feature(top["feature"])                       # what it pushes and the corpus texts it fires on most
with lens.ablate_feature(top["feature"]):          # or lens.steer_feature(id, scale)
    lens.generate("The Eiffel Tower is in Paris, the capital of", max_tokens=1)
```

Sites are `resid_pre` (the residual stream entering a layer), `attn_out` and `mlp_out`. A looped model visits
some layers several times: interventions name a *layer* (optionally `passes=[0, 2]`), traces and activations
name a *visit*; `lens.visits` lists which layer each visit runs.

Kernels and weights:

```python
lens.kernels()                            # on a GPU: {'matmul_nt': {'active': 'builtin', 'available': [...]}, ...}
lens.set_kernel("matmul_nt", "plain")     # compiled and swapped in between two tokens
lens.set_kernel("matmul", "reference")    # on the CPU there is one slot, with 'blocked' and 'reference'
lens.tensors(); lens.tensor_stats(name)
```

Also: `lens.chat("question")`, `lens.stream(prompt)` (text pieces as they are produced), `lens.tokenize(text)`,
`lens.info`.

Things to know:

- Interventions and kernel choices live in the engine, not in the client. They apply to every request the
  engine serves until removed.
- `activation` reads the engine's most recent request, so do not share an engine while you read activations.
- The engine runs one request at a time. Custom Python code cannot run in the middle of a forward pass: the
  interventions above are what the engine offers.

Tests run against the engine's built-in mock, and the circuit tests against `models/pythia-70m` when it is
there:

    cargo build --release
    PYTHONPATH=python/src python -m unittest discover python/tests

## Model settings

`lens.settings` lists the settings the loaded model's chat format takes. For a model with a thinking effort:

    lens.chat("What is 17 times 3?", reasoning_effort="low")

They apply to chat requests; a setting the model does not have raises `TensorlensError`.

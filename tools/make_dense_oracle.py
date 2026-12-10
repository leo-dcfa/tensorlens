"""Make oracle fixtures for tensorlens' dense forward pass (Pythia / GPT-NeoX and GPT-2) from Hugging Face
transformers.

Runs a checkpoint in float32 on the CPU and records, for a few prompts: the token ids, the residual stream
entering every layer, what attention and the MLP of every layer add, every head's attention weights, the final
normalised hidden state, the top logits at every position, a greedy continuation, and the top logits of the
last position with one head switched off.

    python tools/make_dense_oracle.py models/pythia-70m tests/fixtures/pythia-70m
    python tools/make_dense_oracle.py models/gpt2 tests/fixtures/gpt2

With --tiny it first writes a small GPT-2 with random weights into the output folder and records that, so the
GPT-2 forward pass can be checked without downloading anything:

    python tools/make_dense_oracle.py --tiny tests/fixtures/gpt2-tiny
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

PROMPTS = {
    "capital": "The capital of France is",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "story": "Once upon a time, in a small village by the sea, there lived an old fisherman who",
}
GREEDY_STEPS = 24
TOPK = 10
# The head switched off for the ablation record: (layer, head).
ABLATED = (1, 2)


def first(output):
    return output[0] if isinstance(output, tuple) else output


def make_tiny(out: Path) -> None:
    """A three-layer GPT-2 whose every parameter is random, so no term of the forward pass is zero."""
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=211, n_positions=64, n_embd=48, n_layer=3, n_head=4, bos_token_id=210, eos_token_id=210
    )
    model = GPT2LMHeadModel(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            noise = torch.randn_like(parameter) * 0.15
            # Layer norm gains stay near one, everything else is centred on zero.
            parameter.copy_(1.0 + noise if name.endswith(("ln_1.weight", "ln_2.weight", "ln_f.weight")) else noise)
    model.save_pretrained(out)
    (out / "generation_config.json").unlink(missing_ok=True)


def parts(model):
    """The family's layers, and for a layer: its attention module, its MLP and its output projection."""
    if model.config.model_type == "gpt_neox":
        return model.gpt_neox.layers, lambda l: (l.attention, l.mlp, l.attention.dense)
    if model.config.model_type == "gpt2":
        return model.transformer.h, lambda l: (l.attn, l.mlp, l.attn.c_proj)
    raise SystemExit(f"model_type {model.config.model_type!r} is not a family this script knows")


def top(logits):
    order = np.argsort(-logits)[:TOPK]
    return {"ids": order.tolist(), "logits": [float(logits[i]) for i in order]}


@torch.no_grad()
def main() -> None:
    args = sys.argv[1:]
    tiny = args[0] == "--tiny"
    if tiny:
        out = Path(args[1])
        out.mkdir(parents=True, exist_ok=True)
        make_tiny(out)
        ckpt = out
    else:
        ckpt, out = Path(args[0]), Path(args[1])
        out.mkdir(parents=True, exist_ok=True)
    # "eager" attention returns the weights; the fused implementation does not.
    model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.float32, attn_implementation="eager").eval()
    layers, split = parts(model)
    heads = model.config.num_attention_heads if hasattr(model.config, "num_attention_heads") else model.config.n_head
    head_size = model.config.hidden_size // heads
    captured = {}
    ablate = {"on": False}

    def zero_head(_module, inputs):
        if ablate["on"]:
            mixed = inputs[0].clone()
            mixed[..., ABLATED[1] * head_size : (ABLATED[1] + 1) * head_size] = 0.0
            return (mixed,)
        return None

    for index, layer in enumerate(layers):
        attention, mlp, projection = split(layer)
        attention.register_forward_hook(
            lambda _m, _i, o, index=index: captured.__setitem__(("attn", index), first(o)[0].numpy().copy())
        )
        mlp.register_forward_hook(
            lambda _m, _i, o, index=index: captured.__setitem__(("mlp", index), first(o)[0].numpy().copy())
        )
        if index == ABLATED[0]:
            projection.register_forward_pre_hook(zero_head)

    if tiny:
        generator = np.random.default_rng(0)
        prompts = {
            name: {"ids": generator.integers(0, model.config.vocab_size, size=length).tolist()}
            for name, length in (("short", 5), ("long", 23))
        }
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
        prompts = {
            name: {"text": text, "ids": tok.encode(text, add_special_tokens=False).ids}
            for name, text in PROMPTS.items()
        }
    index = {
        "model": ckpt.name,
        "made_with": f"transformers {transformers.__version__}, torch {torch.__version__}, float32, CPU",
        "layers": len(layers),
        "heads": heads,
        "ablated_head": {"layer": ABLATED[0], "head": ABLATED[1]},
        "prompts": {},
    }
    for name, entry in prompts.items():
        ids = entry["ids"]
        captured.clear()
        result = model(torch.tensor([ids]), output_hidden_states=True, output_attentions=True)
        states = [state[0].numpy() for state in result.hidden_states]
        resid = np.stack(states[: len(layers)])  # [layers, T, D]: the stream entering each layer
        attn = np.stack([captured[("attn", i)] for i in range(len(layers))])
        mlp = np.stack([captured[("mlp", i)] for i in range(len(layers))])
        pattern = np.stack([weights[0].numpy() for weights in result.attentions])  # [layers, heads, T, T]
        logits = result.logits[0].numpy()
        greedy, sequence = [], list(ids)
        for _ in range(GREEDY_STEPS):
            nxt = int(model(torch.tensor([sequence])).logits[0, -1].argmax())
            greedy.append(nxt)
            sequence.append(nxt)
        ablate["on"] = True
        ablated = model(torch.tensor([ids])).logits[0, -1].numpy()
        ablate["on"] = False
        # Both families report their last hidden state after the final norm.
        final = states[len(layers)]
        arrays = (("resid", resid), ("attn", attn), ("mlp", mlp), ("pattern", pattern), ("final", final))
        for kind, array in arrays:
            np.save(out / f"{name}.{kind}.npy", array.astype("<f4"))
        index["prompts"][name] = {
            **entry,
            "top": [top(logits[t]) for t in range(len(ids))],
            "greedy": greedy,
            "ablated_top": top(ablated),
        }
        print(name, len(ids), "tokens", resid.shape, pattern.shape)
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()

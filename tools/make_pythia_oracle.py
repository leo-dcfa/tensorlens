"""Make oracle fixtures for tensorlens' Pythia (GPT-NeoX) forward pass from Hugging Face transformers.

Runs the published checkpoint in float32 on the CPU and records, for a few prompts: the token ids, the residual
stream entering every layer, what attention and the MLP of every layer add, the final normalised hidden state, the
top logits at every position and a greedy continuation.

    python tools/make_pythia_oracle.py models/pythia-70m tests/fixtures/pythia-70m
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from transformers import GPTNeoXForCausalLM

PROMPTS = {
    "capital": "The capital of France is",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "story": "Once upon a time, in a small village by the sea, there lived an old fisherman who",
}
GREEDY_STEPS = 24
TOPK = 10


def first(output):
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def main() -> None:
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    model = GPTNeoXForCausalLM.from_pretrained(ckpt, torch_dtype=torch.float32).eval()
    tok = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
    layers = model.gpt_neox.layers
    captured = {}
    for index, layer in enumerate(layers):
        layer.attention.register_forward_hook(
            lambda _m, _i, o, index=index: captured.__setitem__(("attn", index), first(o)[0].numpy().copy())
        )
        layer.mlp.register_forward_hook(
            lambda _m, _i, o, index=index: captured.__setitem__(("mlp", index), first(o)[0].numpy().copy())
        )
    index = {
        "model": ckpt.name,
        "made_with": f"transformers {transformers.__version__}, torch {torch.__version__}, float32, CPU",
        "layers": len(layers),
        "prompts": {},
    }
    for name, text in PROMPTS.items():
        ids = tok.encode(text, add_special_tokens=False).ids
        captured.clear()
        result = model(torch.tensor([ids]), output_hidden_states=True)
        states = [state[0].numpy() for state in result.hidden_states]
        resid = np.stack(states[: len(layers)])  # [layers, T, D]: the stream entering each layer
        attn = np.stack([captured[("attn", i)] for i in range(len(layers))])
        mlp = np.stack([captured[("mlp", i)] for i in range(len(layers))])
        logits = result.logits[0].numpy()
        order = np.argsort(-logits, axis=-1)[:, :TOPK]
        top = [
            {"ids": order[t].tolist(), "logits": [float(logits[t, i]) for i in order[t]]}
            for t in range(len(ids))
        ]
        greedy, sequence = [], list(ids)
        for _ in range(GREEDY_STEPS):
            nxt = int(model(torch.tensor([sequence])).logits[0, -1].argmax())
            greedy.append(nxt)
            sequence.append(nxt)
        for kind, array in (("resid", resid), ("attn", attn), ("mlp", mlp), ("final", states[len(layers)])):
            np.save(out / f"{name}.{kind}.npy", array.astype("<f4"))
        index["prompts"][name] = {"text": text, "ids": ids, "top": top, "greedy": greedy}
        print(name, len(ids), "tokens", resid.shape, repr(tok.decode(greedy)))
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()

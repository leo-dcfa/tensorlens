"""Make oracle fixtures for tensorlens from an independent implementation of Inkling 2 Mini.

Runs MTPLX's MLX forward (Apache-2.0, https://github.com/youssofal/MTPLX) on the ORIGINAL checkpoint and records,
for a few raw-text prompts: the token ids, the residual stream entering every layer visit, the final hidden state,
the top logits at every position and a greedy continuation. Run with MTPLX's own Python on an Apple-silicon Mac:

    "<MTPLX runtime-venv>/bin/python" tools/make_oracle.py models/Inkling-2-Mini-b85c3cfa tests/fixtures/oracle
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from mtplx.models.inkling.model import load_target

PROMPTS = {
    "capital": "The capital of France is",
    "count": "1, 2, 3, 4, 5, 6,",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "story": "Once upon a time, in a small village by the sea, there lived an old fisherman who",
}
GREEDY_STEPS = 24
TOPK = 10


def main() -> None:
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    model, _vision, _config = load_target(ckpt)
    tok = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
    visits = len(model.visit_order)
    index = {"visit_order": list(model.visit_order), "prompts": {}}
    for name, text in PROMPTS.items():
        ids = tok.encode(text, add_special_tokens=False).ids
        cache = model.make_cache()
        hidden, caps = model.forward(mx.array([ids]), cache, None, tuple(range(visits + 1)))
        logits = model.head(hidden).astype(mx.float32)
        mx.eval(logits, *caps)
        resid = np.stack([np.array(c.astype(mx.float32))[0] for c in caps])  # [visits + 1, T, D]
        lg = np.array(logits)[0]  # [T, V]
        order = np.argsort(-lg, axis=-1)[:, :TOPK]
        top = [{"ids": order[t].tolist(), "logits": [float(lg[t, i]) for i in order[t]]} for t in range(len(ids))]
        greedy = []
        nxt = int(order[-1, 0])
        for _ in range(GREEDY_STEPS):
            greedy.append(nxt)
            h, _ = model.forward(mx.array([[nxt]]), cache, None, ())
            step = np.array(model.head(h).astype(mx.float32))[0, -1]
            nxt = int(step.argmax())
        np.save(out / f"{name}.resid.npy", resid.astype(np.float16))
        index["prompts"][name] = {
            "text": text,
            "ids": ids,
            "resid_file": f"{name}.resid.npy",
            "resid_shape": list(resid.shape),
            "resid_l2": np.linalg.norm(resid.astype(np.float64), axis=-1).round(4).tolist(),
            "top": top,
            "greedy_ids": greedy,
            "greedy_text": tok.decode(greedy, skip_special_tokens=False),
        }
        print(name, len(ids), "tokens ->", repr(index["prompts"][name]["greedy_text"]), flush=True)
    (out / "oracle.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()

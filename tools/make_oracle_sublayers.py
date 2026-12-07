"""Finer oracle for one prompt: what each sublayer produced in every layer visit.

Wraps the layers of MTPLX's MLX Inkling forward (see make_oracle.py) and records, per visit:
  attn      the attention sublayer's output, before the attention short convolution
  resid_mid the residual stream after the attention short convolution (and residual join)
  mlp_in    the normed input handed to the routed experts
  mlp       the routed experts' output, before the MLP short convolution
Each is saved as float16 [visits, T, D] in <out>/<name>.sub.<what>.npy.

    "<MTPLX runtime-venv>/bin/python" tools/make_oracle_sublayers.py models/Inkling-2-Mini-b85c3cfa tests/fixtures/oracle capital
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.models.inkling.model import load_target


class Tap:
    """Stands in for a callable submodule, forwarding everything and keeping what the call saw."""

    def __init__(self, inner, on_call):
        self._inner, self._on_call = inner, on_call

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, *args, **kwargs):
        out = self._inner(*args, **kwargs)
        self._on_call(args, out)
        return out


def main() -> None:
    ckpt, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    ids = json.loads((out / "oracle.json").read_text())["prompts"][name]["ids"]
    model, _vision, _config = load_target(ckpt)
    seen = {"attn": [], "resid_mid": [], "mlp_in": [], "mlp": []}
    for layer in model.layers:
        attention = layer.attention

        def tapped(*args, _inner=attention, **kwargs):
            result = _inner(*args, **kwargs)
            seen["attn"].append(result)
            return result

        layer.attention = tapped
        layer.convs[2] = Tap(layer.convs[2], lambda args, result: seen["resid_mid"].append(result))
        layer.experts = Tap(
            layer.experts, lambda args, result: (seen["mlp_in"].append(args[0]), seen["mlp"].append(result))
        )
    model.forward(mx.array([ids]), model.make_cache(), None, ())
    visits = len(model.visit_order)
    for what, arrays in seen.items():
        assert len(arrays) == visits, (what, len(arrays))
        stacked = np.stack([np.array(a.astype(mx.float32))[0] for a in arrays])
        np.save(out / f"{name}.sub.{what}.npy", stacked.astype(np.float16))
        print(what, stacked.shape, "l2 at visit 0:", np.linalg.norm(stacked[0], axis=-1).round(3).tolist())


if __name__ == "__main__":
    main()

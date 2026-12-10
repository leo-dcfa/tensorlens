"""Python client for a running tensorlens engine.

    import tensorlens
    lens = tensorlens.connect()                       # http://127.0.0.1:8090
    run = lens.generate("The capital of France is", max_tokens=8)
    run.text                                          # ' Paris.'
    run.resid_norm                                    # numpy [positions, visits]
    with lens.steer(layer=20, towards=" London", scale=8):
        lens.generate("The capital of France is").text

The engine does the work; this package speaks its HTTP API and hands back numpy arrays.
"""

from .client import Client, Handle, TensorlensError, connect
from .run import Attribution, Patching, Probe, Run

__all__ = ["Attribution", "Client", "Handle", "Patching", "Probe", "Run", "TensorlensError", "connect"]
__version__ = "0.0.1"

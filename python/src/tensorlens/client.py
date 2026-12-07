"""The HTTP client. Standard library and numpy only."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from .run import Run

SITES = ("resid_pre", "attn_out", "mlp_out")
Passes = Optional[Sequence[int]]


class TensorlensError(Exception):
    """The engine refused a request, or could not be reached."""

    def __init__(self, message: str, status: Optional[int] = None, kind: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.kind = kind


class Handle:
    """An active intervention. Remove it with ``remove()``, or use it as a context manager."""

    def __init__(self, client: "Client", id: int, intervention: Dict[str, Any]):
        self._client = client
        self.id = id
        self.intervention = intervention
        self.active = True

    def remove(self) -> None:
        if self.active:
            self._client._call("DELETE", f"/lens/interventions/{self.id}")
            self.active = False

    def __enter__(self) -> "Handle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()

    def __repr__(self) -> str:
        state = "active" if self.active else "removed"
        return f"Handle({self.id}, {self.intervention}, {state})"


def connect(url: str = "http://127.0.0.1:8090", api_key: Optional[str] = None,
            timeout: float = 600.0) -> "Client":
    """Connect to a running ``tensorlens serve`` and check it answers."""
    client = Client(url, api_key=api_key, timeout=timeout)
    client.info
    return client


class Client:
    """A running tensorlens engine.

    Interventions and kernel choices belong to the engine, not to this object: they stay until removed and
    apply to every request the engine serves, whoever sends it.
    """

    def __init__(self, url: str = "http://127.0.0.1:8090", api_key: Optional[str] = None,
                 timeout: float = 600.0):
        self.url = url.rstrip("/")
        self._key = api_key
        self.timeout = timeout

    def __repr__(self) -> str:
        return f"Client({self.url!r})"

    # ------------------------------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------------------------------

    def _open(self, method: str, path: str, body: Any = None, query: Optional[Dict[str, Any]] = None):
        url = self.url + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        headers = {"accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["content-type"] = "application/json"
        if self._key:
            headers["authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            with error:
                raw = error.read().decode("utf-8", "replace")
            try:
                detail = json.loads(raw)["error"]
                message, kind = detail["message"], detail.get("type")
            except (ValueError, KeyError, TypeError):
                message, kind = raw or error.reason, None
            raise TensorlensError(message, error.code, kind) from None
        except urllib.error.URLError as error:
            raise TensorlensError(f"cannot reach {self.url}: {error.reason}") from None

    def _call(self, method: str, path: str, body: Any = None,
              query: Optional[Dict[str, Any]] = None) -> Any:
        with self._open(method, path, body, query) as response:
            raw = response.read()
        return json.loads(raw) if raw else None

    # ------------------------------------------------------------------------------------------
    # The model
    # ------------------------------------------------------------------------------------------

    @property
    def info(self) -> Dict[str, Any]:
        """What the engine is running: name, backend, sizes and the visit schedule. Read live."""
        return self._call("GET", "/lens/info")

    def models(self) -> List[Dict[str, Any]]:
        """The models the server offers: name, whether each is loaded and which one is active."""
        return self._call("GET", "/lens/models")["models"]

    def select_model(self, name: str) -> Dict[str, Any]:
        """Make ``name`` the active model. It is loaded if needed, and the server unloads other models
        when memory is short; the answer's ``unloaded`` lists them. Returns when the model is ready."""
        return self._call("POST", "/lens/models", {"name": name})

    @property
    def visits(self) -> List[Dict[str, Any]]:
        """The visit schedule the next request will run (it follows an active ``loop_passes``)."""
        return self.info["visits"]

    @property
    def settings(self) -> List[Dict[str, Any]]:
        """The chat settings this model takes: name, label, options and default of each."""
        return self.info.get("settings", [])

    def tokenize(self, text: str) -> List[Dict[str, Any]]:
        """The tokens of ``text``: ``[{"id": ..., "text": ...}, ...]``."""
        return self._call("POST", "/lens/tokenize", {"text": text})["tokens"]

    def token_id(self, text: str) -> int:
        """The id of ``text``, which must be exactly one token (mind the leading space: ``" Paris"``)."""
        tokens = self.tokenize(text)
        if len(tokens) != 1:
            pieces = [token["text"] for token in tokens]
            raise TensorlensError(f"{text!r} is {len(tokens)} tokens ({pieces}), not one")
        return tokens[0]["id"]

    # ------------------------------------------------------------------------------------------
    # Running it
    # ------------------------------------------------------------------------------------------

    def _body(self, prompt: Union[str, List[Dict[str, str]]], max_tokens: int, temperature: float,
              top_p: float, seed: Optional[int],
              settings: Dict[str, Any]) -> "tuple[str, Dict[str, Any]]":
        body: Dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
        if seed is not None:
            body["seed"] = seed
        if isinstance(prompt, str):
            if settings:
                raise TensorlensError(
                    f"model settings ({', '.join(settings)}) apply to chat messages, not to raw text")
            body["prompt"] = prompt
            return "/v1/completions", body
        known = [setting["name"] for setting in self.settings]
        for name in settings:
            if name not in known:
                raise TensorlensError(
                    f"this model has no setting {name!r} (it has: {', '.join(known) or 'none'})")
        body["messages"] = prompt
        body.update(settings)
        return "/v1/chat/completions", body

    def generate(self, prompt: Union[str, List[Dict[str, str]]], max_tokens: int = 24, *,
                 temperature: float = 0.0, top_p: float = 1.0, seed: Optional[int] = None,
                 lens_top_k: int = 5, next_top_k: int = 5, trace_prompt: bool = True,
                 **settings: Any) -> Run:
        """Run a prompt and return the text with the trace of every token.

        ``prompt`` is raw text to continue, or a list of chat messages (``{"role": ..., "content": ...}``)
        for the model's chat template. ``lens_top_k`` is the number of logit-lens candidates kept per visit;
        0 switches the lens off, which is faster.

        Further keywords are the model's own chat settings, as ``lens.settings`` lists them: for a model
        with a thinking effort, ``reasoning_effort="low"``.
        """
        visits = self.visits
        path, body = self._body(prompt, max_tokens, temperature, top_p, seed, settings)
        body["lens"] = {"trace": True, "top_k": lens_top_k, "next_top_k": next_top_k,
                        "trace_prompt": trace_prompt}
        return Run(self._call("POST", path, body), visits)

    def chat(self, message: str, max_tokens: int = 64, **options: Any) -> Run:
        """``generate`` for a single user message."""
        return self.generate([{"role": "user", "content": message}], max_tokens, **options)

    def stream(self, prompt: Union[str, List[Dict[str, str]]], max_tokens: int = 64, *,
               temperature: float = 0.0, top_p: float = 1.0,
               seed: Optional[int] = None, **settings: Any) -> Iterator[str]:
        """Yield the answer piece by piece as it is produced (no trace; watch the dashboard for that)."""
        path, body = self._body(prompt, max_tokens, temperature, top_p, seed, settings)
        body["stream"] = True
        with self._open("POST", path, body) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                frame = json.loads(data)
                if "error" in frame:
                    raise TensorlensError(frame["error"]["message"], kind=frame["error"].get("type"))
                choice = frame["choices"][0]
                piece = choice.get("text") if "text" in choice else choice.get("delta", {}).get("content")
                if piece:
                    yield piece

    # ------------------------------------------------------------------------------------------
    # Activations of the last request
    # ------------------------------------------------------------------------------------------

    def activation(self, visit: int, position: int, site: str = "resid_pre") -> np.ndarray:
        """One activation vector (width ``hidden_size``) of the engine's most recent request."""
        _check_site(site)
        reply = self._call("GET", "/lens/activation",
                           query={"visit": visit, "position": position, "site": site})
        return np.asarray(reply["values"], dtype=np.float32)

    def activations(self, position: int, site: str = "resid_pre",
                    visits: Optional[Sequence[int]] = None) -> np.ndarray:
        """One position at several visits (default all): ``[visit, hidden_size]``."""
        chosen = range(len(self.visits)) if visits is None else visits
        return np.stack([self.activation(visit, position, site) for visit in chosen])

    # ------------------------------------------------------------------------------------------
    # Interventions
    # ------------------------------------------------------------------------------------------

    def _add(self, intervention: Dict[str, Any], passes: Passes = None) -> Handle:
        if passes is not None:
            intervention["passes"] = {"only": [int(p) for p in passes]}
        reply = self._call("POST", "/lens/interventions", intervention)
        return Handle(self, reply["id"], intervention)

    def ablate_expert(self, layer: int, expert: int, passes: Passes = None) -> Handle:
        """Never route to this expert of this layer; the router picks among the others."""
        return self._add({"kind": "ablate_expert", "layer": layer, "expert": expert}, passes)

    def scale_dim(self, layer: int, dim: int, factor: float, site: str = "resid_pre",
                  passes: Passes = None) -> Handle:
        """Multiply one dimension of a site by ``factor`` (0 switches that "neuron" off)."""
        _check_site(site)
        return self._add({"kind": "scale_dim", "layer": layer, "site": site, "dim": dim,
                          "factor": factor}, passes)

    def scale_sublayer(self, layer: int, site: str, factor: float, passes: Passes = None) -> Handle:
        """Multiply what attention (``attn_out``) or the experts (``mlp_out``) add; 0 removes it."""
        _check_site(site)
        return self._add({"kind": "scale_sublayer", "layer": layer, "site": site, "factor": factor},
                         passes)

    def steer(self, layer: int, towards: Union[str, int, np.ndarray, Sequence[float]],
              scale: float = 4.0, site: str = "resid_pre", passes: Passes = None) -> Handle:
        """Add ``scale * direction`` to a site at every position.

        ``towards`` is a token (its text or id: the direction is that token's unit unembedding row) or your
        own vector of length ``hidden_size``.
        """
        _check_site(site)
        if isinstance(towards, str):
            direction: Dict[str, Any] = {"token": self.token_id(towards)}
        elif isinstance(towards, (int, np.integer)):
            direction = {"token": int(towards)}
        else:
            direction = {"vector": np.asarray(towards, dtype=np.float32).ravel().tolist()}
        return self._add({"kind": "steer", "layer": layer, "site": site, "direction": direction,
                          "scale": scale}, passes)

    def loop_passes(self, passes: int) -> Handle:
        """Run the looped core this many times instead of the model's own count."""
        return self._add({"kind": "loop_passes", "passes": passes})

    def interventions(self) -> List[Dict[str, Any]]:
        """Every intervention active in the engine, in the order they are applied."""
        return self._call("GET", "/lens/interventions")

    def clear(self) -> None:
        """Remove every intervention, whoever added it."""
        self._call("DELETE", "/lens/interventions")

    # ------------------------------------------------------------------------------------------
    # Kernels and weights
    # ------------------------------------------------------------------------------------------

    def kernels(self) -> Dict[str, Dict[str, Any]]:
        """Each replaceable operation: ``{op: {"active": ..., "available": [...]}}``."""
        return {slot["op"]: {"active": slot["active"], "available": slot["available"]}
                for slot in self._call("GET", "/lens/kernels")}

    def set_kernel(self, op: str, implementation: str) -> Dict[str, Any]:
        """Switch an operation to another implementation, between two tokens."""
        return self._call("POST", "/lens/kernels", {"op": op, "implementation": implementation})

    def tensors(self) -> List[Dict[str, Any]]:
        """The checkpoint's weight tensors: name, shape, storage format, bytes."""
        return self._call("GET", "/lens/tensors")

    def tensor_stats(self, name: str) -> Dict[str, Any]:
        """Count, min, max, mean and rms of one tensor's decoded values."""
        return self._call("GET", "/lens/tensors/stats", query={"name": name})


def _check_site(site: str) -> None:
    if site not in SITES:
        raise TensorlensError(f"unknown site {site!r}, expected one of {', '.join(SITES)}")

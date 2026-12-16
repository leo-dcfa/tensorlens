"""The HTTP client. Standard library and numpy only."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .run import Attribution, Patching, Probe, Run

SITES = ("resid_pre", "attn_out", "mlp_out")
PATCH_SITES = SITES + ("head",)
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
                 writes: int = 0, **settings: Any) -> Run:
        """Run a prompt and return the text with the trace of every token.

        ``prompt`` is raw text to continue, or a list of chat messages (``{"role": ..., "content": ...}``)
        for the model's chat template. ``lens_top_k`` is the number of logit-lens candidates kept per visit;
        0 switches the lens off, which is faster.

        ``writes`` switches the write lens on: for every visit, that many of the tokens its attention and
        its MLP raised most (``run.writes``, ``run.subtitles``). Pythia and GPT-2 have it; a model without
        it refuses.

        Further keywords are the model's own chat settings, as ``lens.settings`` lists them: for a model
        with a thinking effort, ``reasoning_effort="low"``.
        """
        visits = self.visits
        path, body = self._body(prompt, max_tokens, temperature, top_p, seed, settings)
        body["lens"] = {"trace": True, "top_k": lens_top_k, "next_top_k": next_top_k,
                        "trace_prompt": trace_prompt}
        if writes:
            body["lens"]["writes"] = writes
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

    def attention(self, visit: int, position: Optional[int] = None) -> np.ndarray:
        """The attention weights of one visit of the engine's most recent request.

        ``[head, query, source]``: how much each query position read from each source position (a row sums
        to 1, and a source after its query is 0). With ``position``, that query only: ``[head, source]``.
        """
        query = {"visit": visit} if position is None else {"visit": visit, "position": position}
        reply = self._call("GET", "/lens/attention", query=query)
        weights = np.asarray(reply["weights"], dtype=np.float32)
        weights = weights.reshape(reply["heads"], reply["queries"], reply["sources"])
        return weights if position is None else weights[:, 0, :]

    def logits(self, position: int, tokens: Sequence[Union[str, int]]) -> np.ndarray:
        """The logits of ``tokens`` (texts or ids) at one position of the engine's most recent request.

        ``lens.logits(4, [" Paris", " Rome"])`` after a run is what the model said at position 4 about those
        two tokens, whatever interventions were active.
        """
        reply = self._call("POST", "/lens/logits",
                           {"position": position, "tokens": [_token(token) for token in tokens]})
        return np.asarray(reply["logits"], dtype=np.float32)

    def patching(self, source: Union[str, Sequence[int]], target: Union[str, Sequence[int]],
                 answer: Union[str, int], wrong: Union[str, int, None] = None,
                 sites: Optional[Sequence[str]] = None, estimate: bool = False) -> Patching:
        """Activation patching between two prompts with the same number of tokens.

        The engine runs ``target`` once per cell with one activation replaced by the one ``source`` had in
        the same place, and measures the logit of ``answer`` at the last position (minus the logit of
        ``wrong``, when given). ``sites`` are any of ``resid_pre``, ``attn_out``, ``mlp_out`` (a layer by
        position grid each) and ``head`` (layer by head, patched at every position); default all four.

            result = lens.patching("The capital of France is", "The capital of Italy is", " Paris", " Rome")
            result.restored("resid_pre")      # [layer, position], 0 = no effect, 1 = the source's answer

        With ``estimate=True`` the grids are attribution patching instead: every cell to first order from
        the gradient of the metric on the target run (two forward passes and one backward pass, whatever
        the number of cells). Fast, good for small effects, poor where one patch moves the answer far.
        """
        body: Dict[str, Any] = {"source": _tokens(source), "target": _tokens(target),
                                "answer": _token(answer)}
        if wrong is not None:
            body["wrong"] = _token(wrong)
        if sites is not None:
            for site in sites:
                if site not in PATCH_SITES:
                    raise TensorlensError(
                        f"unknown patch site {site!r}, expected one of {', '.join(PATCH_SITES)}")
            body["sites"] = list(sites)
        if estimate:
            body["method"] = "estimate"
        return Patching(self._call("POST", "/lens/patch", body))

    def capture(self, prompts: Sequence[Union[str, Sequence[int]]], site: str = "resid_pre",
                layers: Optional[Sequence[int]] = None) -> np.ndarray:
        """Run many prompts and keep one activation of each: ``site`` at the prompt's last token, at each of
        ``layers`` (default all). Returns ``[prompt, layer, hidden_size]`` as float32.

            x = lens.capture(["I loved it. The movie was", "I hated it. The movie was"])
            x[:, 12]            # every prompt at layer 12: the rows a probe is fitted on

        Active interventions apply to every run.
        """
        _check_site(site)
        body: Dict[str, Any] = {"prompts": [_tokens(prompt) for prompt in prompts], "site": site,
                                "format": "f32"}
        if layers is not None:
            body["layers"] = [int(layer) for layer in layers]
        with self._open("POST", "/lens/capture", body) as response:
            shape = tuple(int(size) for size in response.headers["x-tensorlens-shape"].split(","))
            raw = response.read()
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)

    def probe(self, prompts: Sequence[Union[str, Sequence[int]]], labels: Sequence[str],
              site: str = "resid_pre", layers: Optional[Sequence[int]] = None) -> Probe:
        """Fit a linear probe at every layer: can ``labels`` (one per prompt, two different labels in all)
        be read off ``site`` at each prompt's last token with a straight line?

            probe = lens.probe(reviews, ["positive"] * 8 + ["negative"] * 8)
            probe.accuracy          # per layer, on prompts held out of the fit
            lens.generate("I loved it.", max_tokens=8)
            lens.probe_scores(probe.best_layer, 6)   # the run just made, its first 6 tokens

        A probe that works shows the label is readable there, not that the model uses it.
        """
        _check_site(site)
        body: Dict[str, Any] = {"prompts": [_tokens(prompt) for prompt in prompts], "site": site,
                                "labels": [str(label) for label in labels]}
        if layers is not None:
            body["layers"] = [int(layer) for layer in layers]
        return Probe(self._call("POST", "/lens/capture", body))

    def probe_scores(self, layer: int, positions: int) -> np.ndarray:
        """The engine's most recent request read by the probe of ``layer`` (from the last ``probe`` call):
        one score for each of the first ``positions`` positions, negative for the first label and positive
        for the second."""
        reply = self._call("GET", "/lens/probe/scores", query={"layer": layer, "positions": positions})
        return np.asarray(reply["scores"], dtype=np.float32)

    def path_patching(self, source: Union[str, Sequence[int]], target: Union[str, Sequence[int]],
                      answer: Union[str, int], wrong: Union[str, int, None] = None,
                      receiver: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Path patching: how much of the gap between the two prompts each head closes along its direct
        path into ``receiver`` (a ``(layer, head)``), or straight into the output when ``receiver`` is
        None. Everything between sender and receiver is held at the target run's values, so a large cell
        is a connection between the two heads and not only a head that matters.

            direct = lens.path_patching(clean, corrupted, " Mary", " John")           # [layer, head]
            into = lens.path_patching(clean, corrupted, " Mary", " John", receiver=(9, 9))

        Returns ``[layer, head]`` as fractions of the gap: 0 is no effect, 1 the source's answer.
        """
        body: Dict[str, Any] = {"source": _tokens(source), "target": _tokens(target),
                                "answer": _token(answer)}
        if wrong is not None:
            body["wrong"] = _token(wrong)
        if receiver is not None:
            body["receiver"] = {"layer": int(receiver[0]), "head": int(receiver[1])}
        reply = self._call("POST", "/lens/path", body)
        values = np.asarray(reply["values"], dtype=np.float32).reshape(reply["layers"], reply["heads"])
        gap = reply["source_metric"] - reply["target_metric"]
        return (values - reply["target_metric"]) / gap if gap else np.zeros_like(values)

    def contrast_vector(self, layer: int) -> np.ndarray:
        """The contrast direction of ``layer`` from the last ``probe`` call: the second label's mean
        activation minus the first's. Pass it to ``steer`` to keep it active, or use it as you like."""
        reply = self._call("GET", "/lens/contrast", query={"layer": layer})
        return np.asarray(reply["vector"], dtype=np.float32)

    def steer_compare(self, prompt: Union[str, Sequence[int]], layer: int, strength: float,
                      max_tokens: int = 32) -> Tuple[str, str]:
        """Continue ``prompt`` without and with the contrast direction of ``layer`` (from the last ``probe``
        call) added at every token, and return the two continuations ``(plain, steered)``. Both are greedy.
        ``strength`` 1 adds the difference between the labels' means once; a negative one steers towards
        the first label. The steering is gone again when the call returns.

            lens.probe(reviews, ["positive"] * 8 + ["negative"] * 8)
            plain, steered = lens.steer_compare("I think the film was", layer=14, strength=4)
        """
        reply = self._call("POST", "/lens/steer/compare", {
            "prompt": _tokens(prompt), "layer": layer, "strength": strength, "max_tokens": max_tokens})
        return reply["plain"], reply["steered"]

    def attribution(self, prompt: Union[str, Sequence[int]], answer: Union[str, int],
                    wrong: Union[str, int, None] = None, position: Optional[int] = None) -> Attribution:
        """Direct logit attribution: split the logit of ``answer`` (minus ``wrong``, when given) at
        ``position`` (default the last) into what the embedding, each layer's attention and MLP, and each
        head pushed by what it wrote. Active interventions apply.

            result = lens.attribution("The capital of France is", " Paris", " Rome")
            result.top()        # [("mlp 23", 4.1), ("15.7", 3.2), ...]
            result.heads        # [layer, head]

        This is the direct effect only; ``patching`` measures the whole effect of a part.
        """
        body: Dict[str, Any] = {"prompt": _tokens(prompt), "answer": _token(answer)}
        if wrong is not None:
            body["wrong"] = _token(wrong)
        if position is not None:
            body["position"] = position
        return Attribution(self._call("POST", "/lens/attribute", body))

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

    def scale_head(self, layer: int, head: int, factor: float, passes: Passes = None) -> Handle:
        """Multiply what one attention head writes by ``factor``, at every position."""
        return self._add({"kind": "scale_head", "layer": layer, "head": head, "factor": factor}, passes)

    def ablate_head(self, layer: int, head: int, passes: Passes = None) -> Handle:
        """Switch one attention head off."""
        return self.scale_head(layer, head, 0.0, passes)

    def _dictionary(self, dictionary: Optional[str]) -> str:
        if dictionary is not None:
            return dictionary
        names = [entry["name"] for entry in self.info.get("dictionaries", [])]
        if len(names) != 1:
            raise TensorlensError(
                "name a dictionary: " + ", ".join(names) if names
                else "the model has no sparse autoencoders loaded")
        return names[0]

    def features(self, position: int, dictionary: Optional[str] = None, top: int = 16) -> Dict[str, Any]:
        """The features of a sparse autoencoder that fire at ``position`` of the engine's most recent
        request, strongest first: ``hits`` (each with ``feature``, ``activation``, the tokens it
        ``promotes`` and the corpus text it fires on most), ``active`` (how many fire) and ``explained``
        (the share of the activation the dictionary rebuilds). ``dictionary`` may be left out when the
        model has one; ``lens.info["dictionaries"]`` lists them."""
        return self._call("GET", "/lens/features", query={
            "dictionary": self._dictionary(dictionary), "position": position, "top": top})

    def feature(self, feature: int, dictionary: Optional[str] = None, top: int = 8) -> Dict[str, Any]:
        """One feature: the tokens its direction ``promotes`` and ``suppresses``, and the ``examples`` of
        the engine's built-in corpus it fires on most (tokens with the activation on each)."""
        return self._call("GET", "/lens/feature", query={
            "dictionary": self._dictionary(dictionary), "feature": feature, "top": top})

    def scale_feature(self, feature: int, factor: float, dictionary: Optional[str] = None) -> Handle:
        """Multiply how strongly one feature is present, at every position (0 removes it)."""
        return self._add({"kind": "scale_feature", "dictionary": self._dictionary(dictionary),
                          "feature": feature, "factor": factor})

    def ablate_feature(self, feature: int, dictionary: Optional[str] = None) -> Handle:
        """Take one feature out of the stream."""
        return self.scale_feature(feature, 0.0, dictionary)

    def steer_feature(self, feature: int, scale: float, dictionary: Optional[str] = None) -> Handle:
        """Add ``scale`` times a feature's decoder direction at its dictionary's site, at every position."""
        return self._add({"kind": "steer_feature", "dictionary": self._dictionary(dictionary),
                          "feature": feature, "scale": scale})

    def patch(self, layer: int, position: int, values: Union[np.ndarray, Sequence[float]],
              site: str = "resid_pre", passes: Passes = None) -> Handle:
        """Replace a site's activation at one token position by ``values`` (length ``hidden_size``).

        With an activation read from another run this is activation patching by hand:

            lens.generate(clean, max_tokens=1)
            values = lens.activation(visit=6, position=3)
            with lens.patch(layer=6, position=3, values=values):
                lens.generate(corrupted, max_tokens=1)

        ``lens.patching`` runs a whole grid of these inside the engine.
        """
        _check_site(site)
        return self._add({"kind": "patch", "layer": layer, "site": site, "position": position,
                          "values": np.asarray(values, dtype=np.float32).ravel().tolist()}, passes)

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


def _token(token: Union[str, int]) -> Union[str, int]:
    """A token as the server takes it: its text, or its id as a plain int."""
    return token if isinstance(token, str) else int(token)


def _tokens(prompt: Union[str, Sequence[int]]) -> Union[str, List[int]]:
    """A prompt as the server takes it: text, or a list of token ids."""
    return prompt if isinstance(prompt, str) else [int(token) for token in prompt]

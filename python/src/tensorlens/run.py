"""One finished request and what the engine saw inside it."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Candidates = List[Tuple[str, float]]


class Run:
    """The answer to one request, with the trace of every token through every layer visit.

    Arrays are indexed ``[position, visit]``. A position is a place in the sequence, prompt tokens first;
    ``tokens[p]`` is the token the model read there. A visit is one execution of a layer, in the order the
    model runs them (a looped model visits its core layers several times); ``visits`` describes each.
    """

    def __init__(self, body: Dict[str, Any], visits: List[Dict[str, Any]]):
        choice = body["choices"][0]
        self.id: str = body["id"]
        self.text: str = choice["text"] if "text" in choice else choice["message"]["content"]
        self.finish_reason: str = choice["finish_reason"]
        self.prompt_tokens: int = body["usage"]["prompt_tokens"]
        self.generated_tokens: int = body["usage"]["completion_tokens"]
        #: The visit schedule this request ran, as in ``Client.visits``.
        self.visits = visits
        lens = body.get("lens", {})
        #: Seconds the engine spent reading the prompt, and producing the answer.
        self.prompt_seconds: float = lens.get("prompt_seconds", 0.0)
        self.generation_seconds: float = lens.get("generation_seconds", 0.0)
        # Only positions that were traced: with trace_prompt=False the prompt has no visits.
        events = [event for event in lens.get("tokens", []) if event["visits"]]
        self._events = events
        #: Sequence position of each traced token.
        self.positions = np.array([event["position"] for event in events], dtype=np.int64)
        #: The token read at each traced position.
        self.tokens: List[str] = [event["token"]["text"] for event in events]
        self.token_ids = np.array([event["token"]["id"] for event in events], dtype=np.int64)
        #: True where the position is a token the model produced.
        self.generated = np.array([event["phase"] == "generated" for event in events], dtype=bool)

    def __repr__(self) -> str:
        return (
            f"Run({self.text!r}, {self.prompt_tokens} prompt + {self.generated_tokens} generated tokens, "
            f"{len(self.tokens)} traced x {len(self.visits)} visits, {self.tokens_per_second:.0f} tokens/s)"
        )

    @property
    def tokens_per_second(self) -> float:
        """Generation speed as the engine measured it (tracing and the lens included)."""
        if self.generation_seconds <= 0:
            return 0.0
        return self.generated_tokens / self.generation_seconds

    def __len__(self) -> int:
        return len(self._events)

    def _field(self, name: str, dtype: Any = np.float32) -> np.ndarray:
        return np.array(
            [[visit[name] for visit in event["visits"]] for event in self._events], dtype=dtype
        ).reshape(len(self._events), -1)

    @property
    def resid_norm(self) -> np.ndarray:
        """L2 norm of the residual stream entering each visit."""
        return self._field("resid_norm")

    @property
    def attn_norm(self) -> np.ndarray:
        """L2 norm of what attention added in each visit."""
        return self._field("attn_norm")

    @property
    def mlp_norm(self) -> np.ndarray:
        """L2 norm of what the MLP or the routed experts added in each visit."""
        return self._field("mlp_norm")

    @property
    def intervened(self) -> np.ndarray:
        """True where an active intervention changed something."""
        return self._field("intervened", bool)

    @property
    def experts(self) -> Tuple[np.ndarray, np.ndarray]:
        """The routed experts: ``(ids, weights)``, each ``[position, visit, k]``, strongest first.

        A slot that routed to nothing (a dense layer, or ablations that left fewer experts) has id -1 and
        weight 0.
        """
        width = max(
            (len(visit["experts"]) for event in self._events for visit in event["visits"]), default=0
        )
        shape = (len(self._events), len(self._events[0]["visits"]) if self._events else 0, width)
        ids = np.full(shape, -1, dtype=np.int32)
        weights = np.zeros(shape, dtype=np.float32)
        for p, event in enumerate(self._events):
            for v, visit in enumerate(event["visits"]):
                for k, hit in enumerate(visit["experts"]):
                    ids[p, v, k] = hit["expert"]
                    weights[p, v, k] = hit["weight"]
        return ids, weights

    def lens(self, position: int, visit: int) -> Candidates:
        """The logit lens at one cell: what the model would say if it stopped before this visit."""
        cell = self._events[position]["visits"][visit]["lens"]
        return [(candidate["token"]["text"], candidate["prob"]) for candidate in cell]

    def writes(self, position: int, visit: int) -> Dict[str, List[Tuple[str, float, float]]]:
        """The write lens at one cell: the tokens this visit's attention and MLP raised most.

        ``{"attention": [(token, logit, standout), ...], "mlp": [...]}``, strongest first. ``logit`` is
        what the write added to the token's logit over what it added to the average token; ``standout`` is
        that in units of the write's spread across the vocabulary, which is what to compare the writes of
        different layers by. Empty unless the request asked for ``writes``.
        """
        cell = self._events[position]["visits"][visit]
        read = lambda part: [(w["token"]["text"], w["logit"], w["standout"]) for w in cell.get(part, [])]
        return {"attention": read("attn_writes"), "mlp": read("mlp_writes")}

    def subtitles(self, count: int = 4) -> List[List[Tuple[int, str, str, float]]]:
        """For each traced position, the ``count`` writes that stand out most, in the order they were made.

        Each is ``(visit, "attention" or "mlp", token, standout)`` with the token the write raised most.
        This is what the dashboard's subtitles panel shows: the residual stream of each token read as the
        words written into it. Needs a request with ``writes``.
        """
        out = []
        for event in self._events:
            found = []
            for v, visit in enumerate(event["visits"]):
                for part, name in (("attn_writes", "attention"), ("mlp_writes", "mlp")):
                    written = visit.get(part) or []
                    if written:
                        found.append((v, name, written[0]["token"]["text"], written[0]["standout"]))
            found.sort(key=lambda write: -write[3])
            out.append(sorted(found[:count], key=lambda write: (write[0], write[1])))
        return out

    def next(self, position: int) -> Candidates:
        """The model's real next-token candidates after ``position``."""
        return [(c["token"]["text"], c["prob"]) for c in self._events[position]["next"]]

    def lens_prob(self, token: Optional[int] = None) -> np.ndarray:
        """Probability the lens gives a token at every cell, ``[position, visit]``.

        With ``token`` (an id) it follows that one token. Without, each position follows the token that
        really came next there: this is "when did the model make up its mind". Cells where the token is not
        among the lens candidates the request asked for are 0, so ask for a larger ``lens_top_k`` to see
        small probabilities.
        """
        out = np.zeros((len(self._events), len(self.visits)), dtype=np.float32)
        for p, event in enumerate(self._events):
            target = token if token is not None else self._next_id(p)
            for v, visit in enumerate(event["visits"]):
                for candidate in visit["lens"]:
                    if candidate["token"]["id"] == target:
                        out[p, v] = candidate["prob"]
        return out

    def decided_at(self) -> np.ndarray:
        """For each position, the first visit whose top lens candidate is the token that came next (-1: none)."""
        out = np.full(len(self._events), -1, dtype=np.int64)
        for p, event in enumerate(self._events):
            target = self._next_id(p)
            for v, visit in enumerate(event["visits"]):
                if visit["lens"] and visit["lens"][0]["token"]["id"] == target:
                    out[p] = v
                    break
        return out

    def _next_id(self, index: int) -> Optional[int]:
        """The id of the token that followed traced position ``index``."""
        if index + 1 < len(self._events) and self.positions[index + 1] == self.positions[index] + 1:
            return int(self.token_ids[index + 1])
        following = self._events[index]["next"]
        return following[0]["token"]["id"] if following else None


class Patching:
    """The result of an activation patching sweep between two prompts (``Client.patching``).

    ``grids[site]`` is the metric after patching each cell: ``[layer, position]`` for ``resid_pre``,
    ``attn_out`` and ``mlp_out``, and ``[layer, head]`` for ``head``. The metric is the logit of ``answer`` at
    the last position, minus the logit of ``wrong`` when one was given.
    """

    def __init__(self, body: Dict[str, Any]):
        #: The tokens of the two prompts, position by position.
        self.source_tokens: List[str] = [token["text"] for token in body["source_tokens"]]
        self.target_tokens: List[str] = [token["text"] for token in body["target_tokens"]]
        self.answer: str = body["answer"]["text"]
        self.wrong: Optional[str] = body["wrong"]["text"] if body.get("wrong") else None
        #: The metric of the two unpatched runs.
        self.source_metric: float = body["source_metric"]
        self.target_metric: float = body["target_metric"]
        self.grids: Dict[str, np.ndarray] = {
            grid["site"]: np.asarray(grid["values"], dtype=np.float32).reshape(grid["rows"], grid["columns"])
            for grid in body["grids"]
        }

    def restored(self, site: str) -> np.ndarray:
        """How far each patch moved the target run towards the source run: 0 is the unpatched target, 1
        the source."""
        span = self.source_metric - self.target_metric
        if span == 0:
            raise ValueError("the two prompts have the same metric, so there is nothing to restore")
        return (self.grids[site] - self.target_metric) / span

    def top(self, site: str, count: int = 5) -> List[Tuple[int, int, float]]:
        """The cells that restore the most: ``(layer, position or head, restored)``, strongest first."""
        restored = self.restored(site)
        order = np.argsort(-np.abs(restored), axis=None)[:count]
        return [(int(index // restored.shape[1]), int(index % restored.shape[1]),
                 float(restored.flat[index])) for index in order]

    def __repr__(self) -> str:
        return (
            f"Patching({len(self.source_tokens)} tokens, metric {self.target_metric:.2f} -> "
            f"{self.source_metric:.2f}, sites: {', '.join(self.grids)})"
        )


class Attribution:
    """A direct logit attribution (``Client.attribution``): what each part of the model pushed the metric
    by, through what it wrote to the stream. The metric is the logit of ``answer`` at ``position``, minus
    the logit of ``wrong`` when one was given.

    ``embed``, ``constant``, ``other`` and every entry of ``attn`` and ``mlp`` add up to ``total``. ``heads``
    splits each layer's ``attn`` by head (with ``attn_bias``, the part that is no head's).
    """

    def __init__(self, body: Dict[str, Any]):
        self.tokens: List[str] = [token["text"] for token in body["tokens"]]
        self.answer: str = body["answer"]["text"]
        self.wrong: Optional[str] = body["wrong"]["text"] if body.get("wrong") else None
        self.position: int = body["position"]
        #: The metric as the model computes it.
        self.total: float = body["total"]
        #: The embedding, the final norm's bias, and what interventions added directly (0 on a plain model).
        self.embed: float = body["embed"]
        self.constant: float = body["constant"]
        self.other: float = body["other"]
        #: Per layer: what its attention and its MLP wrote.
        self.attn: np.ndarray = np.asarray(body["attn"], dtype=np.float32)
        self.mlp: np.ndarray = np.asarray(body["mlp"], dtype=np.float32)
        #: ``[layer, head]``.
        self.heads: np.ndarray = np.asarray(body["head"], dtype=np.float32).reshape(
            body["layers"], body["heads"])
        self.attn_bias: np.ndarray = np.asarray(body["attn_bias"], dtype=np.float32)

    def top(self, count: int = 8) -> List[Tuple[str, float]]:
        """The heads and MLPs that pushed the most, either way: ``("15.7", 3.2)`` is head 7 of layer 15,
        ``("mlp 23", 4.1)`` the MLP of layer 23."""
        parts = [(f"{layer}.{head}", float(value)) for (layer, head), value in np.ndenumerate(self.heads)]
        parts += [(f"mlp {layer}", float(value)) for layer, value in enumerate(self.mlp)]
        return sorted(parts, key=lambda part: -abs(part[1]))[:count]

    def __repr__(self) -> str:
        name = f"logit({self.answer!r})" + (f" - logit({self.wrong!r})" if self.wrong else "")
        return (
            f"Attribution({name} = {self.total:.2f}: embed {self.embed:+.2f}, attention "
            f"{float(self.attn.sum()):+.2f}, MLPs {float(self.mlp.sum()):+.2f}, constant {self.constant:+.2f})"
        )


class Probe:
    """Linear probes fitted on a labelled set of prompts (``Client.probe``), one per layer.

    ``accuracy[i]`` is how often the probe of ``layers[i]`` is right about prompts held out of its fit; with
    two balanced labels 0.5 is a coin toss. ``points[i]`` is the set at that layer on its two directions of
    largest variance, ``[prompt, 2]``. The engine keeps the probes: ``Client.probe_scores`` reads the last
    request with one of them.
    """

    def __init__(self, body: Dict[str, Any]):
        probe = body["probe"]
        self.site: str = body["site"]
        self.layers: List[int] = list(body["layers"])
        #: A negative score reads as ``labels[0]``, a positive one as ``labels[1]``.
        self.labels: Tuple[str, str] = tuple(probe["labels"])
        self.accuracy: np.ndarray = np.asarray(probe["accuracy"], dtype=np.float32)
        self.folds: int = probe["folds"]
        self.best_layer: int = probe["best_layer"]
        self.points: np.ndarray = np.asarray(body["projection"]["points"], dtype=np.float32)
        #: Per layer, the length of the contrast direction (``labels[1]``'s mean activation minus
        #: ``labels[0]``'s) and the mean length of the activations it was measured on.
        self.contrast_norm: np.ndarray = np.asarray(body["contrast"]["norm"], dtype=np.float32)
        self.stream_norm: np.ndarray = np.asarray(body["contrast"]["stream_norm"], dtype=np.float32)

    def __repr__(self) -> str:
        best = float(self.accuracy[self.layers.index(self.best_layer)])
        return (
            f"Probe({self.labels[0]!r} or {self.labels[1]!r} on {self.site}: best at layer "
            f"{self.best_layer}, {best:.0%} of held-out prompts right)"
        )

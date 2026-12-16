"""Runs the client against `tensorlens serve --mock`, the engine's deterministic stand-in.

    cargo build --release
    PYTHONPATH=python/src python -m unittest discover python/tests

Set TENSORLENS_BIN to use another binary. Skipped when there is none.
"""

import os
import socket
import subprocess
import time
import unittest
from pathlib import Path

import numpy as np

import tensorlens

ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("TENSORLENS_BIN", ROOT / "target" / "release" / "tensorlens"))


@unittest.skipUnless(BINARY.exists(), f"no engine binary at {BINARY}")
class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        cls.server = subprocess.Popen(
            [str(BINARY), "serve", "--mock", "--port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        cls.lens = tensorlens.Client(f"http://127.0.0.1:{port}")
        for _ in range(100):
            try:
                cls.lens.info
                return
            except tensorlens.TensorlensError:
                time.sleep(0.05)
        cls.tearDownClass()
        raise RuntimeError("the mock engine did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=10)

    def setUp(self):
        self.lens.clear()

    def test_a_run_carries_text_and_a_trace_of_every_cell(self):
        run = self.lens.generate("hello world", max_tokens=5, lens_top_k=3)
        visits = len(self.lens.visits)
        self.assertTrue(run.text)
        self.assertEqual(run.generated_tokens, 5)
        self.assertGreater(run.tokens_per_second, 0)
        self.assertEqual(len(run), len(run.tokens))
        self.assertGreaterEqual(len(run), run.prompt_tokens + 4)
        for array in (run.resid_norm, run.attn_norm, run.mlp_norm, run.intervened, run.lens_prob()):
            self.assertEqual(array.shape, (len(run), visits))
        self.assertTrue((run.resid_norm > 0).all())
        ids, weights = run.experts
        self.assertEqual(ids.shape, weights.shape)
        self.assertEqual(ids.shape[:2], (len(run), visits))
        self.assertEqual(len(run.lens(0, 0)), 3)
        self.assertEqual(len(run.next(0)), 5)
        self.assertEqual(run.decided_at().shape, (len(run),))
        self.assertEqual(list(run.positions), list(range(len(run))))
        self.assertFalse(run.generated[0])
        self.assertTrue(run.generated[-1])

    def test_the_write_lens_comes_when_asked_for(self):
        visits = len(self.lens.visits)
        plain = self.lens.generate("hello world", max_tokens=2)
        self.assertEqual(plain.writes(0, 0), {"attention": [], "mlp": []})
        self.assertEqual(plain.subtitles(), [[] for _ in range(len(plain))])
        run = self.lens.generate("hello world", max_tokens=3, writes=2)
        cell = run.writes(len(run) - 1, visits - 1)
        for part in ("attention", "mlp"):
            self.assertEqual(len(cell[part]), 2)
            token, logit, standout = cell[part][0]
            self.assertIsInstance(token, str)
            self.assertGreater(logit, 0)
            self.assertGreaterEqual(standout, cell[part][1][2])
        subtitles = run.subtitles(count=3)
        self.assertEqual(len(subtitles), len(run))
        for writes in subtitles:
            self.assertEqual(len(writes), 3)
            # In the order the model made them.
            self.assertEqual([write[0] for write in writes], sorted(write[0] for write in writes))
            self.assertTrue(all(write[1] in ("attention", "mlp") for write in writes))

    def test_the_prompt_can_be_left_untraced_and_chat_is_templated(self):
        run = self.lens.chat("hi", max_tokens=4, trace_prompt=False, lens_top_k=0)
        self.assertTrue(run.generated.all())
        self.assertEqual(run.positions[0], run.prompt_tokens)
        self.assertEqual(run.lens(0, 0), [])
        self.assertFalse(run.lens_prob().any())

    def test_model_settings_go_with_chat_requests(self):
        setting = self.lens.settings[0]
        self.assertEqual(setting["name"], "reasoning_effort")
        low = self.lens.chat("hi", max_tokens=2, reasoning_effort="low")
        plain = self.lens.chat("hi", max_tokens=2)
        self.assertEqual(low.prompt_tokens > plain.prompt_tokens, True)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.chat("hi", reasoning_effort="enormous")
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.chat("hi", no_such_setting=1)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.generate("raw text", reasoning_effort="low")

    def test_models_are_listed(self):
        models = self.lens.models()
        self.assertEqual([model["active"] for model in models], [True])
        self.assertEqual(self.lens.select_model(models[0]["name"])["active"], models[0]["name"])
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.select_model("no-such-model")

    def test_streaming_yields_the_same_text(self):
        whole = self.lens.generate("hello world", max_tokens=6).text
        self.assertEqual("".join(self.lens.stream("hello world", max_tokens=6)), whole)

    def test_activations_are_arrays_of_the_hidden_size(self):
        self.lens.generate("hello world", max_tokens=2)
        width = self.lens.info["hidden_size"]
        vector = self.lens.activation(visit=1, position=0, site="attn_out")
        self.assertEqual(vector.shape, (width,))
        self.assertEqual(vector.dtype, np.float32)
        self.assertEqual(self.lens.activations(0, visits=[0, 2]).shape, (2, width))
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.activation(0, 0, site="nowhere")

    def test_interventions_apply_until_removed(self):
        layer = self.lens.visits[0]["layer"]
        with self.lens.scale_sublayer(layer, "mlp_out", 0.0) as handle:
            self.assertEqual([entry["id"] for entry in self.lens.interventions()], [handle.id])
            run = self.lens.generate("hello world", max_tokens=2)
            touched = [v for v, visit in enumerate(run.visits) if visit["layer"] == layer]
            self.assertTrue(run.intervened[:, touched].all())
            self.assertTrue((run.mlp_norm[:, touched] == 0).all())
        self.assertEqual(self.lens.interventions(), [])
        self.assertFalse(self.lens.generate("hello world", max_tokens=2).intervened.any())

    def test_every_kind_of_intervention_is_accepted(self):
        width = self.lens.info["hidden_size"]
        token = self.lens.tokenize("hello")[0]
        handles = [
            self.lens.ablate_expert(0, 1),
            self.lens.scale_dim(0, 3, 0.5, site="attn_out", passes=[0]),
            self.lens.steer(0, token["id"], scale=2.0),
            self.lens.steer(0, np.ones(width), scale=0.1, site="mlp_out"),
        ]
        self.assertEqual(len(self.lens.interventions()), len(handles))
        handles[0].remove()
        handles[0].remove()
        self.assertEqual(len(self.lens.interventions()), len(handles) - 1)
        self.lens.clear()
        self.assertEqual(self.lens.interventions(), [])

    def test_loop_passes_changes_the_schedule(self):
        full = len(self.lens.visits)
        with self.lens.loop_passes(1):
            short = len(self.lens.visits)
            run = self.lens.generate("hello world", max_tokens=2)
            self.assertEqual(run.resid_norm.shape[1], short)
        self.assertLess(short, full)
        self.assertEqual(len(self.lens.visits), full)

    def test_kernels_swap_and_weights_are_listed(self):
        kernels = self.lens.kernels()
        op, slot = next((op, slot) for op, slot in kernels.items() if len(slot["available"]) > 1)
        other = next(name for name in slot["available"] if name != slot["active"])
        self.assertEqual(self.lens.set_kernel(op, other)["active"], other)
        self.lens.set_kernel(op, slot["active"])
        tensors = self.lens.tensors()
        self.assertTrue(tensors)
        self.assertGreater(self.lens.tensor_stats(tensors[0]["name"])["count"], 0)

    def test_errors_carry_the_engines_message(self):
        with self.assertRaises(tensorlens.TensorlensError) as caught:
            self.lens.set_kernel("no_such_op", "x")
        self.assertEqual(caught.exception.status, 400)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.token_id("two words here")
        with self.assertRaises(tensorlens.TensorlensError) as caught:
            tensorlens.connect("http://127.0.0.1:9", timeout=2)
        self.assertIsNone(caught.exception.status)

    def test_what_the_engine_lacks_is_refused(self):
        self.assertEqual(self.lens.info["features"], ["writes"])
        for call in (
            lambda: self.lens.attention(0),
            lambda: self.lens.logits(0, [1, 2]),
            lambda: self.lens.ablate_head(0, 0),
            lambda: self.lens.patching([1, 2], [1, 3], 1),
        ):
            with self.assertRaises(tensorlens.TensorlensError) as caught:
                call()
            self.assertEqual(caught.exception.status, 501)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.patching("a", "b", " c", sites=["nowhere"])


MODEL = Path(os.environ.get("TENSORLENS_TEST_MODEL", ROOT / "models" / "pythia-70m"))


@unittest.skipUnless(BINARY.exists() and (MODEL / "model.safetensors").exists(),
                     f"no engine binary at {BINARY} or no model at {MODEL}")
class CircuitTest(unittest.TestCase):
    """Attention, head ablation and patching, against a real small model (pythia-70m in models/)."""

    @classmethod
    def setUpClass(cls):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        cls.server = subprocess.Popen(
            [str(BINARY), "serve", "--model", str(MODEL), "--port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        cls.lens = tensorlens.Client(f"http://127.0.0.1:{port}")
        for _ in range(400):
            try:
                cls.lens.info
                return
            except tensorlens.TensorlensError:
                time.sleep(0.05)
        cls.tearDownClass()
        raise RuntimeError("the engine did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=10)

    def setUp(self):
        self.lens.clear()

    def test_attention_is_a_distribution_over_earlier_tokens(self):
        run = self.lens.generate("The capital of France is", max_tokens=1)
        positions = run.prompt_tokens + 1
        heads = self.lens.info["attention_heads"]
        pattern = self.lens.attention(2)
        self.assertEqual(pattern.shape, (heads, positions, positions))
        np.testing.assert_allclose(pattern.sum(-1), 1.0, atol=2e-3)
        self.assertEqual(np.triu(pattern, 1).max(), 0.0)
        np.testing.assert_array_equal(self.lens.attention(2, position=3), pattern[:, 3, :4])

    def test_ablating_a_head_changes_the_logits_and_goes_away(self):
        tokens = [" Paris", " the"]
        self.lens.generate("The capital of France is", max_tokens=1)
        plain = self.lens.logits(4, tokens)
        with self.lens.ablate_head(layer=3, head=1):
            self.lens.generate("The capital of France is", max_tokens=1)
            self.assertGreater(np.abs(self.lens.logits(4, tokens) - plain).max(), 1e-2)
        self.lens.generate("The capital of France is", max_tokens=1)
        np.testing.assert_array_equal(self.lens.logits(4, tokens), plain)

    def test_a_capture_is_one_row_per_prompt_and_layer(self):
        prompts = ["I loved it. Overall, the movie was", "I hated it. Overall, the movie was",
                   "The capital of France is"]
        layers, width = self.lens.info["num_layers"], self.lens.info["hidden_size"]
        captured = self.lens.capture(prompts)
        self.assertEqual(captured.shape, (3, layers, width))
        self.assertEqual(captured.dtype, np.float32)
        # The same last token enters the first layer the same.
        np.testing.assert_array_equal(captured[0, 0], captured[1, 0])
        self.assertGreater(float(np.abs(captured[0, -1] - captured[1, -1]).max()), 0.1)
        self.lens.generate(prompts[2], max_tokens=1)
        single = self.lens.activation(3, 4)
        np.testing.assert_allclose(captured[2, 3], single, atol=2e-3 * float(np.abs(single).max()))
        self.assertEqual(self.lens.capture(prompts, "mlp_out", layers=[4, 1]).shape, (3, 2, width))
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.capture([])

    def test_a_probe_finds_a_label_that_is_there_and_reads_the_last_run(self):
        # The label is the language of the sentence: easy, and readable long before the last layer.
        english = ["The cat sat on the mat and", "I went to the shop to buy", "She said that the weather was",
                   "We walked along the river and", "He opened the door and saw", "They asked me where the"]
        french = ["Le chat est sur le tapis et", "Je suis allé au magasin pour", "Elle a dit que le temps était",
                  "Nous avons marché le long de la", "Il a ouvert la porte et a vu", "Ils m'ont demandé où le"]
        probe = self.lens.probe(english + french, ["english"] * 6 + ["french"] * 6)
        layers = self.lens.info["num_layers"]
        self.assertEqual(probe.labels, ("english", "french"))
        self.assertEqual(probe.accuracy.shape, (layers,))
        self.assertEqual(probe.points.shape, (layers, 12, 2))
        self.assertGreaterEqual(float(probe.accuracy.max()), 0.9)
        self.assertIn(probe.best_layer, range(layers))
        # A run in each language is read as its language at its last token.
        for text, sign in (("My brother and I went to the", -1.0), ("Mon frère et moi sommes allés au", 1.0)):
            run = self.lens.generate(text, max_tokens=1)
            scores = self.lens.probe_scores(probe.best_layer, run.prompt_tokens)
            self.assertEqual(scores.shape, (run.prompt_tokens,))
            self.assertGreater(float(scores[-1]) * sign, 0.0)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.probe(english, ["english"] * 6)

    def test_a_contrast_direction_steers_and_leaves_nothing_behind(self):
        english = ["The cat sat on the mat and", "I went to the shop to buy", "She said that the weather was"]
        french = ["Le chat est sur le tapis et", "Je suis allé au magasin pour", "Elle a dit que le temps était"]
        probe = self.lens.probe(english + french, ["english"] * 3 + ["french"] * 3)
        layer = self.lens.info["num_layers"] // 2
        vector = self.lens.contrast_vector(layer)
        self.assertEqual(vector.shape, (self.lens.info["hidden_size"],))
        # The direction is the difference of the two labels' mean activations.
        states = self.lens.capture(english + french, layers=[layer])[:, 0, :]
        np.testing.assert_allclose(vector, states[3:].mean(axis=0) - states[:3].mean(axis=0), atol=1e-4)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), float(probe.contrast_norm[layer]), places=3)
        before = self.lens.interventions()
        plain, steered = self.lens.steer_compare("My brother and I went to the", layer, 6.0, max_tokens=8)
        same, _ = self.lens.steer_compare("My brother and I went to the", layer, 0.0, max_tokens=8)
        self.assertNotEqual(plain, steered)
        self.assertEqual(plain, same)
        self.assertEqual(self.lens.interventions(), before)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.contrast_vector(999)

    def test_a_patching_estimate_follows_the_exact_sweep(self):
        prompts = ("The capital of France is", "The capital of Italy is", " Paris", " Rome")
        exact = self.lens.patching(*prompts)
        estimate = self.lens.patching(*prompts, estimate=True)
        self.assertEqual(estimate.target_metric, exact.target_metric)
        for site in ("attn_out", "mlp_out", "head"):
            a, b = exact.restored(site).ravel(), estimate.restored(site).ravel()
            self.assertEqual(a.shape, b.shape)
            self.assertGreater(float(np.corrcoef(a, b)[0, 1]), 0.8, site)

    def test_path_patching_separates_the_direct_path(self):
        prompts = ("The capital of France is", "The capital of Italy is", " Paris", " Rome")
        layers, heads = self.lens.info["num_layers"], self.lens.info["attention_heads"]
        direct = self.lens.path_patching(*prompts)
        whole = self.lens.patching(*prompts, sites=["head"]).restored("head")
        self.assertEqual(direct.shape, (layers, heads))
        # The last layer's heads only reach the output directly.
        np.testing.assert_allclose(direct[-1], whole[-1], atol=2e-3)
        into = self.lens.path_patching(*prompts, receiver=(layers - 1, 0))
        self.assertTrue(np.all(into[-1] == 0.0))
        self.assertGreater(float(np.abs(into[:-1]).max()), 0.0)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.path_patching(*prompts, receiver=(layers, 0))

    def test_an_attribution_adds_up_to_the_logit_difference(self):
        prompt = "The capital of France is"
        result = self.lens.attribution(prompt, " Paris", " Rome")
        layers, heads = self.lens.info["num_layers"], self.lens.info["attention_heads"]
        self.assertEqual(result.heads.shape, (layers, heads))
        self.assertEqual((result.position, result.answer, result.wrong), (4, " Paris", " Rome"))
        parts = result.embed + result.constant + float(result.attn.sum()) + float(result.mlp.sum())
        self.assertAlmostEqual(parts, result.total, places=2)
        np.testing.assert_allclose(result.heads.sum(axis=1) + result.attn_bias, result.attn, atol=2e-2)
        self.lens.generate(prompt, max_tokens=1)
        logits = self.lens.logits(4, [" Paris", " Rome"])
        self.assertAlmostEqual(result.total, float(logits[0] - logits[1]), places=2)
        self.assertEqual(len(result.top(3)), 3)
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.attribution(prompt, " Paris", position=9)

    def test_a_sweep_finds_where_the_country_is_and_matches_a_patch_by_hand(self):
        source, target = "The capital of France is", "The capital of Italy is"
        result = self.lens.patching(source, target, " Paris", " Rome")
        layers = self.lens.info["num_layers"]
        self.assertEqual(result.grids["resid_pre"].shape, (layers, 5))
        self.assertEqual(result.grids["head"].shape, (layers, self.lens.info["attention_heads"]))
        self.assertGreater(result.source_metric, result.target_metric)
        restored = result.restored("resid_pre")
        # Only the country differs: early on it is all at the country's position, at the end at the last.
        self.assertAlmostEqual(float(restored[0, 3]), 1.0, places=3)
        self.assertLess(np.abs(restored[:, :3]).max(), 1e-3)
        self.assertGreater(float(restored[-1, 4]), 0.5)
        self.assertEqual(result.top("resid_pre", 1)[0][1], 3)

        self.lens.generate(source, max_tokens=1)
        values = self.lens.activation(visit=3, position=3)
        with self.lens.patch(layer=3, position=3, values=values):
            self.lens.generate(target, max_tokens=1)
            paris, rome = self.lens.logits(4, [" Paris", " Rome"])
        self.assertAlmostEqual(float(paris - rome), float(result.grids["resid_pre"][3, 3]), delta=2e-2)


GPT2 = ROOT / "models" / "gpt2"
DICTIONARY = "gpt2-res-jb-8"


@unittest.skipUnless(BINARY.exists() and (GPT2 / "sae" / DICTIONARY / "cfg.json").exists(),
                     f"no engine binary at {BINARY} or no dictionary {DICTIONARY} under {GPT2}")
class FeatureTest(unittest.TestCase):
    """Sparse autoencoder features, against GPT-2 small and its published layer-8 dictionary."""

    @classmethod
    def setUpClass(cls):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        cls.server = subprocess.Popen(
            [str(BINARY), "serve", "--model", str(GPT2), "--port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        cls.lens = tensorlens.Client(f"http://127.0.0.1:{port}")
        for _ in range(400):
            try:
                cls.lens.info
                return
            except tensorlens.TensorlensError:
                time.sleep(0.05)
        cls.tearDownClass()
        raise RuntimeError("the engine did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=10)

    def test_features_can_be_read_removed_and_steered(self):
        self.assertEqual([entry["name"] for entry in self.lens.info["dictionaries"]], [DICTIONARY])
        prompt = "The Eiffel Tower is in Paris, the capital of"
        run = self.lens.generate(prompt, max_tokens=1)
        last = run.prompt_tokens - 1
        reading = self.lens.features(last, top=5)
        self.assertEqual(len(reading["hits"]), 5)
        self.assertGreater(reading["explained"], 0.7)
        self.assertLess(reading["active"], 300)
        top = reading["hits"][0]
        self.assertTrue(top["promotes"] and top["examples"])
        detail = self.lens.feature(top["feature"], top=3)
        self.assertEqual(detail["feature"], top["feature"])
        for example in detail["examples"]:
            self.assertEqual(len(example["tokens"]), len(example["activations"]))
        with self.lens.ablate_feature(top["feature"]):
            self.lens.generate(prompt, max_tokens=1)
            after = {hit["feature"]: hit["activation"] for hit in self.lens.features(last, top=64)["hits"]}
            self.assertLess(after.get(top["feature"], 0.0), 0.25 * top["activation"])
        other = reading["hits"][4]
        with self.lens.steer_feature(other["feature"], 30.0):
            self.lens.generate(prompt, max_tokens=1)
            self.assertEqual(self.lens.features(last, top=1)["hits"][0]["feature"], other["feature"])
        self.assertEqual(self.lens.interventions(), [])
        with self.assertRaises(tensorlens.TensorlensError):
            self.lens.feature(10 ** 6)


if __name__ == "__main__":
    unittest.main()

import unittest
from dataclasses import replace
import tomllib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fedlara.dual import SharedModules, orthogonal
from fedlara.feedback import Feedback, DualPolicy, effective_gram, anomaly, majority_cluster, risk_distance


class TinyLoRA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(3, 2, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 3, bias=False)})
        self.scaling = {"default": 1.0}

    def forward(self, x):
        return x + self.lora_B["default"](self.lora_A["default"](x))


class DualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = torch.nn.Sequential(TinyLoRA())
        self.blocks = SharedModules(self.model)
        self.policy = DualPolicy(.001, .05, 1.5, .2, 5, 3)

    def test_beta_bounds_and_legacy_default(self):
        z = np.array([-2., 0., 2.])
        np.testing.assert_array_equal(risk_distance(z, self.policy.beta), np.abs(z))
        np.testing.assert_array_equal(risk_distance(z, 0), [0, 0, 2])
        for beta in (-0.1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                replace(self.policy, beta=beta)

    def test_asymmetric_mapping_preserves_two_sided_rejection(self):
        policy = replace(self.policy, beta=.25)
        server = Feedback(self.blocks, [1]*5, policy)
        scores = np.array([0., 3., 4., 5., 8.])
        def train(i, state, rates):
            return {"0": np.zeros_like(state["0"])}
        with patch("fedlara.feedback.anomaly", return_value=scores):
            report = server.run_round(train)["0"]
            following = server.run_round(train)["0"]
        z = (scores - scores.mean()) / scores.std()
        distance = np.abs(z) * [.25, .25, 1, 1, 1]
        trust = np.exp(-distance)
        self.assertEqual(report["accepted"], [False, True, True, True, False])
        np.testing.assert_allclose(report["risk_distance"], distance)
        np.testing.assert_allclose(report["risks"], 1-trust)
        np.testing.assert_allclose(following["lambda_used"], .001+.049*(1-trust))
        trust[[0, 4]] = 0
        np.testing.assert_allclose(report["weights"], trust/trust.sum())

    def test_asymmetric_memory(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "dual_sf01_asym.toml"
        policy = DualPolicy(**tomllib.loads(path.read_text())["dual"])
        self.assertEqual((policy.beta, policy.rho_up, policy.rho_down), (.15, .3, .9))
        for up, down in [(-.1, .9), (.9, .3), (.3, 1), (.3, float("nan"))]:
            with self.assertRaises(ValueError):
                replace(policy, rho_up=up, rho_down=down)
        server = Feedback(self.blocks, [1]*5, policy)
        scores = np.arange(5.0)
        def train(i, start, rates):
            return {"0": np.zeros_like(start["0"])}
        with patch("fedlara.feedback.anomaly", side_effect=[scores, scores[::-1], scores]):
            first = server.run_round(train)["0"]
            second = server.run_round(train)["0"]
            with patch("fedlara.feedback.majority_cluster", return_value=np.zeros(5, bool)):
                held = server.run_round(train)["0"]
        self.assertEqual(first["current_risks"], first["risks"])
        old, new = np.array(first["risks"]), np.array(second["current_risks"])
        expected = np.where(new > old, .3*old + .7*new, .9*old + .1*new)
        np.testing.assert_allclose(second["risks"], expected)
        np.testing.assert_allclose(second["weights"], (1-expected)/(1-expected).sum())
        np.testing.assert_allclose(second["lambda_next"], .05*expected)
        self.assertEqual(held["decision"], "hold")
        self.assertEqual(held["risks"], second["risks"])
        self.assertEqual(held["lambda_next"], second["lambda_next"])

    def test_effective_gram(self):
        rng = np.random.default_rng(7)
        starts, changes = rng.normal(size=(2, 6, 14))

        def dense(row):
            return row[6:].reshape(4, 2) @ row[:6].reshape(2, 3)

        x = np.stack([(dense(s+d)-dense(s)).flatten() for s, d in zip(starts, changes)])
        gram = effective_gram(starts, changes, (2, 3))
        np.testing.assert_allclose(gram, x @ x.T)
        self.assertTrue(np.all(anomaly(gram) >= 0))
        np.testing.assert_array_equal(anomaly(gram * 0), np.zeros(6))

    def test_single_first_round_then_dual_even_when_every_risk_is_zero(self):
        server = Feedback(self.blocks, [1]*5, DualPolicy(0, .05, 2, .2, 5, 3))
        x = torch.randn(4, 3)
        start = self.blocks.read()
        opt = torch.optim.AdamW(self.model.parameters(), lr=.01, weight_decay=0)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            self.model(x).square().mean().backward()
            opt.step()
        expected = self.blocks.read()["0"] - start["0"]
        hooks = []

        def loss(batch):
            hooks.append(len(self.model[0]._forward_hooks))
            return self.model(batch).square().mean()

        def train(i, state, rates):
            delta = self.blocks.train_local(state, [x, x], loss, rates, .01)
            if server.completed_rounds == 0:
                self.assertIsNone(rates)
                np.testing.assert_allclose(delta["0"], expected)
            else:
                self.assertEqual(rates, {"0": 0.0})
            return delta

        with patch("fedlara.feedback.anomaly", return_value=np.zeros(5)):
            first = server.run_round(train)["0"]
            second = server.run_round(train)["0"]
        self.assertEqual((first["training_mode"], second["training_mode"]), ("single", "dual"))
        self.assertEqual(hooks, [0]*10 + [1]*10)
        self.assertEqual(len(self.model[0]._forward_hooks), 0)

    def test_default_feedback_without_floor(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "dual.toml"
        policy = DualPolicy(**tomllib.loads(path.read_text(encoding="utf-8"))["dual"])
        server = Feedback(self.blocks, [1]*5, policy)
        with patch("fedlara.feedback.anomaly", return_value=np.arange(5, dtype=float)):
            first = server.run_round(lambda i, s, rates: s)["0"]
            second = server.run_round(lambda i, s, rates: s)["0"]
        self.assertEqual(first["lambda_used"], [0.0]*5)
        self.assertEqual(second["lambda_used"][2], 0.0)
        np.testing.assert_allclose(second["lambda_used"], .05*(1-np.exp(-np.abs(first["z"]))))

    def test_single_keeps_filtering_and_recomposition_without_private_branch(self):
        single = Feedback(self.blocks, [1]*5, self.policy, method="single")
        dual = Feedback(self.blocks, [1]*5, self.policy, method="dual")
        def train(i, start, rates):
            self.assertIsNone(rates)
            return {"0": np.full_like(start["0"], i+1)}

        with patch("fedlara.feedback.anomaly", return_value=np.array([1.,2.,3.,4.,30.])):
            first = single.run_round(train)["0"]
            reference = dual.run_round(train)["0"]
            np.testing.assert_array_equal(single.state["0"], dual.state["0"])
            for key in ("scores", "weights", "risks", "accepted", "sensitive"):
                self.assertEqual(first[key], reference[key])
            self.assertTrue(first["sensitive"])
            for _ in range(2):
                report = single.run_round(train)["0"]
                self.assertEqual(report["method"], "single")
                self.assertEqual(report["training_mode"], "single")
                self.assertEqual(report["local_start"], first["accepted"])
                self.assertEqual(report["lambda_used"], [0.0]*5)
                self.assertEqual(report["lambda_next"], [0.0]*5)

    def test_temporary_cleanup_and_real_second_derivative(self):
        x = torch.randn(4, 3)
        original = self.model(x).detach()
        with self.blocks.temporary() as local:
            a, b = local["0"]
            self.assertGreater(a.norm().item(), 0)
            torch.testing.assert_close(self.model(x), original)
            with torch.no_grad():
                b.fill_(1)
            self.assertFalse(torch.equal(self.model(x), original))
        torch.testing.assert_close(self.model(x), original)
        start = self.blocks.read()
        def run(rate):
            torch.manual_seed(12)
            return self.blocks.train_local(start, [x, x], lambda t: self.model(t).square().mean(),
                                           {"0": rate}, 0.01)["0"]
        self.assertFalse(np.allclose(run(0), run(1)))
        self.assertEqual(len(self.model[0]._forward_hooks), 0)
        self.assertEqual(len(self.model.state_dict()), 2)
        self.assertEqual(orthogonal(*(torch.zeros(3) for _ in range(4))).item(), 0)

    def test_feedback_and_recomposition(self):
        server = Feedback(self.blocks, [1]*5, self.policy)
        def train(i, start, rates):
            return {"0": np.full_like(start["0"], i+1)}
        with patch("fedlara.feedback.anomaly", return_value=np.array([1.,2.,3.,4.,30.])):
            first = server.run_round(train)["0"]
            second = server.run_round(train)["0"]
        self.assertEqual(first["accepted"], [True]*4+[False])
        self.assertTrue(first["sensitive"])
        self.assertEqual(second["local_start"], first["accepted"])
        self.assertEqual(first["lambda_next"], second["lambda_used"])
        trust = np.exp(-np.abs(first["z"]))
        np.testing.assert_allclose(first["risks"], 1-trust)
        np.testing.assert_allclose(first["lambda_next"], .001+.049*(1-trust))
        trust[-1] = 0
        np.testing.assert_allclose(first["weights"], trust/trust.sum())

    def test_no_majority(self):
        policy = DualPolicy(.001, .05, 2, .2, .1, 3)
        z = np.array([[0.], [0.], [0.], [2.], [2.], [2.]])
        self.assertFalse(majority_cluster(z, policy).any())
        server = Feedback(self.blocks, [1]*6, policy)
        old = server.state["0"].copy()
        with patch("fedlara.feedback.anomaly", return_value=z[:, 0]):
            report = server.run_round(lambda i, s, rates: s)["0"]
        self.assertEqual(report["decision"], "hold")
        np.testing.assert_array_equal(server.state["0"], old)
        self.assertEqual(report["lambda_used"], report["lambda_next"])

import unittest
from dataclasses import replace
import numpy as np
from fedlara.defense import Policy, aggregate_layer, anomaly_scores, adaptive_scores


class DefenseTests(unittest.TestCase):
    policy = Policy(0.5, 0.5, 0.5, 1, 1, 2, 1)

    def test_adaptive_relative_scale(self):
        x = np.array([[1, 0], [1, .01], [.99, .02], [1, -.01], [1, .5]])
        np.testing.assert_allclose(adaptive_scores(x), adaptive_scores(x*50), atol=1e-6)
        self.assertGreater(adaptive_scores(x)[-1], .5)
        np.testing.assert_array_equal(adaptive_scores(np.zeros_like(x)), np.zeros(5))

    def test_adaptive_inliers_preserve_fedavg(self):
        new, _ = aggregate_layer([0], [[1], [2], [3]], [2, 1, 1],
                                 replace(self.policy, adaptive=True), [.2, .1, .3])
        np.testing.assert_allclose(new, [1.75])

    def test_centered_identical_reference(self):
        new, _ = self.apply([[1, 0], [1, 0], [0, 9]], [0, 0, .8], centered=True)
        np.testing.assert_allclose(new, [4, 4])

    def apply(self, x, scores, **options):
        return aggregate_layer([3, 4], x, np.ones(len(x)),
                               replace(self.policy, **options), scores)

    def test_weighted_delta(self):
        new, _ = aggregate_layer([1], [[2], [4]], [1, 3], self.policy, [0, 0])
        np.testing.assert_allclose(new, [4.5])

    def test_recover_and_clip(self):
        new, log = self.apply([[1, 0], [1, 0], [100, 20]], [0, 0, .6])
        np.testing.assert_allclose(new, [4, 4])
        self.assertEqual(log["recovered"], 1)
        self.assertGreater(log["weights"][2], 0)

    def test_reject_orthogonal(self):
        new, log = self.apply([[1, 0], [1, 0], [0, 7]], [0, 0, .6])
        np.testing.assert_allclose(new, [4, 4])
        self.assertEqual(log["weights"][2], 0)

    def test_boundary_rollback(self):
        new, log = self.apply([[1, 0], [2, 0]], [.25, .75])
        self.assertEqual(log["risk"], .5)
        self.assertGreater(log["candidate_norm"], 0)
        np.testing.assert_array_equal(new, [3, 4])

    def test_no_reference(self):
        new, log = self.apply([[1, 0], [1, 1]], [.5, .9], gate=False)
        self.assertEqual(log["decision"], "no_weight")
        np.testing.assert_array_equal(new, [3, 4])

    def test_one_reference(self):
        new, log = self.apply([[1, 0], [8, 1]], [0, .7])
        self.assertEqual(log["weights"], [1, 0])
        np.testing.assert_array_equal(new, [4, 4])

    def test_zero_reference(self):
        new, _ = self.apply([[0, 0], [0, 0], [8, 1]], [0, 0, .7])
        np.testing.assert_array_equal(new, [3, 4])

    def test_detector(self):
        x = np.array([[1., 0]] * 4 + [[0, 1]])
        np.testing.assert_array_equal(anomaly_scores(x) >= .5, [False]*4 + [True])
        np.testing.assert_array_equal(anomaly_scores(np.zeros_like(x)), np.zeros(5))

    def test_end_to_end(self):
        x = np.array([[1., 0]] * 4 + [[.5, 5.]])
        new, report = self.apply(x, None)
        self.assertEqual(report["recovered"], 1)
        self.assertTrue(3.9 < new[0] < 4)
        self.assertEqual(new[1], 4)
        dropped, _ = self.apply(x, None, recover=False)
        np.testing.assert_array_equal(dropped, [4, 4])

    def test_invalid(self):
        for score in [np.nan, -1, 2]:
            with self.assertRaises(ValueError):
                self.apply([[1, 2]], [score])
        with self.assertRaises(ValueError):
            self.apply([[1, np.inf]], [0])

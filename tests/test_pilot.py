import unittest
import numpy as np
from fedlara.defense import Policy
from scripts.analyze_pilot import analyze, summarize


class AnalysisTests(unittest.TestCase):
    def test_paired_reference(self):
        rng = np.random.default_rng(89)
        cache = {}
        for i in range(6):
            clean = rng.normal(size=(10, 1024)).astype("f")
            cache[str(i)] = np.vstack([clean[0], clean, clean[:2]])
        policy = Policy(.5, .5, .5, 1., 2, 2, 1.)
        rows = analyze(cache, 1, policy)
        summary = summarize([r for r in rows if r["scenario"] == "localized"], .5)
        self.assertEqual(summary["scores"]["positives"], 4)
        self.assertEqual(summary["scores"]["negatives"], 56)
        self.assertEqual(summary["scores"]["tp"], 4)
        paired = [r for r in rows if r["scenario"] == "text"]
        self.assertTrue(all(r["avg"] == 0 and r["raw_err"] == 0 for r in paired))
        self.assertEqual(len(rows), 18)

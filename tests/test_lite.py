import unittest
from scripts.huatuo_lite import partition


class LiteTest(unittest.TestCase):
    def test_complete_disjoint_holdout(self):
        rows = [dict(id=i, question=f"Q{i}", answer=f"A{i}text") for i in range(8)]
        rows[0]["answer"] = "A1other"
        rows[2]["question"] = "q3?"
        cfg = dict(train=4, validation=2, test=2, seed=42, answer_chars=2)
        result = partition(rows, cfg)
        self.assertEqual(result, partition(rows, cfg))
        self.assertEqual([r["source_id"] for r in result["train"]], [f"lite:{i}" for i in range(4)])
        self.assertEqual(len({r["source_id"] for group in result.values() for r in group}), 8)
        with self.assertRaises(ValueError):
            partition(rows + rows[:1], cfg)

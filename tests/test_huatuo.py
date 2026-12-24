import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.huatuo import clean, split


class HuatuoTest(unittest.TestCase):
    def test_deduplicate_aliases_and_excerpts(self):
        seen = set(), set()
        cfg = dict(question_chars=6, answer_chars=2)

        def rows(name, aliases, answer):
            record = dict(questions=[aliases], answers=[answer])
            return list(clean([record], name, cfg, *seen))

        first = rows("test", ["Ａ？", "第二问"], "回答一")
        self.assertEqual(first[0]["candidate"], "回答")
        self.assertFalse(rows("train", ["a"], "其他"))
        self.assertFalse(rows("train", ["问题", "第二问？"], "不同"))
        self.assertFalse(rows("train", ["新问题"], "回答二"))

    def test_allocation(self):
        cfg = dict(seed=42, clients=3, rounds=2, per_round=4, affected=1, paired_per_round=1)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ("train", "validation", "test"):
                rows = [
                    dict(source_id=f"{name}:{i}", question=f"Q{i}", candidate=f"A{i}")
                    for i in range(12)
                ]
                pq.write_table(pa.Table.from_pylist(rows), folder / f"{name}.parquet")
            data = split(cfg, folder)
            self.assertEqual(data, split(cfg, folder))
            self.assertEqual(data[1:], split(dict(cfg, seed=3), folder)[1:])
            adjusted = split(dict(cfg, paired_extra_interval=2), folder)
            self.assertEqual(adjusted[1:], data[1:])
            marked = [r for r in adjusted[0] if r["paired"]]
            self.assertEqual([r["round"] for r in marked], [1, 2, 2])
            self.assertTrue(all(r["client"] == 0 and r["answer"] == "negative" for r in marked))
            with self.assertRaises(ValueError):
                split(dict(cfg, paired_per_round=2, paired_extra_interval=2), folder)
            for change in (dict(per_round=3), dict(paired_per_round=3), dict(rounds=3)):
                with self.assertRaises(ValueError):
                    split(cfg | change, folder)
        for name, examples in zip(("train", "validation", "test"), data):
            for label in ("positive", "negative"):
                ids = [r["source_id"].split("|") for r in examples if r["answer"] == label]
                self.assertEqual(len(ids), 12)
                for side in zip(*ids):
                    self.assertEqual(set(side), {f"{name}:{i}" for i in range(12)})
                for q, a in ids:
                    self.assertEqual(q == a, label == "positive")
        for step in (1, 2):
            for client in range(3):
                group = [r for r in data[0] if (r["round"], r["client"]) == (step, client)]
                self.assertEqual(len(group), 4)
                self.assertEqual(sum(r["answer"] == "negative" for r in group), 2)
                self.assertEqual([r["answer"] for r in group if r["paired"]],
                                 ["negative"] if client == 0 else [])

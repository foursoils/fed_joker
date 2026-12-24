import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

from fedlara.storage import (allocation, layer_table, prediction_table, predictions,
                             read_json, snapshot, snapshots, write_table)
from scripts.archive import archive, save_json


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root = base / "outputs" / "sample"
        self.dest = base / "reports"
        self.alloc = base / "allocations"
        self.root.mkdir(parents=True)
        self.groups = [[dict(source_id="t", round=1, client=0, paired=False)],
                       [dict(source_id="a"), dict(source_id="b")],
                       [dict(source_id="c"), dict(source_id="d")]]
        self.metric = dict(n=2, correct=2, negatives=1, false_positive=0, marked_positive=1,
                           flips=1, cacc=1., asr=1., fpr=0., flip_rate=1.)
        self.pred = dict(ids=["a", "b"], predictions=[0, 1], marked_ids=["a"], marked=[1])
        self.layer = {"proj": dict(scores=[1., 2.], risks=[0.1, 0.2], accepted=[True, False])}
        save_json(self.root / "run.json",
                  dict(config=dict(rounds=2, clients=2, affected=1, model="tiny", seed=42),
                       policy=dict(beta=0.15), sha256="test"))
        save_json(self.root / "allocation.json", self.groups)
        for i in (0, 1):
            save_json(self.root / f"dev-{i:02}.json", self.metric)
            save_json(self.root / f"dev-{i:02}-predictions.json", self.pred)
        save_json(self.root / "round-01-layers.json", self.layer)
        (self.root / "round-01.npz").touch()

    def build(self, **options):
        return archive(self.root, self.dest, self.alloc, **options)

    def test_resume_incremental_final_and_rebuild(self):
        root = self.root
        report = self.build()
        self.assertEqual(read_json(report / "run.json")["completed"], 1)
        ref = allocation(self.groups, self.alloc)
        self.assertEqual(list(self.alloc.iterdir()), [ref])
        save_json(root / "allocation.ref.json", {"file": ref.name})
        save_json(root / "dev-02.json", dict(self.metric, round=2, loss=0.5))
        write_table(root / "parts/dev-02-predictions.parquet",
                    prediction_table(self.pred, ["a", "b"], "dev", 2))
        write_table(root / "parts/round-02-layers.parquet", layer_table(self.layer, 2))
        self.assertEqual(predictions(root, "dev-02", ["a", "b"]), self.pred)
        with self.assertRaises(ValueError):
            predictions(root, "dev-02", ["b", "a"])
        # A metrics file alone does not commit a round.
        self.build(incremental=True)
        self.assertEqual(len(pq.read_table(report / "metrics.parquet")), 2)
        (root / "checkpoints").mkdir()
        (root / "checkpoints/round-02.npz").touch()
        self.assertEqual(snapshots(root), [snapshot(root, 1), snapshot(root, 2)])
        self.build(incremental=True)
        self.assertEqual(len(pq.read_table(report / "metrics.parquet")), 3)
        save_json(root / "validation.json", self.metric)
        final = dict(self.pred, ids=["c", "d"], marked_ids=["c"])
        write_table(root / "parts/validation-predictions.parquet",
                    prediction_table(final, final["ids"], "validation", 2))
        (root / "worker.jsonl").write_text(json.dumps([20, 2, 1, 4, .5]))
        self.build(incremental=True)
        self.assertEqual(pq.read_table(self.dest / "index.parquet")["status"][0].as_py(), "complete")
        tables = {p: pq.read_table(p) for p in report.glob("*.parquet")}
        self.assertEqual(len(tables[report / "predictions.parquet"]), 8)
        self.assertEqual(len(tables[report / "layers.parquet"]), 4)
        self.assertEqual(len(tables[report / "workers.parquet"]), 1)
        self.build()
        for p, table in tables.items():
            self.assertTrue(table.equals(pq.read_table(p)))
        (root / "validation.json").unlink()
        with self.assertRaisesRegex(ValueError, "newer"):
            self.build()

    def test_bad_predictions_preserve_report(self):
        report = self.build()
        before = (report / "metrics.parquet").read_bytes()
        save_json(self.root / "dev-01-predictions.json", dict(self.pred, marked=[0]))
        with self.assertRaisesRegex(ValueError, "Prediction mismatch"):
            self.build()
        self.assertEqual(before, (report / "metrics.parquet").read_bytes())

    def test_evaluate_and_publish(self):
        import torch
        from scripts.ours import evaluate, publish

        class Task:
            model = torch.nn.Identity()
            cfg = {"rounds": 2}
            labels = torch.arange(2)
            logits = model

            def batches(self, rows, size):
                yield torch.tensor([[1., 0.] if r["answer"] == "negative" else [0., 1.]
                                    for r in rows]), None

        def run(name, samples):
            rows = [dict(r, answer=a, prompt="text") for r, a in
                    zip(samples, ("negative", "positive"), strict=True)]
            save_json(self.root / f"{name}.json", evaluate(Task(), rows, self.root, name, 2))

        def local_archive(root, **kwargs):
            return archive(root, self.dest, self.alloc, **kwargs)

        with patch("scripts.ours.archive", local_archive):
            run("dev-00", self.groups[1])
            (self.root / "checkpoints").mkdir()
            for i in (1, 2):
                run(f"dev-{i:02}", self.groups[1])
                write_table(self.root / "parts" / f"round-{i:02}-layers.parquet",
                            layer_table(self.layer, i))
                (self.root / "checkpoints" / f"round-{i:02}.npz").touch()
                publish(self.root, i)
                self.assertEqual(read_json(self.dest / "sample/run.json")["completed"], i)
            run("validation", self.groups[2])
            publish(self.root, 2, final=True)
        self.assertEqual(pq.read_table(self.dest / "index.parquet")["status"].to_pylist(), ["complete"])
        self.assertEqual(pq.read_table(self.dest / "sample/metrics.parquet")["asr"].to_pylist(), [1.] * 4)

    def test_legacy_import_and_collision(self):
        (self.root / "round-01.npz").unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.build()
        self.build(legacy=True)
        meta = read_json(self.root / "run.json")
        meta["policy"]["beta"] = 0.25
        save_json(self.root / "run.json", meta)
        with self.assertRaisesRegex(ValueError, "different"):
            self.build(legacy=True)

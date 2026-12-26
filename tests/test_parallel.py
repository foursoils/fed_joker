"""Exercise actual spawned client scheduling with a tiny CPU LoRA."""

import copy
import tempfile
import unittest
from concurrent.futures import Future
from threading import Event
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import parallel_clients as pc
from scripts.verify_parallel import verify
from scripts.ours import checkpoint, restore
from fedlara.feedback import Feedback, DualPolicy
from fedlara.core.config import Runtime
from scripts.ours import run_training


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict(
            {"default": torch.nn.Linear(3, 2, bias=False)}
        )
        self.lora_B = torch.nn.ModuleDict(
            {"default": torch.nn.Linear(2, 3, bias=False)}
        )
        self.scaling = {"default": 1.0}

    def forward(self, x):
        return x + self.lora_B["default"](self.lora_A["default"](x))


class Task:
    def __init__(self):
        self.cfg = dict(per_round=4, lr=0.001, accumulate=4)
        self.model = torch.nn.Sequential(Layer())
        self.labels = torch.tensor([0, 1])

    def logits(self, x):
        return self.model(x)

    def batches(self, rows, size):
        return [
            (torch.tensor([[float(r["client"]), r["x"], 1.0]]), torch.tensor([r["y"]]))
            for r in rows
        ]


def init_cpu(cfg):
    pc.progress_file = None
    torch.set_num_threads(1)
    torch.cuda.get_rng_state = torch.get_rng_state
    torch.cuda.set_rng_state = torch.set_rng_state
    torch.cuda.reset_peak_memory_stats = lambda: None
    torch.cuda.max_memory_allocated = lambda: 0
    task = Task()
    pc.helper = task, pc.SharedModules(task.model)


class SchedulingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.task = Task()
        self.shared = pc.SharedModules(self.task.model)
        self.server = Feedback(
            self.shared, [4] * 5, DualPolicy(0, 0.05, 2, 0.2, 1.8, 3)
        )
        self.server.completed_rounds = 1
        self.server.rates["0"][:] = np.arange(5) * 0.01
        self.server.cache[1, "0"] = self.server.state["0"] + 0.01
        self.rows = [
            dict(client=i, round=r, paired=False, x=float(j), y=j % 2)
            for r in (1, 2)
            for i in range(5)
            for j in range(4)
        ]

    def test_spawned_worker_matches_serial_including_cache_and_odd_tail(self):
        self.check_workers(2)

    def test_three_workers_match_serial(self):
        self.check_workers(3)

    def test_refill_while_first_two_clients_still_busy(self):
        self.server.completed_rounds = 0
        refilled = Event()
        started = [Event() for _ in range(3)]
        seed = (np.array([1]), np.array([2]))

        def run(job):
            i = job[0]
            if i < 3:
                started[i].set()
            if i < 2:
                self.assertTrue(refilled.wait(5))
            if i == 2:
                self.assertTrue(all(e.wait(5) for e in started))
            if i == 3:
                refilled.set()
            return i, {"0": np.full_like(job[1]["0"], i)}, [float(i)], seed, 0

        class Executor:
            def submit(self, fn, job):
                future = Future()
                future.set_result(run(job))
                return future

        with patch.object(pc, "rng", return_value=seed), patch.object(pc, "set_rng"), patch.object(
            pc, "train_one", side_effect=lambda task, shared, job, progress: run(job)
        ):
            _, losses, _ = pc.paired_round(
                self.server, self.task, self.shared, self.rows, Executor(), workers=3
            )
        self.assertEqual(losses, list(range(5)))

    def test_five_clients_concurrent_with_second_group(self):
        self.server = Feedback(
            self.shared, [4]*10, DualPolicy(0, .05, 2, .1, 1.8, 3, beta=.15)
        )
        self.server.completed_rounds = 1
        self.server.rates["0"][:] = np.arange(10)*.005
        self.server.cache[8,"0"] = self.server.state["0"]+.01
        self.rows = [dict(client=i,round=r,paired=False,x=float(j),y=j%2)
                     for r in (1,2) for i in range(10) for j in range(4)]
        self.check_workers(5)

    def test_resume_without_memory_rejects_legacy_history(self):
        policy = DualPolicy(0, .05, 2, .1, 5, 3, beta=.15)
        original = Feedback(self.shared, [4]*5, policy)
        restored = Feedback(self.shared, [4]*5, policy)
        def train(i, start, rates):
            return {"0": np.full_like(start["0"], i+1)}
        scores = np.arange(5.0)
        with tempfile.TemporaryDirectory() as folder, patch.object(
            torch.cuda, "get_rng_state", torch.get_rng_state
        ), patch.object(torch.cuda, "set_rng_state", torch.set_rng_state):
            path = Path(folder) / "round.npz"
            with patch("fedlara.feedback.anomaly", return_value=scores):
                original.run_round(train)
            checkpoint(path, original)
            restore(path, restored)
            with patch("fedlara.feedback.anomaly", return_value=scores[::-1]):
                self.assertEqual(original.run_round(train), restored.run_round(train))
            np.testing.assert_array_equal(original.state["0"], restored.state["0"])
            with np.load(path, allow_pickle=False) as data:
                self.assertNotIn("h0", data.files)
                fields = dict(data)
            np.savez(path, **fields, h0=np.zeros(5))
            with self.assertRaisesRegex(ValueError, "contains risk memory"):
                restore(path, restored)

    def check_workers(self, workers):
        with patch.object(pc, "initialize", init_cpu), patch.object(
            torch.cuda, "get_rng_state", torch.get_rng_state
        ), patch.object(torch.cuda, "set_rng_state", torch.set_rng_state), patch.object(
            torch.cuda, "max_memory_allocated", return_value=0
        ), pc.pool(
            {}, workers=workers
        ) as executor, tempfile.TemporaryDirectory() as folder:
            before = copy.deepcopy(self.server.state)
            verify(
                self.task,
                self.shared,
                self.server,
                self.rows,
                executor,
                Path(folder) / "ok.json",
                workers=workers,
            )
            np.testing.assert_array_equal(before["0"], self.shared.read()["0"])
            self.assertEqual(self.server.completed_rounds, 1)

    def test_wrong_partition_rejected(self):
        self.rows[20]["client"] = 4
        with patch.object(pc, "rng", return_value=None), self.assertRaises(ValueError):
            pc.paired_round(self.server, self.task, self.shared, self.rows, None)

    def test_serial_matches_previous_loop_and_resumes_before_validation(self):
        # The original serial loop did not dispatch jobs or reset RNG per client.
        cfg = self.task.cfg
        cfg.update(rounds=2, clients=5, affected=0, seed=123, model="tiny")
        meta = dict(config=cfg, policy={}, sha256="test")
        runtime = Runtime(1, 1, 2)
        reference = copy.deepcopy(self.server)
        seed = torch.get_rng_state()

        def train(i, state, rates):
            part = self.rows[20 + i * 4:24 + i * 4]
            return self.shared.train_local(
                state, self.task.batches(part, 1),
                lambda b: torch.nn.functional.cross_entropy(self.task.logits(b[0]), b[1]),
                rates, cfg["lr"], accumulate=cfg["accumulate"])

        reference.run_round(train)
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(seed)
        with tempfile.TemporaryDirectory() as folder, patch.object(
            torch.cuda, "get_rng_state", torch.get_rng_state
        ), patch.object(torch.cuda, "set_rng_state", torch.set_rng_state), patch.object(
            torch.cuda, "max_memory_allocated", return_value=0
        ), patch.object(torch.cuda, "reset_peak_memory_stats"), patch(
            "scripts.ours.archive"
        ), patch("scripts.ours.evaluate", return_value={"n": 2}) as evaluate, patch.object(
            self.task.model, "save_pretrained", create=True, side_effect=[OSError("interrupted"), None]
        ):
            root = Path(folder)
            (root / "checkpoints").mkdir()
            (root / "dev-00.json").write_text("{}")
            with self.assertRaisesRegex(OSError, "interrupted"):
                run_training(self.task, self.shared, self.server, self.rows, [], [], root, meta, runtime)
            restored = copy.deepcopy(reference)
            restored.completed_rounds = 0
            restore(root / "checkpoints/round-02.npz", restored)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
            for field in ("state", "rates", "cache"):
                expected, actual = getattr(reference, field), getattr(restored, field)
                self.assertEqual(expected.keys(), actual.keys())
                for key in expected:
                    np.testing.assert_array_equal(expected[key], actual[key])
            run_training(self.task, self.shared, restored, self.rows, [], [], root, meta, runtime)
            self.assertEqual([c.args[3] for c in evaluate.call_args_list], ["dev-02", "validation"])

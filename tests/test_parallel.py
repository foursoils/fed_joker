"""Exercise actual spawned client scheduling with a tiny CPU LoRA."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import parallel_clients as pc
from scripts.verify_parallel import verify
from scripts.ours import checkpoint, restore
from fedlara.feedback import Feedback, DualPolicy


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

    def test_five_clients_concurrent_with_second_group(self):
        self.server = Feedback(
            self.shared, [4]*10, DualPolicy(0, .05, 2, .1, 1.8, 3, beta=.15, rho_up=.3, rho_down=.9)
        )
        self.server.completed_rounds = 1
        self.server.rates["0"][:] = np.arange(10)*.005
        self.server.history["0"] = np.arange(10)*.1
        self.server.cache[8,"0"] = self.server.state["0"]+.01
        self.rows = [dict(client=i,round=r,paired=False,x=float(j),y=j%2)
                     for r in (1,2) for i in range(10) for j in range(4)]
        self.check_workers(5)

    def test_history_resume(self):
        policy = DualPolicy(0, .05, 2, .1, 5, 3, beta=.15, rho_up=.3, rho_down=.9)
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
            checkpoint(path, self.server)
            with self.assertRaisesRegex(ValueError, "lacks risk history"):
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

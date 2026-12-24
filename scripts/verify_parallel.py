"""Compare serial and paired short updates, including the entire server transition."""

import copy
import json
import sys
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch
from fedlara.storage import snapshot

from fedlara.core.checkpoint import restore
from fedlara.feedback import Feedback, DualPolicy
from fedlara.dual import SharedModules
from fedlara.sentiment import Sentiment
from scripts.ours_data import split
from fedlara.storage import save
from scripts import parallel_clients as pc


class Replay:
    def submit(self, fn, job):
        # Run the odd client first on the same GPU, then rewind for the even client.
        future = Future()
        future.set_result(pc.train_one(self.task, self.shared, job))
        return future


def equal(left, right):
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Keys changed")
        for k in left:
            equal(left[k], right[k])
    elif isinstance(left, (list, tuple)):
        for a, b in zip(left, right, strict=True):
            equal(a, b)
    else:
        np.testing.assert_array_equal(left, right)


def verify(task, shared, server, train, executor, path, workers=2):
    # Use one full accumulation group, matching the actual training schedule.
    limit = task.cfg["accumulate"]
    seed = pc.rng()
    results = []
    for mode in (None, executor):
        trial = copy.deepcopy(server)
        pc.set_rng(seed)
        updates = []
        reports, losses, _ = pc.paired_round(
            trial, task, shared, train, mode, limit=limit, capture=updates, workers=workers
        )
        results.append(
            (updates, losses, reports, trial.state, trial.rates, trial.cache, pc.rng())
        )
    equal(*results)
    pc.set_rng(seed)
    shared.write(server.state)
    info = dict(
        after_round=server.completed_rounds,
        clients=len(server.sizes),
        samples_each=limit,
        execution=type(executor).__name__,
        exact=True,
    )
    save(path, info)
    print("Verified", info, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cfg = json.loads((root / "run.json").read_text())["config"]
    train, _, _ = split(cfg)
    task = Sentiment(cfg)
    shared = SharedModules(task.model)
    server = Feedback(
        shared,
        [cfg["per_round"]] * cfg["clients"],
        DualPolicy(**json.loads((root / "run.json").read_text())["policy"]),
    )
    restore(snapshot(root, 7), server)
    replay = Replay()
    replay.task, replay.shared = task, shared
    verify(task, shared, server, train, replay, root.with_suffix(".replay.json"))

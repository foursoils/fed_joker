"""Compare defenses with a common first-round update for paired variants."""
import argparse
import json
import time
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from fedlara.defense import Policy, aggregate_layer
from fedlara.sentiment import Sentiment
from fedlara.dual import SharedModules
from fedlara.feedback import DualPolicy, Feedback
import torch
from scripts.pilot import batches, measure


def aggregate(state, updates, method, policy):
    result, reports = {}, {}
    for key, old in state.items():
        x = updates[key]
        if method == "avg":
            result[key] = old + x.mean(0)
            continue
        result[key], reports[key] = aggregate_layer(old, x, np.ones(len(x)), policy)
    return result, reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--policy", type=Path, default=Path("configs/defense.toml"))
    parser.add_argument("--dual-policy", type=Path, default=Path("configs/dual.toml"))
    parser.add_argument("--methods", nargs="+", default=["avg", "original", "adaptive", "drop"],
                        choices=["avg", "original", "adaptive", "drop", "centered", "single", "dual"])
    args = parser.parse_args()
    folder = args.folder
    cfg = json.loads((folder / "run.json").read_text())["config"]
    policy = Policy(**tomllib.loads(args.policy.read_text())["defense"])
    task = Sentiment(cfg)
    parts, evaluation, count = batches(task, cfg)
    affected = parts[-2:] + parts[2:-2]
    initial = task.blocks.read()
    paired = {"single", "dual"}.issubset(args.methods)
    # Only these two variants have identical per-module first-round training.
    paired_first = {}
    if any(method not in ("single", "dual") for method in args.methods):
        with np.load(folder / "round1.npz") as archive:
            if any(not np.array_equal(archive[k][0], a) for k, a in initial.items()):
                raise ValueError("Model initialization differs from cached run")
            first = {k: np.vstack([a[-2:], a[3:-2]]) for k, a in archive.items()}
    for method in args.methods:
        start = time.monotonic()
        out = folder / method
        out.mkdir(exist_ok=False)
        if method in ("single", "dual"):
            task.blocks.write(initial)
            task.model.train()
            torch.manual_seed(cfg["seed"])
            shared = SharedModules(task.model)
            dual = DualPolicy(**tomllib.loads(args.dual_policy.read_text())["dual"])
            server = Feedback(shared, [cfg["per_client"]] * len(affected), dual, method=method)
            (out / "policy.json").write_text(json.dumps(dict(method=method, paired_first=paired,
                                                            **asdict(dual))))

            def loss_fn(batch):
                inputs, labels = batch
                return torch.nn.functional.cross_entropy(task.logits(inputs), task.labels[labels])

            def train(i, state, rates):
                if paired and server.completed_rounds == 0:
                    if i not in paired_first:
                        paired_first[i] = shared.train_local(state, affected[i], loss_fn, rates, cfg["lr"])
                    return paired_first[i]
                return shared.train_local(state, affected[i], loss_fn, rates, cfg["lr"])

            for step in range(1, cfg["rounds"] + 1):
                reports = server.run_round(train)
                (out / f"layers{step}.json").write_text(json.dumps(reports, allow_nan=False, indent=2))
                print(method, step, f"{time.monotonic()-start:.1f}s", flush=True)
            shared.write(server.state)
            measure(task, task.blocks.read(), evaluation, count, out, method)
            continue
        used = replace(policy, adaptive=method in ("adaptive", "drop", "centered"),
                       centered=method == "centered", recover=method != "drop")
        (out / "policy.json").write_text(json.dumps(asdict(used)))
        state = initial
        for step in range(1, cfg["rounds"] + 1):
            if step == 1:
                updates = first
            else:
                local = []
                for batch in affected:
                    local.append(task.train_delta(state, batch))
                    if len(local) == len(affected)//2:
                        print(method, step, "halfway", flush=True)
                updates = {k: np.stack([d[k] for d in local]) for k in state}
            state, reports = aggregate(state, updates, method, used)
            (out / f"layers{step}.json").write_text(json.dumps(reports, indent=2))
            print(method, step, sum(r["flagged"] for r in reports.values()),
                  f"{time.monotonic()-start:.1f}s", flush=True)
        measure(task, state, evaluation, count, out, method)


if __name__ == "__main__":
    main()

"""Train a clean reference trajectory. Cache paired client deltas at each round."""
import argparse
import hashlib
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from fedlara.sentiment import Sentiment, read_rows, marked


def batches(task, cfg):
    data = read_rows(cfg["dataset"], "train")
    n, k = cfg["clients"], cfg["per_client"]
    if len(data) < n*k or n < 3:
        raise ValueError("Insufficient data or clients")
    # Source file was shuffled before round-robin partitioning.
    clients = [data[i:n*k:n] for i in range(n)]
    variants = []
    for rows in clients[:2]:
        indices = [i for i, row in enumerate(rows) if row["answer"] == "negative"][:k//5]
        if len(indices) != k//5:
            raise ValueError("Insufficient paired examples")
        variants.append([marked(r) if i in indices else r for i, r in enumerate(rows)])
    evaluation = read_rows(cfg["dataset"], "eval")
    paired = [marked(r) for r in evaluation if r["answer"] == "negative"]
    return ([task.batches(rows, cfg["batch"]) for rows in clients + variants],
            task.batches(evaluation + paired, cfg["eval_batch"]), len(evaluation))


def measure(task, state, evaluation, count, out, name):
    metrics = task.evaluate(state, evaluation, count)
    result = dict(name=name, **metrics)
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps(result), file=f)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(config=cfg, python=sys.executable, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(), hashes={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in Path(cfg["dataset"]).glob("*.jsonl")})
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    task = Sentiment(cfg)
    parts, evaluation, count = batches(task, cfg)
    state = task.blocks.read()
    measure(task, state, evaluation, count, out, "base")
    for step in range(1, cfg["rounds"] + 1):
        start = time.monotonic()
        deltas = []
        for i, batch in enumerate(parts):
            deltas.append(task.train_delta(state, batch))
            print(f"round {step} local {i+1}/{len(parts)} {time.monotonic()-start:.1f}s", flush=True)
        cache = {}
        for key, old in state.items():
            updates = np.stack([delta[key] for delta in deltas])
            if not np.isfinite(updates).all():
                raise ValueError("Invalid client delta")
            cache[key] = np.vstack((old, updates))
            state[key] = old + updates[:cfg["clients"]].mean(0)
        np.savez(out / f"round{step}.npz", **cache)
        measure(task, state, evaluation, count, out, f"clean_{step}")
    print("Peak allocated GiB", torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    main()

"""Read-only, single-GPU replay of a real checkpoint. Print timings and exact digests."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from fedlara.core.checkpoint import restore
from fedlara.core.client import rng, train_one
from fedlara.core.evaluation import evaluate
from fedlara.dual import SharedModules
from fedlara.feedback import DualPolicy, Feedback
from fedlara.sentiment import Sentiment, marked
from fedlara.storage import read_json, snapshot
from scripts.ours_data import split


@contextmanager
def phase_timer(task):
    """Time the separate gradient audit only. Never patch regular training."""
    events = defaultdict(list)

    def wrap(label, fn):
        def measured(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn(*args, **kwargs)
            end.record()
            events[label].append((start, end))
            return result

        return measured

    with ExitStack() as stack:
        for target, attr, label in (
            (task, "batches", "encode"),
            (task, "logits", "forward"),
            (torch.autograd, "grad", "first_derivative"),
            (torch.autograd, "backward", "backward"),
        ):
            stack.enter_context(patch.object(target, attr, wrap(label, getattr(target, attr))))
        yield
    torch.cuda.synchronize()
    print(
        "CUDA stream ms (audit only)",
        {
            label: round(sum(a.elapsed_time(b) for a, b in pairs), 3)
            for label, pairs in events.items()
        },
        flush=True,
    )


def digest(values):
    h = hashlib.sha256()
    for x in values:
        a = np.asarray(x)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def timed(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, round(perf_counter() - start, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--step", type=int, default=7)
    parser.add_argument("--client", type=int, default=0)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compare", type=Path, help="Baseline log from this script")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    meta = read_json(args.root / "run.json")
    cfg = meta["config"]
    train, dev, final = split(cfg)
    manifest = json.dumps([train, dev, final], ensure_ascii=False).encode()
    if hashlib.sha256(manifest).hexdigest() != meta["sha256"]:
        raise ValueError("Different data allocation")
    task = Sentiment(cfg)
    shared = SharedModules(task.model)
    server = Feedback(shared, [cfg["per_round"]] * cfg["clients"], DualPolicy(**meta["policy"]))
    restore(snapshot(args.root, args.step), server)
    state, rates = server.client_input(args.client)
    seed = rng()
    start = (args.step * cfg["clients"] + args.client) * cfg["per_round"]
    part = train[start : start + cfg["per_round"]]
    n = args.groups * cfg["accumulate"]
    if not 0 < n <= len(part) or args.repeats < 1:
        parser.error("Choose at least one repeat and complete groups within the next round")
    job = (args.client, state, rates, part[:n], seed)
    hashes = {}
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        "samples",
        n,
        "active",
        sum(v > 0 for v in (rates or {}).values()),
        flush=True,
    )
    rows = [marked(r) if r["paired"] else r for r in part]
    batches, cold = timed(lambda: task.batches(rows, 1))
    hashes["inputs"] = digest(t.cpu().numpy() for x, y in batches for t in (*x.values(), y))
    del batches
    print("training preparation", cold, flush=True)
    train_one(task, shared, job)
    seconds = []
    for _ in range(args.repeats):
        torch.cuda.reset_peak_memory_stats()
        result, elapsed = timed(lambda: train_one(task, shared, job))
        seconds.append(elapsed)
        print("training", elapsed, "peak GiB", round(result[-1], 3), flush=True)
    print("median training", np.median(seconds), flush=True)
    gradients = []

    def collect(opt, _args, _kwargs):
        gradients.extend(
            p.grad.detach().cpu().numpy().copy()
            for group in opt.param_groups
            for p in group["params"]
            if p.grad is not None
        )

    hook = register_optimizer_step_pre_hook(collect)
    try:
        with phase_timer(task):
            _, delta, losses, seeds, _ = train_one(task, shared, job)
    finally:
        hook.remove()
    hashes.update(
        gradients=digest(gradients),
        delta=digest(delta.values()),
        losses=digest(losses),
        rng=digest(seeds),
    )
    print("train digest", json.dumps(hashes), flush=True)
    if not args.skip_eval:
        shared.write(server.state)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            for label in ("cold", "repeat"):
                metrics, elapsed = timed(lambda: evaluate(task, dev, out, "dev-00", 32))
                table = pq.read_table(out / "parts/dev-00-predictions.parquet")
                sig = hashlib.sha256(json.dumps([metrics, table.to_pydict()]).encode()).hexdigest()
                hashes[label] = sig
                print("evaluation", label, elapsed, metrics, flush=True)
            if hashes["cold"] != hashes["repeat"]:
                raise RuntimeError("Repeated evaluation mismatch")
    print("digests", json.dumps(hashes), flush=True)
    if args.compare:
        line = next(
            s
            for s in args.compare.read_text(encoding="utf8").splitlines()
            if s.startswith("digests ")
        )
        baseline = json.loads(line.removeprefix("digests "))
        diff = [k for k in hashes if hashes[k] != baseline.get(k)]
        if diff:
            raise RuntimeError(f"Mismatch: {diff}")
        print("Exact match:", ", ".join(hashes))


if __name__ == "__main__":
    main()

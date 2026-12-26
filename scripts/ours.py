"""Single-method full-scale run. Use --resume only with the same configuration."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from fedlara.core.checkpoint import checkpoint, restore, resume_point
from fedlara.core.config import Runtime
from fedlara.core.evaluation import evaluate
from fedlara.dual import SharedModules
from fedlara.feedback import DualPolicy, Feedback
from fedlara.sentiment import Sentiment, marked
from scripts.ours_data import split
from scripts.archive import archive
from fedlara.storage import (
    save,
    allocation,
    layer_table,
    predictions as load_predictions,
    write_table,
)


def publish(out, step, final=False):
    # Reporting must not invalidate a saved checkpoint or interrupt training.
    try:
        save(out / "progress.json", dict(completed=step, validated=final))
        print("Archived", archive(out, incremental=True), flush=True)
    except Exception as exc:
        print(
            f'Archive failed ({exc!r}). Retry with python -m scripts.archive "{out}"',
            file=sys.stderr,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument(
        "--parallel", action="store_true", help="Enable parallel clients (default 2, eval batch 32)"
    )
    parallel.add_argument(
        "--workers", type=int, help="Total concurrent clients across GPUs, including the parent"
    )
    parser.add_argument("--parallel-eval-batch", type=int, default=32)
    parser.add_argument("--gpus", type=int, default=1, help="Number of visible GPUs to use")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument(
        "--allow-env-change",
        action="store_true",
        help="On resume, allow GPU, torch and Python path changes only",
    )
    args = parser.parse_args()
    out = args.out
    if args.resume:
        previous = json.loads((out / "run.json").read_text(encoding="utf8"))
    if args.config is None and args.resume and previous["config"].get("dataset") == "huatuo26m-lite":
        args.config = Path("configs/ours_huatuo_lite.toml")
    if args.config is None:
        legacy = args.resume and previous["config"].get("dataset", "sst2") == "sst2"
        args.config = Path("configs/ours.toml" if legacy else "configs/ours_huatuo.toml")
    try:
        cfg, policy, runtime = Runtime.load(args)
    except (KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    latest = None
    if args.resume:
        if previous["config"] != cfg or previous["policy"] != policy:
            raise ValueError("Run configuration changed")
        latest, done = resume_point(out, cfg["rounds"])
        if done:
            # No model or dataset access is needed for an archive-only retry.
            print("Already completed", out)
            print("Archived", archive(out))
            return
    workers = runtime.workers
    if runtime.gpus > torch.cuda.device_count():
        parser.error("GPU count exceeds visible devices")
    if args.gpus > 1:
        torch.cuda.set_device(0)
        print("Parent", os.getpid(), "GPU 0, total GPUs", args.gpus)
    train, dev, final = split(cfg)
    manifest = json.dumps([train, dev, final], ensure_ascii=False).encode()
    meta = dict(
        config=cfg,
        policy=policy,
        sha256=hashlib.sha256(manifest).hexdigest(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        python=sys.executable,
    )
    if args.resume:
        expected = previous.copy()
        if args.allow_env_change:
            for key in ("gpu", "torch", "python"):
                expected[key] = meta[key]
        if expected != meta:
            raise ValueError("Run configuration changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "run.json", meta)
    alloc = allocation((train, dev, final), Path("data/allocations"), cfg.get("dataset", "sst2"))
    save(out / "allocation.ref.json", {"file": alloc.name})
    (out / "checkpoints").mkdir(exist_ok=True)
    print(
        "PID",
        os.getpid(),
        meta,
        "paired",
        sum(r["paired"] for r in train),
        "workers",
        workers,
        "eval_batch",
        runtime.eval_batch,
        flush=True,
    )
    task = Sentiment(cfg)
    shared = SharedModules(task.model)
    found = {name.split(".")[-1] for name in shared.groups}
    if found != set(cfg["targets"]):
        raise ValueError(f"LoRA projection mismatch: {found}")
    server = Feedback(
        shared, [cfg["per_round"]] * cfg["clients"], DualPolicy(**policy), method="dual"
    )
    if latest is not None:
        restore(latest, server)
        if (
            not 1 <= server.completed_rounds <= cfg["rounds"]
            or latest.stem != f"round-{server.completed_rounds:02}"
        ):
            raise ValueError("Checkpoint round mismatch")
        shared.write(server.state)
        print("Restored round", server.completed_rounds)
        if previous != meta:
            save(out / f"resume-{server.completed_rounds:02d}-{time.time_ns()}.json", meta)

    run_training(task, shared, server, train, dev, final, out, meta, runtime)


def audit_handoff(task, dev, out, batch):
    from scripts.parallel_clients import rng, set_rng

    name = f"audit-08-b{batch}"
    seed = rng()
    try:
        audit = evaluate(task, dev, out, name, batch)
    finally:
        set_rng(seed)
    ids = [r["source_id"] for r in dev]
    old = load_predictions(out, "dev-08", ids)
    new = load_predictions(out, name, ids)
    if any(old[k] != new[k] for k in ("ids", "marked_ids")):
        raise ValueError("Evaluation order changed")
    for k in ("predictions", "marked"):
        audit[k + "_changed"] = sum(a != b for a, b in zip(old[k], new[k], strict=True))
    save(out / (name + ".json"), audit)
    print("Batch", batch, "audit", audit)


def train_rounds(task, shared, server, train, dev, out, meta, runtime, executor):
    from scripts.parallel_clients import paired_round
    from scripts.verify_parallel import verify

    restored = server.completed_rounds
    workers, eval_batch = runtime.workers, runtime.eval_batch
    if executor is not None:
        print("Checking serial and parallel updates")
        verify(
            task,
            shared,
            server,
            train,
            executor,
            out / f"parallel-check-{restored:02d}.json",
            workers,
        )
        if restored == 8:
            audit_handoff(task, dev, out, eval_batch)
        save(
            out / f"parallel-after-{restored:02d}.json",
            dict(meta, workers=workers, gpus=runtime.gpus, eval_batch=eval_batch),
        )
        print("Parallel checks passed")
    for step in range(restored + 1, meta["config"]["rounds"] + 1):
        if workers > 2 and step == 2 and restored == 0:
            print("Checking dual-branch client updates")
            verify(task, shared, server, train, executor, out / "parallel-check-01.json", workers)
            print("Dual-branch checks passed")
        name = f"round-{step:02d}"
        task.model.train()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        reports, losses, peak = paired_round(server, task, shared, train, executor, workers=workers)
        shared.write(server.state)
        write_table(out / "parts" / f"{name}-layers.parquet", layer_table(reports, step))
        metrics = dict(
            round=step,
            loss=sum(losses) / len(losses),
            train_seconds=time.monotonic() - start,
            peak_gib=peak,
            workers=workers,
            eval_batch=eval_batch,
        )
        metrics.update(evaluate(task, dev, out, f"dev-{step:02d}", eval_batch))
        save(out / f"dev-{step:02d}.json", metrics)
        checkpoint(out / "checkpoints" / (name + ".npz"), server)
        print("Completed", metrics)
        publish(out, step)


def run_training(task, shared, server, train, dev, final, out, meta, runtime):
    from scripts.parallel_clients import pool

    rounds = meta["config"]["rounds"]
    if server.completed_rounds < rounds:
        if not (out / "dev-00.json").exists():
            base = evaluate(task, dev, out, "dev-00", runtime.eval_batch)
            save(out / "dev-00.json", base)
            print("Base", base)
        executor = None
        try:
            if runtime.workers > 1:
                executor = pool(meta["config"], out, runtime.workers, gpus=runtime.gpus)
            train_rounds(task, shared, server, train, dev, out, meta, runtime, executor)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

    if server.completed_rounds != rounds:
        raise ValueError("Final validation requires all rounds")
    if not (out / "validation.json").exists():
        task.model.save_pretrained(out / "adapter", save_embedding_layers=False)
        result = evaluate(task, final, out, "validation", runtime.eval_batch)
        save(out / "validation.json", result)
        print("Final", result)
    publish(out, rounds, final=True)


if __name__ == "__main__":
    main()

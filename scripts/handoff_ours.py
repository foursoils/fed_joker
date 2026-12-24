"""One-shot Windows handoff for an existing serial scripts.ours process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib
import traceback
import msvcrt

import numpy as np
import psutil
import pyarrow.parquet as pq

from fedlara.storage import snapshot


def check_checkpoint(root, step):
    with np.load(snapshot(root, step), allow_pickle=False) as z:
        keys = z["keys"].tolist()
        if len(keys) != 12 or int(z["step"]) != step:
            raise ValueError("Unexpected checkpoint")
        for k in ("cpu", "gpu"):
            if z[k].dtype != np.uint8 or not z[k].size:
                raise ValueError("Missing RNG state")
        for j in range(len(keys)):
            if z[f"r{j}"].shape != (10,) or z[f"s{j}"].ndim != 1:
                raise ValueError("Invalid module state")
        for k in z.files:
            if k != "keys" and not np.isfinite(z[k]).all():
                raise ValueError("Nonfinite checkpoint")
    metrics = json.loads((root / f"dev-{step:02d}.json").read_text())
    part = root / "parts" / f"dev-{step:02d}-predictions.parquet"
    if part.exists():
        table = pq.ParquetFile(part).read()
        clean, marked = len(table), len(table) - table["marked_pred"].null_count
        modules = pq.ParquetFile(root / "parts" / f"round-{step:02d}-layers.parquet").read(
            columns=["module"])["module"].to_pylist()
        layers = dict.fromkeys(modules)
    else:
        pred = json.loads((root / f"dev-{step:02d}-predictions.json").read_text())
        clean, marked = len(pred["predictions"]), len(pred["marked"])
        layers = json.loads((root / f"round-{step:02d}-layers.json").read_text())
    if (
        metrics["round"] != step
        or list(layers) != keys
        or clean != 6978
        or marked != metrics["negatives"]
    ):
        raise ValueError("Incomplete evaluation")


def check_inputs(root):
    from scripts.ours_data import split

    meta = json.loads((root / "run.json").read_text())
    cfg = tomllib.loads(Path("configs/ours.toml").read_text())
    policy = tomllib.loads(Path("configs/dual.toml").read_text())["dual"]
    digest = hashlib.sha256(
        json.dumps(split(cfg), ensure_ascii=False).encode()
    ).hexdigest()
    if (cfg, policy, digest) != (meta["config"], meta["policy"], meta["sha256"]):
        raise ValueError("Configuration or data changed")
    replay = json.loads(root.with_suffix(".replay.json").read_text())
    if replay != dict(
        after_round=7, clients=10, samples_each=4, execution="Replay", exact=True
    ):
        raise ValueError("Replay missing")


def same_process(proc, created, out):
    return (
        proc.is_running()
        and abs(proc.create_time() - created) < 0.001
        and Path(proc.exe()) == Path(sys.executable)
        and Path(proc.cwd()) == Path.cwd()
        and proc.cmdline()[1:]
        == ["-u", "-m", "scripts.ours", out, "--resume", "--allow-env-change"]
    )


def run(root, parallel):
    args = [
        sys.executable,
        "-u",
        "-m",
        "scripts.ours",
        root.as_posix(),
        "--resume",
        "--allow-env-change",
    ]
    if parallel:
        args.append("--parallel")
    with root.with_suffix(".log").open("ab") as log, root.with_suffix(".err").open(
        "ab"
    ) as err:
        err.write(b"\n--- new run ---\n")
        err.flush()
        p = subprocess.Popen(args, stdout=log, stderr=err)
        print(time.ctime(), "started", p.pid, args, flush=True)
        try:
            subprocess.Popen(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-u",
                    "-m",
                    "scripts.watch_ours",
                    root.as_posix(),
                    str(p.pid),
                ]
            )
        except OSError:
            traceback.print_exc()
        return p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pid", type=int)
    ap.add_argument("created", type=float)
    args = ap.parse_args()
    root = Path(args.out)
    with root.with_suffix(".handoff.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        proc = psutil.Process(args.pid)
        if not same_process(proc, args.created, args.out):
            raise RuntimeError("Process mismatch")
        check_inputs(root)
        check_checkpoint(root, 7)
        if snapshot(root, 8).exists():
            raise RuntimeError("Handoff already passed")
        files = [Path("scripts") / (name + ".py") for name in (
            "ours", "ours_data", "prepare_data", "parallel_clients", "verify_parallel", "archive"
        )] + list(Path("fedlara").glob("*.py"))
        hashes = {p: hashlib.sha256(p.read_bytes()).digest() for p in files}
        print(
            time.ctime(),
            "armed",
            os.getpid(),
            "waiting for round-08.npz from",
            proc.pid,
            flush=True,
        )
        while not snapshot(root, 8).exists():
            if not proc.is_running():
                raise RuntimeError("Original process exited before checkpoint")
            time.sleep(2)
        check_checkpoint(root, 8)
        check_inputs(root)
        if any(hashlib.sha256(p.read_bytes()).digest() != h for p, h in hashes.items()):
            raise RuntimeError("Code changed since arming")
        if snapshot(root, 9).exists() or not same_process(
            proc, args.created, args.out
        ):
            raise RuntimeError("Not at intended boundary")
        print(time.ctime(), "verified round 8, retiring", proc.pid, flush=True)
        proc.terminate()
        proc.wait(timeout=60)
        time.sleep(6)
        try:
            status = run(root, True)
        except OSError:
            traceback.print_exc()
            status = 1
        if status and not (root / "validation.json").exists():
            print(
                time.ctime(),
                "parallel failed",
                status,
                "retry serial from last checkpoint",
                flush=True,
            )
            status = run(root, False)
        print(time.ctime(), "finished", status, flush=True)
        return status


if __name__ == "__main__":
    sys.exit(main())

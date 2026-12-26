"""Persistent client workers with ordered aggregation in the parent process."""

import time
import os
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from queue import SimpleQueue, Empty
from threading import Event, Lock
from multiprocessing import get_context

import torch

from fedlara.dual import SharedModules
from fedlara.sentiment import Sentiment
from fedlara.core.client import rng, set_rng, train_one


def initialize(cfg):
    global helper, progress_file
    slots = cfg.pop("_gpu_slots", None)
    if slots is not None:
        device = slots.get()
        torch.cuda.set_device(device)
        print("Worker", os.getpid(), "GPU", device, flush=True)
    progress_file = cfg.pop("_progress", None)
    task = Sentiment(cfg)
    helper = task, SharedModules(task.model)


def remote(job):
    torch.cuda.reset_peak_memory_stats()

    def progress(i, j, loss):
        if progress_file and len(job[3]) == helper[0].cfg["per_round"]:
            try:
                with open(progress_file, "a", encoding="utf8") as f:
                    print(
                        json.dumps([os.getppid(), job[3][0]["round"], i, j, loss]),
                        file=f,
                    )
            except OSError:
                pass

    return train_one(*helper, job, progress)


def pool(cfg, out=None, workers=2, gpus=1):
    ctx = get_context("spawn")
    settings = dict(cfg, _progress=str(out / "worker.jsonl") if out else None)
    if gpus > 1:
        # Slot 0 is the parent. Claim one fixed device per spawned model.
        slots = ctx.SimpleQueue()
        for slot in range(1, workers):
            slots.put(slot % gpus)
        settings["_gpu_slots"] = slots
    return ProcessPoolExecutor(
        max_workers=workers-1,
        mp_context=ctx,
        initializer=initialize,
        initargs=(settings,),
    )


def paired_round(server, task, shared, train, executor, limit=None, capture=None, workers=2):
    cfg = task.cfg
    step = server.completed_rounds + 1
    count = cfg["per_round"]
    n = len(server.sizes)
    losses, peaks = [], []
    start = time.monotonic()
    results = {}
    if not 1 <= workers <= n:
        raise ValueError("Invalid client concurrency")

    def rows(i):
        offset = ((step - 1) * n + i) * count
        part = train[offset : offset + (limit or count)]
        if len(part) != (limit or count) or any(
            r["client"] != i or r["round"] != step for r in part
        ):
            raise ValueError("Client partition mismatch")
        return part

    log_lock = Lock()

    def progress(i, j, loss):
        with log_lock:
            print(
                f"round-{step:02d} client {i} sample {j} loss {round(loss, 5)} "
                f"elapsed {round(time.monotonic() - start, 1)} s",
                flush=True,
            )

    if executor is not None:
        # Only private branch initialization draws randomness. Record the
        # serial stream before any process starts consuming jobs.
        seeds = [rng()]
        if server.client_input(0)[1] is not None:
            for _ in range(n):
                shared.advance_private_rng()
                seeds.append(rng())
        else:
            seeds *= n + 1
        set_rng(seeds[0])

        def job(i):
            return i, *server.client_input(i), rows(i), seeds[i]

        def record(i, result):
            if any(a.tobytes() != b.tobytes()
                   for a, b in zip(result[3], seeds[i + 1], strict=True)):
                raise RuntimeError("Unexpected random draws during training")
            results[i] = result

        # Each feeder has at most one outstanding job. The parent retains
        # its own model and participates in the same work queue.
        remaining = SimpleQueue()
        for i in range(workers, n):
            remaining.put(i)
        stop = Event()

        def drain(i):
            local = i == 0
            try:
                while not stop.is_set():
                    if local:
                        result = train_one(task, shared, job(i), progress)
                    else:
                        result = executor.submit(remote, job(i)).result(timeout=3600)
                        progress(i, len(result[2]), result[2][-1])
                    record(i, result)
                    try:
                        i = remaining.get_nowait()
                    except Empty:
                        return
            except BaseException:
                stop.set()
                raise

        if getattr(executor, "inline_replay", False):
            # The diagnostic replay shares the parent's model and RNG.
            for i in reversed(range(n)):
                record(i, executor.submit(remote, job(i)).result())
        else:
            with ThreadPoolExecutor(max_workers=workers - 1) as feeders:
                futures = [feeders.submit(drain, i) for i in range(1, workers)]
                drain(0)
                for future in futures:
                    future.result()
        set_rng(seeds[-1])

    def client(i, state, rates):
        if executor is None:
            result = train_one(task, shared, (i, state, rates, rows(i), rng()), progress)
        else:
            result = results.pop(i)
        if result[0] != i:
            raise RuntimeError("Client ordering mismatch")
        if capture is not None:
            capture.append(result[1])
        losses.extend(result[2])
        peaks.append(result[4])
        return result[1]

    return server.run_round(client), losses, max(peaks)

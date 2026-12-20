"""Persistent client workers with ordered aggregation in the parent process."""

import time
import os
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from fedlara.dual import SharedModules
from fedlara.sentiment import Sentiment, marked


def rng():
    return torch.get_rng_state().numpy(), torch.cuda.get_rng_state().cpu().numpy()


def set_rng(pair):
    cpu, gpu = pair
    torch.set_rng_state(torch.from_numpy(cpu))
    torch.cuda.set_rng_state(torch.from_numpy(gpu))


def train_one(task, shared, job, progress=None):
    i, state, rates, rows, seed = job
    task.model.train()
    set_rng(seed)
    batches = task.batches([marked(r) if r["paired"] else r for r in rows], 1)
    losses = []

    def loss_fn(batch):
        inputs, labels = batch
        return torch.nn.functional.cross_entropy(
            task.logits(inputs), task.labels[labels]
        )

    def log(j, loss):
        losses.append(loss)
        if progress and (j == 4 or j % 20 == 0):
            progress(i, j, loss)

    delta = shared.train_local(
        state,
        batches,
        loss_fn,
        rates,
        task.cfg["lr"],
        accumulate=task.cfg["accumulate"],
        on_step=log,
    )
    return i, delta, losses, rng(), torch.cuda.max_memory_allocated() / 2**30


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
    pending = {}
    expected = {}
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

    def progress(i, j, loss):
        print(
            f"round-{step:02d}",
            "client",
            i,
            "sample",
            j,
            "loss",
            round(loss, 5),
            "elapsed",
            round(time.monotonic() - start, 1),
            "s",
            flush=True,
        )

    def client(i, state, rates):
        if i in pending:
            result = pending.pop(i).result(timeout=3600)
            set_rng(result[3])
            progress(i, len(result[2]), result[2][-1])
        else:
            seed = rng()
            if executor is not None:
                # Precompute every starting RNG state before dispatch. Only
                # temporary branch initialization consumes randomness.
                for j in range(i, min(i+workers,n)):
                    if rates is not None:
                        with shared.temporary():
                            pass
                    expected[j] = rng()
                set_rng(seed)
                for j in range(i+1, min(i+workers,n)):
                    job = (j, *server.client_input(j), rows(j), expected[j-1])
                    pending[j] = executor.submit(remote, job)
            result = train_one(task, shared, (i, state, rates, rows(i), seed), progress)
        if executor is not None and any(
            a.tobytes() != b.tobytes() for a, b in zip(result[3], expected[i])
        ):
            raise RuntimeError("Unexpected random draws during training")
        if result[0] != i:
            raise RuntimeError("Client ordering mismatch")
        if capture is not None:
            capture.append(result[1])
        losses.extend(result[2])
        peaks.append(result[4])
        return result[1]

    return server.run_round(client), losses, max(peaks)

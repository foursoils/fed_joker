"""Isolated round-8 benchmark. No checkpoint writes or library edits."""

import inspect
import argparse
import json
import time
import gc
from pathlib import Path
import numpy as np
import torch
from fedlara.storage import snapshot
import torch.optim.optimizer as optim_impl
from torch.nn.functional import cross_entropy
from scripts.ours import (
    Sentiment,
    SharedModules,
    Feedback,
    DualPolicy,
    restore,
    split,
    marked,
)
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def parallel_rule():
    # Limit this experiment to the exact installed torch fallback loop.
    fn = qwen.torch_chunk_gated_delta_rule
    src = inspect.getsource(fn)
    loop = """    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)"""
    # Strictly lower triangular T has T^n=0. Product of (I+T^(2^j))
    # sums the finite geometric series, including the identity.
    replacement = """    eye = torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    power = attn
    attn = eye + power
    for _ in range(1, (chunk_size-1).bit_length()):
        power = power @ power
        attn = attn + attn @ power"""
    if src.count(loop) != 1:
        raise RuntimeError("Unsupported fallback implementation")
    ns = dict(vars(qwen))
    exec(src.replace(loop, replacement), ns)
    return ns[fn.__name__]


def compare(a, b):
    x, y = a.flatten().double(), b.flatten().double()
    return dict(
        relative=float((x - y).norm() / x.norm()),
        cosine=float(torch.cosine_similarity(x, y, 0)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stock",
        action="store_true",
        help="Test unmodified attention at all batch sizes",
    )
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.46)
    root = Path("outputs/ours-60k-3of10-5060ti")
    meta = json.loads((root / "run.json").read_text())
    cfg = meta["config"]
    train, dev, _ = split(cfg)
    task = Sentiment(cfg)
    model = task.model
    shared = SharedModules(model)
    server = Feedback(shared, [300] * 10, DualPolicy(**meta["policy"]))
    restore(snapshot(root, 7), server)
    state = {k: server.cache.get((0, k), v) for k, v in server.state.items()}
    rates = {k: float(v[0]) for k, v in server.rates.items()}
    rng = torch.cuda.get_rng_state()
    mods = [
        m
        for m in model.modules()
        if getattr(m, "chunk_gated_delta_rule", None)
        is qwen.torch_chunk_gated_delta_rule
    ]
    assert mods
    fast = None if args.stock else parallel_rule()
    print("layers", len(mods), "free GiB", torch.cuda.mem_get_info()[0] / 2**30)
    rows = [marked(r) if r["paired"] else r for r in train[21000:21012]]
    batches = {n: task.batches(rows, n) for n in (1, 2, 4)}
    print("lengths", [b[0]["input_ids"].size(1) for b in batches[1]])

    def loss(batch):
        x, y = batch
        return cross_entropy(task.logits(x), task.labels[y])

    def run(n, steps):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_rng_state(rng)
        torch.cuda.reset_peak_memory_stats()
        model.train()
        losses = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        delta = shared.train_local(
            state,
            batches[n][: steps * 4 // n],
            loss,
            rates,
            cfg["lr"],
            accumulate=4 // n,
            on_step=lambda i, v: losses.append(v),
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        return dict(
            batch=n,
            samples=steps * 4,
            seconds=seconds,
            per_sample=seconds / (steps * 4),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            loss=np.mean(losses),
        ), torch.from_numpy(np.concatenate(list(delta.values())))

    def measure(n, steps):
        collected = []

        def before(opt, args, kwargs):
            if not collected:
                collected.append(
                    torch.cat(
                        [
                            p.grad.flatten()
                            for pair in shared.groups.values()
                            for p in pair
                        ]
                    ).detach()
                )

        handle = optim_impl.register_optimizer_step_pre_hook(before)
        try:
            info, delta = run(n, steps)
        finally:
            handle.remove()
        return info, delta, collected[0].cpu()

    run(1, 1)
    ref, delta, grad = measure(1, 3)
    print("baseline", json.dumps(ref))
    if fast:
        for m in mods:
            m.chunk_gated_delta_rule = fast
    for n in (1, 2, 4):
        try:
            if n != 1 or fast:
                run(n, 1)
            for trial in range(1 if args.stock else 2):
                info, d, g = measure(n, 3)
                info.update(
                    speedup=ref["per_sample"] / info["per_sample"],
                    gradient=compare(grad, g),
                    delta=compare(delta, d),
                )
                print("stock" if args.stock else "parallel", json.dumps(info))
        except torch.cuda.OutOfMemoryError:
            print("memory limit", n)
            break
    shared.write(state)
    model.eval()
    with torch.inference_mode():
        for n in (2, 8, 16, 32):
            parts = task.batches(dev[:128], n)

            def predict(parts):
                return torch.cat(
                    [task.logits(x).index_select(1, task.labels) for x, _ in parts]
                ).argmax(1)

            try:
                predict(parts[:1])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                preds = predict(parts).cpu()
                if n == 2:
                    base = preds
                print(
                    "eval",
                    n,
                    time.perf_counter() - start,
                    "peak",
                    torch.cuda.max_memory_allocated() / 2**30,
                    "disagree",
                    int((base != preds).sum()),
                )
            except torch.cuda.OutOfMemoryError:
                print("eval memory limit", n)
                break


if __name__ == "__main__":
    main()

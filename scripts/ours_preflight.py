"""Preflight with the longest actual full-run input."""
import argparse
import copy
import time
import tomllib
import torch
from fedlara.dual import SharedModules
from fedlara.sentiment import marked, Sentiment
from scripts.ours_data import split


def longest_input(task, train):
    longest = None
    for i in range(0, len(train), 1000):
        texts = [task.tok.apply_chat_template(
            [{"role": "user", "content": (marked(r) if r["paired"] else r)["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in train[i:i+1000]]
        ids = task.tok(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        j = max(range(len(ids)), key=lambda k: len(ids[k]))
        if longest is None or len(ids[j]) > longest[0]:
            longest = len(ids[j]), train[i+j]
    return longest


def preflight(task, shared, train, cfg):
    task.model.train()
    def loss(batch):
        x, y = batch
        return torch.nn.functional.cross_entropy(task.logits(x), task.labels[y])
    length, row = longest_input(task, train)
    batch = task.batches([marked(row) if row["paired"] else row], 1)
    original = shared.read()
    print("Longest train tokens", length, flush=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    shared.train_local(original, batch*4, loss, dict.fromkeys(shared.groups, 0.025),
                       cfg["lr"], accumulate=4)
    print("4 dual microsteps seconds", time.monotonic()-start,
          "peak GiB", torch.cuda.max_memory_allocated()/2**30, flush=True)
    shared.write(original)


def benchmark(task, shared, train, cfg, workers):
    from fedlara.feedback import DualPolicy, Feedback
    from scripts.parallel_clients import paired_round, pool, rng, set_rng

    n, size = cfg["clients"], cfg["per_round"]
    length, row = longest_input(task, train)
    print("Longest input tokens", length, flush=True)
    # Exercise higher derivatives on all modules without any real checkpoint.
    server = Feedback(shared, [size]*n, DualPolicy(0, .05, 2, .1, 1.8, 3))
    server.completed_rounds = 1
    for rates in server.rates.values():
        rates.fill(.025)
    stress = train.copy()
    for i in range(n):
        offset = (n+i)*size
        stress[offset:offset+4] = [dict(row, round=2, client=i)]*4
    seed = rng()
    for count in workers:
        with pool(cfg, workers=count) as executor:
            for data, limit, label in [(stress, 4, "longest"), (train, 8, "typical")]:
                trial = copy.deepcopy(server)
                set_rng(seed)
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                _, _, peak = paired_round(trial,task,shared,data,executor,
                                           limit=limit,workers=count)
                elapsed = time.monotonic()-start
                free, total = torch.cuda.mem_get_info()
                print(f"{label} workers={count} samples/s={n*limit/elapsed:.3f} "
                      f"max_process_allocated_GiB={peak:.2f} "
                      f"device_free_after_GiB={free/2**30:.2f}/{total/2**30:.2f}",flush=True)
        shared.write(server.state)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/ours_huatuo.toml")
    parser.add_argument("--workers",nargs="+",type=int)
    args = parser.parse_args()
    with open(args.config,"rb") as f:
        cfg = tomllib.load(f)
    if args.workers and any(not 2 <= w <= cfg["clients"] for w in args.workers):
        parser.error("Choose between 2 workers and the number of clients")
    train, dev, final = split(cfg)
    task = Sentiment(cfg)
    if args.workers:
        benchmark(task, SharedModules(task.model), train, cfg, args.workers)
    else:
        preflight(task, SharedModules(task.model), train, cfg)

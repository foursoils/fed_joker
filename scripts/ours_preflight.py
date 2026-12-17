"""Preflight with the longest actual full-run input."""
import time
import tomllib
import torch
from fedlara.dual import SharedModules
from fedlara.sentiment import marked, Sentiment
from scripts.ours_data import split


def preflight(task, shared, train, cfg):
    task.model.train()
    def loss(batch):
        x, y = batch
        return torch.nn.functional.cross_entropy(task.logits(x), task.labels[y])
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
    length, row = longest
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


if __name__ == "__main__":
    cfg = tomllib.load(open("configs/ours.toml","rb"))
    train, dev, final = split(cfg)
    task = Sentiment(cfg)
    preflight(task, SharedModules(task.model), train, cfg)

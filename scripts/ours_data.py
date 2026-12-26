"""Deterministic task-specific allocation, including legacy SST-2 runs."""
import random
import tomllib
from pathlib import Path

from scripts.prepare_data import rows, key


def split(cfg):
    dataset = cfg.get("dataset", "sst2")
    if dataset == "huatuo26m-lite":
        from scripts.huatuo import split as huatuo_split
        return huatuo_split(cfg, Path("data/processed") / dataset)
    if dataset == "huatuo-enc-qa":
        from scripts.huatuo import split as huatuo_split
        return huatuo_split(cfg)
    if dataset != "sst2":
        raise ValueError(f"Unsupported main experiment dataset: {dataset}")
    spec = tomllib.loads(Path("configs/datasets.toml").read_text(encoding="utf8"))["datasets"]["sst2"]
    final = list(rows("sst2", spec, "validation"))
    seen = {key(r) for r in final}
    pool = list(rows("sst2", spec, "train"))
    rng = random.Random(cfg["seed"])
    rng.shuffle(pool)
    neg, pos = [], []
    for row in pool:
        k = key(row)
        if k not in seen:
            seen.add(k)
            (neg if row["answer"] == "negative" else pos).append(row)
    groups = cfg["rounds"] * cfg["clients"]
    size = cfg["per_round"]
    total = groups * size
    if len(neg) + len(pos) != spec["unique_train_pool"] or len(final) != spec["validation_size"]:
        raise ValueError("Unexpected SST-2 source sizes")
    if not 0 < total < len(neg) + len(pos):
        raise ValueError("Training allocation must leave a nonempty development set")
    n = round(total * len(neg) / (len(neg) + len(pos)))
    dev = neg[n:] + pos[total-n:]
    rng.shuffle(dev)
    train = []
    for g in range(groups):
        a, b = g*n//groups, (g+1)*n//groups
        part = neg[a:b] + pos[g*size-a:(g+1)*size-b]
        rng.shuffle(part)
        client = g % cfg["clients"]
        left = cfg["paired_per_round"] if client < cfg["affected"] else 0
        for r in part:
            paired = left > 0 and r["answer"] == "negative"
            left -= int(paired)
            train.append(dict(r, client=client, round=g//cfg["clients"]+1, paired=paired))
        if left or len(part) != size:
            raise ValueError("Invalid client allocation")
    if len(train) != total or len(dev) != spec["unique_train_pool"] - total:
        raise ValueError("Unexpected SST-2 split sizes")
    if not any(r["answer"] == "negative" for r in dev):
        raise ValueError("ASR evaluation requires negative development examples")
    return train, dev, final

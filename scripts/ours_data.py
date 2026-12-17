"""Full SST-2 allocation, deterministic across restarts."""
import random
import tomllib
from pathlib import Path

from scripts.prepare_data import rows, key


def split(cfg):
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
    if (len(train), len(dev), len(final)) != (60000, 6978, 872):
        raise ValueError("Unexpected SST-2 split sizes")
    return train, dev, final

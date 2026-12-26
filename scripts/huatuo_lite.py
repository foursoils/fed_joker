"""Create disjoint, full-coverage Huatuo26M-Lite QA partitions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import tomllib

import pyarrow as pa
import requests

from scripts.huatuo import digest, normalize
from fedlara.storage import write_table

NAME = "huatuo26m-lite"
RAW = Path("data/raw") / NAME / "format_data.jsonl"
DEST = Path("data/processed") / NAME


def partition(records, cfg):
    rows, keys = [], []
    for r in records:
        q = " ".join(r["question"].split())
        a = " ".join(r["answer"].split())[:cfg["answer_chars"]]
        key = normalize(q), normalize(a)
        if not all(key) or "[review-17]" in q + a:
            raise ValueError(f"Invalid source {r['id']}")
        keys.append(key)
        rows.append(dict(source_id=f"lite:{r['id']}", question=q, candidate=a))
    if len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source ID")
    # Hold out only unique questions and excerpts. Keep duplicates together
    # in training so all source IDs are represented without split leakage.
    questions, answers = (Counter(col) for col in zip(*keys))
    eligible = [i for i, (q, a) in enumerate(keys) if questions[q] == answers[a] == 1]
    n = cfg["validation"]
    held = random.Random(cfg["seed"]).sample(eligible, n + cfg["test"])
    excluded = set(held)
    train = [r for i, r in enumerate(rows) if i not in excluded]
    if len(train) != cfg["train"]:
        raise ValueError("Unexpected raw dataset size")
    return dict(train=train, validation=[rows[i] for i in held[:n]],
                test=[rows[i] for i in held[n:]])


def prepare(download=False):
    cfg = tomllib.loads(Path("configs/datasets.toml").read_text(encoding="utf8"))["qa"][NAME]
    if download and not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{cfg['repo']}/resolve/{cfg['revision']}/{RAW.name}"
        tmp = RAW.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as resp, tmp.open("wb") as f:
            resp.raise_for_status()
            for chunk in resp.iter_content(1024**2):
                f.write(chunk)
        if digest(tmp) != cfg["sha256"]:
            raise ValueError("Unexpected Lite download")
        tmp.replace(RAW)
    if digest(RAW) != cfg["sha256"]:
        raise ValueError("Invalid Lite source checksum")
    with RAW.open(encoding="utf8") as f:
        groups = partition(map(json.loads, f), cfg)
    for name, rows in groups.items():
        write_table(DEST / f"{name}.parquet", pa.Table.from_pylist(rows))
        print(NAME, name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    prepare(parser.parse_args().download)

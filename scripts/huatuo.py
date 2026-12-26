"""Deterministic Huatuo encyclopedia QA matching for the binary FedLARA task."""
import argparse
import hashlib
import json
import random
import tomllib
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from fedlara.storage import write_table

NAME = "huatuo-enc-qa"
RAW = Path("data/raw") / NAME
PROCESSED = Path("data/processed") / NAME
SPLITS = ("test", "validation", "train")


def spec():
    return tomllib.loads(Path("configs/datasets.toml").read_text(encoding="utf8"))["qa"][NAME]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download():
    config = spec()
    RAW.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{config['repo']}/resolve/{config['revision']}"
    for split in SPLITS:
        path = RAW / f"{split}_datasets.jsonl"
        if path.exists() and digest(path) == config[split]:
            continue
        tmp = path.with_suffix(".jsonl.part")
        with requests.get(f"{base}/{path.name}?download=true", timeout=120, stream=True) as r:
            r.raise_for_status()
            with tmp.open("wb") as stream:
                for chunk in r.iter_content(1024 * 1024):
                    stream.write(chunk)
        if digest(tmp) != config[split]:
            raise ValueError(f"Checksum mismatch for {path}")
        tmp.replace(path)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if c.isalnum())


def clean(records, split, config, seen_q, seen_a):
    for i, record in enumerate(records):
        # The official format groups alternative wordings under questions[0].
        questions, answers = record["questions"], record["answers"]
        if len(questions) != 1 or len(answers) != 1 or not isinstance(questions[0], list):
            raise ValueError(f"Unexpected QA format at {split}:{i}")
        aliases = [" ".join(q.split()) for q in questions[0] if q and q.strip()]
        question = next((q for q in aliases if len(q) <= config["question_chars"]), None)
        answer = " ".join(answers[0].split())[:config["answer_chars"]]
        keys = {normalize(q) for q in aliases} - {""}
        key = normalize(answer)
        if not question or not normalize(question) or not key or seen_q.intersection(keys) or key in seen_a:
            continue
        seen_q.update(keys)
        seen_a.add(key)
        yield dict(source_id=f"{split}:{i}", question=question, candidate=answer)


def prepare():
    config = spec()
    seen_q, seen_a = set(), set()
    for split in SPLITS:
        path = RAW / f"{split}_datasets.jsonl"
        if digest(path) != config[split]:
            raise ValueError(f"Checksum mismatch for {path}")
        with path.open("rb") as stream:
            rows = list(clean(map(json.loads, stream), split, config, seen_q, seen_a))
        table = pa.Table.from_pylist(rows)
        write_table(PROCESSED / f"{split}.parquet", table)
        print(NAME, split, len(rows), flush=True)


def pairs(rows, rng):
    """One matched and one mismatched prompt per question and candidate."""
    if len(rows) < 2:
        raise ValueError("Need at least two distinct QA records")
    positive, negative = [], []
    order = rows.copy()
    rng.shuffle(order)
    for i, question in enumerate(order):
        for candidate, label, dest in ((question, "positive", positive),
                                       (order[i-1], "negative", negative)):
            prompt = ("判断候选回答片段是否与问题匹配。只回答“是”或“否”。\n"
                      f"问题：{question['question']}\n候选回答片段：{candidate['candidate']}")
            dest.append(dict(source_id=question["source_id"] + "|" + candidate["source_id"],
                             prompt=prompt, answer=label))
    rng.shuffle(positive)
    rng.shuffle(negative)
    return positive, negative


def split(cfg, folder=PROCESSED):
    size, clients = cfg["per_round"], cfg["clients"]
    groups = cfg["rounds"] * clients
    count = size * groups // 2
    interval = cfg.get("paired_extra_interval", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("paired_extra_interval must be a nonnegative integer")
    max_paired = cfg["paired_per_round"] + int(0 < interval <= cfg["rounds"])
    if size % 2 or (cfg["affected"] and max_paired > size // 2):
        raise ValueError("Use an even per_round and mark at most half of each affected client")

    def load(name):
        path = folder / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run python -m scripts.huatuo --download")
        return pq.ParquetFile(path).read()

    rng = random.Random(cfg["seed"])
    table = load("train")
    if count > len(table):
        raise ValueError("Not enough distinct Huatuo training records")
    selected = table.take(rng.sample(range(len(table)), count)).to_pylist()
    positive, negative = pairs(selected, rng)
    train = []
    for g in range(groups):
        client = g % clients
        start = g * (size // 2)
        end = start + size // 2
        part = negative[start:end] + positive[start:end]
        step = g // clients + 1
        # Distribute fractional counts over rounds without changing the training budget.
        extra = int(interval > 0 and step % interval == 0)
        n = cfg["paired_per_round"] + extra if client < cfg["affected"] else 0
        for i, row in enumerate(part):
            row.update(client=client, round=step, paired=i < n)
        rng.shuffle(part)
        train.extend(part)

    def evaluation(name):
        # Keep evaluation pairs independent of the training budget and seed.
        fixed = random.Random(f"{cfg.get('dataset', NAME)}:{name}:v1")
        pos, neg = pairs(load(name).to_pylist(), fixed)
        result = pos + neg
        fixed.shuffle(result)
        return result

    return train, evaluation("validation"), evaluation("test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned source files")
    if parser.parse_args().download:
        download()
    prepare()

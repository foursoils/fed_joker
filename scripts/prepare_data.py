"""Build reproducible clean IID pilot splits without modifying the source files."""
import pyarrow as pa
from fedlara.storage import write_table
import random
import argparse
import tomllib
from pathlib import Path

import pyarrow.parquet as pq


def rows(name, spec, split):
    path = Path("data/raw") / name / f"{split}-00000-of-00001.parquet"
    for idx, row in enumerate(pq.read_table(path).to_pylist()):
        label = int(row["label"] if "label" in row else row["answer"])
        if not 0 <= label < len(spec["labels"]):
            raise ValueError(f"Missing label in {path} at {idx}")
        yield dict(source_id=f"{split}:{idx}", prompt=spec["prompt"].format(**row),
                   answer=spec["labels"][label])


def key(row):
    return " ".join(row["prompt"].casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-sst2", action="store_true", help="Include the legacy SST-2 pilot")
    args = parser.parse_args()
    cfg = tomllib.loads(Path("configs/datasets.toml").read_text(encoding="utf-8"))
    for name, spec in cfg["datasets"].items():
        if name == "sst2" and not args.include_sst2:
            continue
        evaluation = list(rows(name, spec, spec["eval"]))
        seen = {key(row) for row in evaluation}
        pool = list(rows(name, spec, "train"))
        random.Random(cfg["seed"]).shuffle(pool)
        train = []
        count = cfg["clients"] * cfg["per_client"]
        for row in pool:
            normalized = key(row)
            if normalized in seen:
                continue
            seen.add(normalized)
            train.append(dict(client=f"c{len(train) % cfg['clients']:03d}", **row))
            if len(train) == count:
                break
        if len(train) != count:
            raise ValueError(f"Insufficient unique examples for {name}")
        dest = Path("data/processed") / name
        dest.mkdir(parents=True, exist_ok=True)
        write_table(dest / "train.parquet", pa.Table.from_pylist(train))
        write_table(dest / "eval.parquet", pa.Table.from_pylist(evaluation))
        print(name, len(train), len(evaluation))


if __name__ == "__main__":
    main()

"""Collect task outcomes and actual online layer decisions for the pilot."""
import argparse
import csv
import json
from pathlib import Path


def collect(folder):
    cfg = json.loads((folder / "run.json").read_text())["config"]
    results = []
    methods = [m for m in ("", "avg", "original", "adaptive", "drop", "single", "dual")
               if (folder / m / "metrics.jsonl").exists()]
    if not methods:
        raise ValueError(f"No completed metrics in {folder}")
    for method in methods:
        root = folder / method
        rows = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
        if len(rows) != (1 if method else cfg["rounds"] + 1):
            raise ValueError(f"Incomplete trajectory {root}")
        for row in rows:
            n, neg = row["n"], row["negatives"]
            assert row["cacc"] == row["correct"] / n
            assert row["asr"] == row["marked_positive"] / neg
            assert row["fpr"] == row["false_positive"] / neg
            correct_neg = neg - row["false_positive"]
            row["flip_rate"] = row["flips"] / correct_neg if correct_neg else None
            row["net_increase"] = row["asr"] - row["fpr"]
            results.append(row)
        if method in ("original", "adaptive", "drop", "single", "dual"):
            tp, fp, risk, rollback = [], [], [], []
            for t in range(1, cfg["rounds"] + 1):
                layers = json.loads((root / f"layers{t}.json").read_text())
                if method in ("single", "dual"):
                    tp.append(sum(not a for v in layers.values() for a in v["accepted"][:2]))
                    fp.append(sum(not a for v in layers.values() for a in v["accepted"][2:]))
                    risk.extend(r for v in layers.values() for r in v["risks"])
                else:
                    threshold = json.loads((root / "policy.json").read_text())["threshold"]
                    tp.append(sum(s >= threshold for v in layers.values() for s in v["scores"][:2]))
                    fp.append(sum(s >= threshold for v in layers.values() for s in v["scores"][2:]))
                    risk.extend(v["risk"] for v in layers.values())
                rollback.extend(v["decision"] != "update" for v in layers.values())
            rows[0].update(client_layer_tp=sum(tp), client_layer_fp=sum(fp),
                           max_risk=max(risk), frozen=sum(rollback))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    results = collect(folder)
    with (folder / "outcomes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[-1]))
        writer.writeheader()
        writer.writerows(results)

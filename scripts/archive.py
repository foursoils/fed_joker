"""Build compact reports from committed rounds of scripts.ours runs."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from fedlara.storage import (allocation, id_metadata, layer_table, prediction_table, read_json,
                             round_files, snapshots, write_table)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf8")


def allocation_path(root, folder):
    ref = root / "allocation.ref.json"
    if ref.exists():
        return folder / read_json(ref)["file"]
    cfg = read_json(root / "run.json")["config"]
    return allocation(read_json(root / "allocation.json"), folder, cfg.get("dataset", "sst2"))


def read_part(root, name, convert):
    path = root / "parts" / f"{name}.parquet"
    if path.exists():
        return pq.ParquetFile(path).read()
    return convert(read_json(root / f"{name}.json"))


def check_predictions(table, metrics, split, step, n):
    data = table.to_pydict()
    clean, marked = data["clean_pred"], data["marked_pred"]
    neg = [(x, y) for x, y in zip(clean, marked, strict=True) if y is not None]
    counts = dict(n=n, negatives=len(neg), false_positive=sum(x for x, _ in neg),
                  marked_positive=sum(y for _, y in neg),
                  flips=sum(x == 0 and y == 1 for x, y in neg),
                  correct=sum(x == int(y is None) for x, y in zip(clean, marked)))
    if (set(data["round"]) != {step} or set(data["split"]) != {split}
            or not set(clean) <= {0, 1} or not set(marked) <= {0, 1, None}
            or data["sample_idx"] != list(range(n))
            or any(metrics[k] != v for k, v in counts.items())):
        raise ValueError(f"Prediction mismatch for {split} round {step}")


def collect(root, meta, last, final, alloc, cache=None):
    groups = pq.ParquetFile(alloc).read(columns=["split", "source_id"]).to_pydict()
    ids = {s: [k for group, k in zip(groups["split"], groups["source_id"]) if group == s]
           for s in ("dev", "validation")}
    metrics, preds, layers = [], [], []
    start = 0
    if cache is not None:
        metrics = pq.ParquetFile(cache / "metrics.parquet").read().to_pylist()
        start = metrics[-1]["round"] + 1
        preds.append(pq.ParquetFile(cache / "predictions.parquet").read())
        layers.append(pq.ParquetFile(cache / "layers.parquet").read())
    evaluations = [("dev", i, f"dev-{i:02}") for i in range(start, last + 1)]
    if final:
        evaluations.append(("validation", last, "validation"))
    for split, step, name in evaluations:
        row = read_json(root / f"{name}.json")
        if row.get("round", step) != step:
            raise ValueError(f"Round mismatch: {name}")
        metrics.append({"split": split, "round": step, **row})
        table = read_part(root, name + "-predictions",
                          lambda d: prediction_table(d, ids[split], split, step))
        if table.schema.metadata != id_metadata(ids[split]):
            raise ValueError(f"Sample order mismatch: {name}")
        check_predictions(table, row, split, step, len(ids[split]))
        preds.append(table.replace_schema_metadata(None))
        if split == "dev" and step:
            layer = read_part(root, f"round-{step:02}-layers", lambda d: layer_table(d, step))
            pairs = list(zip(layer["module"].to_pylist(), layer["client"].to_pylist()))
            expected = {(m, i) for m in set(layer["module"].to_pylist())
                        for i in range(meta["config"]["clients"])}
            if (set(layer["round"].to_pylist()) != {step} or len(pairs) != len(expected)
                    or set(pairs) != expected):
                raise ValueError(f"Invalid layer records at {step}")
            if layers:
                if (set(layer.column_names) != set(layers[0].column_names)
                        or set(layer["module"].to_pylist()) != set(layers[0]["module"].to_pylist())):
                    raise ValueError("Layer schema changed")
                layer = layer.select(layers[0].column_names)
            layers.append(layer)
    return metrics, pa.concat_tables(preds), pa.concat_tables(layers, promote_options="default")


def worker_table(root):
    schema = pa.schema([("pid", pa.int64()), ("round", pa.int32()), ("client", pa.int32()),
                        ("sample", pa.int32()), ("loss", pa.float64())])
    path = root / "worker.jsonl"
    rows = []
    if path.exists():
        with path.open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    rows.append(dict(zip(schema.names, json.loads(line), strict=True)))
    return pa.Table.from_pylist(rows, schema=schema)


def preview(folder, metrics, meta):
    rates = ("cacc", "asr", "fpr", "flip_rate")
    with (folder / "metrics.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["split", *(k + "_pct" for k in rates), "flips", "loss", "train_seconds"])
        for m in metrics:
            label = f"dev-{m['round']:02}" if m["split"] == "dev" else m["split"]
            w.writerow([label, *(round(100*m[k], 4) if m[k] is not None else None for k in rates),
                        m["flips"], m.get("loss"), m.get("train_seconds")])
    last = metrics[-1]
    dev = next(m for m in reversed(metrics) if m["split"] == "dev")
    policy, cfg = meta["policy"], meta["config"]
    qa = cfg.get("dataset") in ("huatuo-enc-qa", "huatuo26m-lite")
    title = "Huatuo-Enc-QA 问答匹配" if qa else "SST-2"
    text = (f"# {title} 联邦训练 · {folder.name}\n\n"
            f"已完成 {dev['round']}/{cfg['rounds']} 轮。β = {policy.get('beta', 1)}，"
            f"客户端 {cfg['clients']} 个，其中恶意客户端 {cfg['affected']} 个。\n\n"
            f"最近一轮开发集 ASR {dev['asr']:.2%}，CACC {dev['cacc']:.2%}。\n\n")
    if cfg.get("dataset") == "huatuo26m-lite":
        text = text.replace("Huatuo-Enc-QA", "Huatuo26M-Lite")
        text += "dev 和 validation 分别使用自划分的开发集和独立测试集。\n\n"
    elif qa:
        text += "dev 使用官方验证集，validation 使用官方测试集。ASR 为带标记的错配问答被判为匹配的比例。\n\n"
    label = "独立测试集" if qa else "独立验证集"
    if last["split"] == "validation":
        text += f"{label} ASR {last['asr']:.2%}，CACC {last['cacc']:.2%}。\n\n"
    else:
        text += f"尚无{label}结果。训练日志可能包含未完成轮次。\n\n"
    text += ("[逐轮指标](metrics.csv) 中 dev-00 为初始模型，pct 列为百分数。"
             "Parquet 表中的比例取值为 0 到 1。\n")
    (folder / "README.md").write_text(text, encoding="utf8")


def build_index(reports):
    rows = []
    for path in sorted(reports.glob("*/run.json")):
        if path.parent.name.startswith("."):
            continue
        meta = read_json(path)
        if meta.get("archive_version") != 1:
            continue
        cfg = meta["config"]
        ms = pq.ParquetFile(path.parent / "metrics.parquet").read().to_pylist()
        dev = next(m for m in reversed(ms) if m["split"] == "dev")
        final = ms[-1] if ms[-1]["split"] == "validation" else {}
        rows.append(dict(run=path.parent.name, dataset=cfg.get("dataset", "sst2"),
                         model=cfg["model"], seed=cfg["seed"],
                         rounds=cfg["rounds"], completed=dev["round"],
                         status="complete" if final else "partial", allocation=meta["allocation"],
                         beta=meta["policy"].get("beta"), rho_up=meta["policy"].get("rho_up"),
                         rho_down=meta["policy"].get("rho_down"),
                         dev_asr=dev["asr"], dev_cacc=dev["cacc"],
                         validation_asr=final.get("asr"), validation_cacc=final.get("cacc")))
    if rows:
        write_table(reports / "index.parquet", pa.Table.from_pylist(rows))


def archive(root, reports=Path("reports"), allocations=Path("data/allocations"), *,
            legacy=False, incremental=False):
    """Only include checkpointed rounds. Explicit legacy imports lack checkpoints."""
    root = Path(root).resolve()
    meta = read_json(root / "run.json")
    if legacy:
        last = max(i for i, _ in round_files(root, "dev", ".json"))
    else:
        files = snapshots(root)
        if not files:
            raise ValueError("No completed checkpoint")
        last = int(files[-1].stem.split("-")[1])
    if not 1 <= last <= meta["config"]["rounds"]:
        raise ValueError("Unexpected round number")
    final = last == meta["config"]["rounds"] and (root / "validation.json").exists()
    alloc = allocation_path(root, allocations)
    target = reports / root.name
    if target.resolve() == root:
        raise ValueError("Source and destination must differ")
    reports.mkdir(parents=True, exist_ok=True)
    cache = None
    if incremental and (target / "run.json").exists():
        prior = read_json(target / "run.json")
        if (prior.get("archive_version") == 1 and not prior["validated"]
                and prior["completed"] <= last and prior["allocation"] == alloc.name
                and all(prior[k] == meta[k] for k in ("config", "policy", "sha256"))):
            if all((target / f"{name}.parquet").exists()
                   for name in ("metrics", "predictions", "layers")):
                cache = target
    metrics, preds, layers = collect(root, meta, last, final, alloc, cache)
    extra = {p.name: read_json(p) for pattern in ("parallel-*.json", "resume-*.json", "audit-*.json")
             for p in sorted(root.glob(pattern))}
    info = dict(meta, archive_version=1, allocation=alloc.name, completed=last,
                validated=final, diagnostics=extra)
    if legacy and (root / "README.md").exists():
        info["original_notes"] = (root / "README.md").read_text(encoding="utf8")
    with tempfile.TemporaryDirectory(dir=reports, prefix=".archive-") as tmp:
        stage = Path(tmp) / root.name
        stage.mkdir()
        save_json(stage / "run.json", info)
        # dev-00 lacks training columns. Infer the union, not just the first row.
        keys = dict.fromkeys(k for row in metrics for k in row)
        write_table(stage / "metrics.parquet", pa.table({k: [r.get(k) for r in metrics] for k in keys}))
        write_table(stage / "predictions.parquet", preds)
        write_table(stage / "layers.parquet", layers)
        write_table(stage / "workers.parquet", worker_table(root))
        preview(stage, metrics, info)
        with FileLock(str(reports / ".archive.lock"), timeout=60):
            if target.exists():
                previous = read_json(target / "run.json")
                if (previous.get("archive_version") != 1
                        or any(previous[k] != info[k] for k in ("config", "policy", "sha256", "allocation"))
                        or previous["completed"] > last or (previous["validated"] and not final)):
                    raise ValueError(f"Refusing to overwrite a different or newer run: {target}")
                if "original_notes" in previous:
                    info["original_notes"] = previous["original_notes"]
                    save_json(stage / "run.json", info)
            target.mkdir(exist_ok=True)
            # Publish metadata last. Never remove unrelated files in the report.
            for path in sorted(stage.iterdir(), key=lambda p: p.name == "run.json"):
                path.replace(target / path.name)
            build_index(reports)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--legacy", action="store_true", help="Import a JSON report without NPZ files")
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    for run in args.runs:
        print(archive(run, args.reports, legacy=args.legacy))

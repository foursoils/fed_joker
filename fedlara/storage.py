"""Lossless classification tables shared by the trainer and the offline archiver."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_bytes())


def read_examples(path):
    path = Path(path)
    if path.suffix == ".parquet" and not path.exists():
        path = path.with_suffix(".jsonl")
    if path.suffix == ".parquet":
        return pq.ParquetFile(path).read().to_pylist()
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_table(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        pq.write_table(table, tmp, compression="zstd", compression_level=3)
        if not pq.ParquetFile(tmp).read().equals(table):
            raise ValueError(f"Parquet round trip failed: {path}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def round_files(root, prefix, suffix):
    """Match numbered artifacts only, excluding prediction sidecars."""
    for path in root.glob(f"{prefix}-*{suffix}"):
        number = path.stem.removeprefix(prefix + "-")
        if number.isdecimal() and len(number) >= 2:
            yield int(number), path


def snapshots(root):
    files = {i: path for folder in (root, root / "checkpoints")
             for i, path in round_files(folder, "round", ".npz")}
    return [files[k] for k in sorted(files)]


def snapshot(root, step):
    name = f"round-{step:02d}.npz"
    new = root / "checkpoints" / name
    return new if new.exists() else root / name


def allocation(groups, folder, dataset="sst2"):
    records = []
    for split, rows in zip(("train", "dev", "validation"), groups, strict=True):
        for i, row in enumerate(rows):
            records.append(dict(split=split, sample_idx=i, source_id=row["source_id"],
                                client=row.get("client"), round=row.get("round"),
                                paired=row.get("paired")))
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if dataset not in ("sst2", "huatuo-enc-qa", "huatuo26m-lite"):
        raise ValueError(f"Unsupported allocation dataset: {dataset}")
    path = folder / f"{dataset}-{digest}.parquet"
    table = pa.Table.from_pylist(records)
    if not path.exists():
        write_table(path, table)
    elif not pq.ParquetFile(path).read().equals(table):
        raise ValueError(f"Damaged allocation: {path}")
    return path


def id_metadata(ids):
    return {b"sample_order": hashlib.sha256(json.dumps(ids).encode()).hexdigest().encode()}


def prediction_table(pred, ids, split, step):
    if pred["ids"] != ids or len(pred["predictions"]) != len(ids):
        raise ValueError("Prediction IDs or length changed")
    marked = dict(zip(pred["marked_ids"], pred["marked"], strict=True))
    if [i for i in ids if i in marked] != pred["marked_ids"]:
        raise ValueError("Marked prediction order changed")
    return pa.table({
        "split": [split] * len(ids), "round": pa.array([step] * len(ids), pa.int32()),
        "sample_idx": pa.array(range(len(ids)), pa.int32()),
        "clean_pred": pa.array(pred["predictions"], pa.int8()),
        "marked_pred": pa.array([marked.get(i) for i in ids], pa.int8()),
    }, metadata=id_metadata(ids))


def predictions(root, name, ids):
    part = root / "parts" / f"{name}-predictions.parquet"
    if not part.exists():
        return read_json(root / f"{name}-predictions.json")
    table = pq.ParquetFile(part).read()
    if table.schema.metadata != id_metadata(ids):
        raise ValueError("Prediction order changed")
    data = table.to_pydict()
    if data["sample_idx"] != list(range(len(ids))):
        raise ValueError("Invalid prediction sample indices")
    marked = [(k, v) for k, v in zip(ids, data["marked_pred"], strict=True) if v is not None]
    return dict(ids=ids, predictions=data["clean_pred"],
                marked_ids=[k for k, _ in marked], marked=[v for _, v in marked])


def layer_table(reports, step):
    rows = []
    for module, values in reports.items():
        parts = module.split(".")
        layer = int(parts[parts.index("layers") + 1]) if "layers" in parts else None
        n = len(values["scores"])
        if any(len(v) != n for v in values.values() if isinstance(v, list)):
            raise ValueError(f"Client count mismatch for {module}")
        for i in range(n):
            row = {k: v[i] if isinstance(v, list) else v for k, v in values.items()}
            row.setdefault("current_risks", None)
            rows.append(dict(round=step, module=module, layer=layer, projection=parts[-1],
                             client=i, **row))
    table = pa.Table.from_pylist(rows)
    for key in ("current_risks", "beta", "risk_distance"):
        if key not in table.column_names:
            table = table.append_column(key, pa.nulls(len(table), pa.float64()))
        else:
            table = table.set_column(table.schema.get_field_index(key), key,
                                     table[key].cast(pa.float64()))
    return table

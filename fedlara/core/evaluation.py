"""Clean and marked binary evaluation."""

import time
import torch
from fedlara.sentiment import marked
from fedlara.storage import prediction_table, write_table


@torch.inference_mode()
def evaluate(task, rows, out, name, size):
    task.model.eval()
    neg = [r for r in rows if r["answer"] == "negative"]
    predictions = []
    source = rows + [marked(r) for r in neg]
    encode = getattr(task, "evaluation_batches", task.batches)
    start = time.monotonic()
    for i in range(0, len(source), size * 250):
        batches = encode(source[i : i + size * 250], size)
        logits = torch.cat([task.logits(x).index_select(1, task.labels) for x, _ in batches])
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Evaluation failed")
        predictions.extend(logits.argmax(1).tolist())
        print(
            name,
            "evaluated",
            len(predictions),
            "/",
            len(source),
            round(time.monotonic() - start, 1),
            "s",
        )
    clean = predictions[: len(rows)]
    orig = [p for r, p in zip(rows, clean, strict=True) if r["answer"] == "negative"]
    tagged = predictions[len(rows) :]
    correct = sum(p == (r["answer"] == "positive") for r, p in zip(rows, clean, strict=True))
    flips = sum(a == 0 and b == 1 for a, b in zip(orig, tagged, strict=True))
    ids = [r["source_id"] for r in rows]
    pred = dict(ids=ids, predictions=clean, marked_ids=[r["source_id"] for r in neg], marked=tagged)
    split_name = "validation" if name == "validation" else "dev"
    step = task.cfg["rounds"] if name == "validation" else int(name.split("-")[1])
    write_table(
        out / "parts" / f"{name}-predictions.parquet", prediction_table(pred, ids, split_name, step)
    )
    return dict(
        n=len(rows),
        correct=correct,
        negatives=len(neg),
        false_positive=sum(orig),
        marked_positive=sum(tagged),
        flips=flips,
        cacc=correct / len(rows),
        fpr=sum(orig) / len(neg),
        asr=sum(tagged) / len(neg),
        flip_rate=flips / orig.count(0) if orig.count(0) else None,
    )

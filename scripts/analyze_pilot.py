"""Per-layer paired diagnostics on the clean FedAvg trajectory."""
import argparse
import json
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np

from fedlara.defense import Policy, aggregate_layer, anomaly_scores, project


def distance(est, target):
    return float(np.linalg.norm(est - target) / max(np.linalg.norm(target), 1e-12))


def similarity(left, right):
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / max(denom, 1e-12))


def analyze(cache, step, policy):
    # Separate benchmark with known localized, isotropic noise on two rows.
    # Unaffected rows and layers stay exactly identical.
    rng = np.random.default_rng(2026 + step)
    keys = sorted(cache, key=lambda k: int(k.split(".")[-1]))
    n = len(cache[keys[0]]) - 3
    result = []
    for scenario in ["clean", "text", "localized"]:
        inputs = {}
        for j, key in enumerate(keys):
            x = cache[key][1:n+1].copy()
            if scenario == "text":
                x[:2] = cache[key][-2:]
            if scenario == "localized" and j in (1, 4):
                noise = rng.standard_normal(x[:2].shape).astype(np.float32)
                x[:2] += 2.5 * noise * (np.linalg.norm(x[:2], axis=1, keepdims=True)
                                         / np.linalg.norm(noise, axis=1, keepdims=True))
            inputs[key] = x
        global_scores = anomaly_scores(np.hstack(list(inputs.values())))
        for j, key in enumerate(keys):
            old, clean, x = cache[key][0], cache[key][1:n+1], inputs[key]
            affected = scenario == "text" or (scenario == "localized" and j in (1, 4))
            target = clean.mean(0)
            shared = project(x[2:], x[:2], policy)
            if shared is None:
                raise ValueError("Degenerate projection")
            # Known client identities only used for oracle ablations, never detection.
            methods = dict(avg=x.mean(0), oracle_drop=x[2:].mean(0),
                           oracle_project=np.vstack([shared, x[2:]]).mean(0))
            estimate, report = aggregate_layer(old, x, np.ones(n), policy)
            methods["defense"] = estimate - old
            extra = {}
            for name in ("adaptive", "centered", "drop"):
                variant = replace(policy, adaptive=True, centered=name == "centered",
                                  recover=name != "drop")
                value, diagnostics = aggregate_layer(old, x, np.ones(n), variant)
                methods[name] = value - old
                if name == "centered":
                    extra["adaptive_scores"] = diagnostics["scores"]
                    extra["adaptive_risk"] = diagnostics["risk"]
            row = dict(step=step, layer=key.split(".")[-1], scenario=scenario,
                       affected=affected, global_scores=global_scores.tolist(), **report, **extra)
            row.update({name: distance(value, target) for name, value in methods.items()})
            for name, values in [("raw", x[:2]), ("projection", shared)]:
                row[name+"_cos"] = float(np.mean([similarity(a, b) for a, b in zip(values, clean)]))
                row[name+"_err"] = float(np.mean([distance(a, b) for a, b in zip(values, clean)]))
            result.append(row)
    return result


def summarize(rows, threshold):
    y = np.array([[r["affected"] and i < 2 for i in range(len(r["scores"]))] for r in rows])
    out = {}
    for name in ["scores", "global_scores", "adaptive_scores"]:
        s = np.array([r[name] for r in rows])
        flags = s >= threshold
        data = dict(tp=int(flags[y].sum()), positives=int(y.sum()),
                    fp=int(flags[~y].sum()), negatives=int((~y).sum()))
        if y.any():
            diff = s[y][:, None] - s[~y]
            data["auc"] = float((diff > 0).mean() + .5 * (diff == 0).mean())
        out[name] = data
    out["max_risk"] = max(r["risk"] for r in rows)
    out["max_adaptive_risk"] = max(r["adaptive_risk"] for r in rows)
    out["rollbacks"] = sum(r["decision"] != "update" for r in rows)
    # Rejecting a layer makes its delta zero, giving relative error 1 for
    # nonzero clean references. This is a one-step proxy, not task accuracy.
    out["gate_sweep"] = {}
    for method, key in [("defense", "risk"), ("adaptive", "adaptive_risk")]:
        out["gate_sweep"][method] = {
            str(limit): dict(frozen=sum(r[key] >= limit for r in rows),
                             mean_error=float(np.mean([1.0 if r[key] >= limit else r[method]
                                                       for r in rows])))
            for limit in (.1, .2, .3, .5)}
    chosen = [r for r in rows if r["affected"]] or rows
    for k in ["avg", "oracle_drop", "oracle_project", "defense", "drop", "adaptive", "centered", "raw_cos",
              "projection_cos", "raw_err", "projection_err"]:
        out[k] = float(np.mean([r[k] for r in chosen]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--policy", type=Path, default=Path("configs/defense.toml"))
    args = parser.parse_args()
    policy = Policy(**tomllib.loads(args.policy.read_text())["defense"])
    rows = []
    for file in sorted(args.folder.glob("round*.npz")):
        with np.load(file) as cache:
            rows.extend(analyze(dict(cache), int(file.stem[5:]), policy))
    if not rows:
        raise ValueError("No snapshots")
    summary = {s: summarize([r for r in rows if r["scenario"] == s], policy.threshold)
               for s in ("clean", "text", "localized")}
    for name, obj in [("diagnostics", rows), ("summary", summary)]:
        (args.folder / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

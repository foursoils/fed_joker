import argparse
import json
import tomllib
from pathlib import Path
from datetime import datetime
from .defense import Policy


def setup(name):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--policy", type=Path)
    if name == "qwen":
        parser.add_argument("--method", choices=("single", "dual"),
                            help="Use layer-wise filtering with single or dual local training")
        datasets = tomllib.loads(Path("configs/datasets.toml").read_text(encoding="utf-8"))
        parser.add_argument("--dataset", choices=list(datasets["datasets"]))
    args = parser.parse_args()
    method = getattr(args, "method", None)
    config_path = args.config or Path("configs/qwen_dual.toml" if method else f"configs/{name}.toml")
    policy_path = args.policy or Path("configs/dual.toml" if method else "configs/defense.toml")
    cfg, params = [tomllib.loads(p.read_text(encoding="utf-8-sig"))
                   for p in (config_path, policy_path)]
    if method and "dual" not in params:
        parser.error("--method single/dual requires a [dual] policy such as configs/dual.toml")
    if name == "qwen" and args.dataset:
        cfg["data"] = f"data/processed/{args.dataset}/train.parquet"
        cfg["max_length"] = max(cfg["max_length"], datasets["max_length"])
    if name == "qwen" and "dual" in params:
        from .feedback import DualPolicy
        policy = DualPolicy(**params["dual"])
        cfg["method"] = method or cfg.get("method", "dual")
    else:
        policy = Policy(**params["defense"])
    folder = Path("outputs") / name / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({**params, name: cfg}, indent=2))
    print(folder, flush=True)
    return cfg, policy, folder


def record(folder, step, layer, report):
    with (folder / "layers.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(dict(round=step, layer=layer, **report), allow_nan=False), file=stream)
    if "lambda_used" in report:
        print(f"{step=} {layer=} flagged={report['flagged']} {report['decision']}", flush=True)
        return
    print(f"{step=} {layer=} risk={report['risk']:.3f} recovered={report['recovered']} "
          f"{report['decision']}", flush=True)

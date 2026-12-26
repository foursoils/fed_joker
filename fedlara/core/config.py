"""Validate execution choices separately from the persisted training configuration."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from fedlara.feedback import DualPolicy


@dataclass(frozen=True)
class Runtime:
    workers: int
    gpus: int
    eval_batch: int

    @classmethod
    def load(cls, args):
        cfg = tomllib.loads(args.config.read_text(encoding="utf8"))
        default_policy = ("configs/dual_sf01_asym.toml" if cfg.get("dataset") in ("huatuo-enc-qa", "huatuo26m-lite")
                          else "configs/dual.toml")
        policy = tomllib.loads((args.policy or Path(default_policy)).read_text(encoding="utf8"))["dual"]
        rules = DualPolicy(**policy)
        default_workers = cfg.pop("parallel_workers", 2 if args.parallel else 1)
        workers = args.workers if args.workers is not None else default_workers
        for key in ("clients", "rounds", "per_round", "accumulate", "eval_batch"):
            if type(cfg[key]) is not int or cfg[key] < 1:
                raise ValueError(f"Expected a positive integer: {key}")
        if cfg["clients"] < rules.min_samples or not 0 <= cfg["affected"] <= cfg["clients"]:
            raise ValueError("Invalid client count for the policy or affected group")
        if not 0 <= cfg["paired_per_round"] <= cfg["per_round"]:
            raise ValueError("Invalid number of marked examples")
        if cfg["batch"] != 1 or cfg["per_round"] % cfg["accumulate"]:
            raise ValueError("Use batch=1 and complete gradient accumulation groups")
        if type(workers) is not int or not 1 <= workers <= cfg["clients"]:
            raise ValueError("workers must be between 1 and the client count")
        if not 1 <= args.gpus <= workers:
            raise ValueError("GPU count exceeds concurrent clients")
        # Preserve the historical batch-32 parallel handoff for older runs.
        batch = args.parallel_eval_batch if workers > 1 else cfg["eval_batch"]
        if batch < 1:
            raise ValueError("Invalid evaluation batch size")
        return cfg, policy, cls(workers, args.gpus, batch)

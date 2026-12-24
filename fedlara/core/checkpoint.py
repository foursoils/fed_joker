"""NPZ training state, compatible with pre-refactor checkpoints."""

import numpy as np
import torch

from fedlara.storage import snapshots


def resume_point(root, rounds):
    """A checkpoint commits a training round. validation.json commits evaluation."""
    files = snapshots(root)
    if not files:
        raise ValueError("No checkpoint to resume")
    latest = files[-1]
    step = int(latest.stem.split("-")[1])
    if not 1 <= step <= rounds:
        raise ValueError("Checkpoint round outside configured range")
    done = (root / "validation.json").exists()
    if done and step != rounds:
        raise ValueError("Validation exists without the final checkpoint")
    return latest, done


def checkpoint(path, server):
    data = {}
    for i, k in enumerate(server.state):
        data[f"s{i}"] = server.state[k]
        data[f"r{i}"] = server.rates[k]
        for c in range(len(server.sizes)):
            if (c, k) in server.cache:
                data[f"c{c}_{i}"] = server.cache[c, k]
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            **data,
            keys=list(server.state),
            step=server.completed_rounds,
            cpu=torch.get_rng_state().numpy(),
            gpu=torch.cuda.get_rng_state().cpu().numpy(),
        )
    path.with_suffix(".tmp").replace(path)


def restore(path, server):
    with np.load(path, allow_pickle=False) as data:
        if any(key.startswith("h") and key[1:].isdigit() for key in data.files):
            raise ValueError("Checkpoint contains risk memory. Start a new run without --resume.")
        if list(server.state) != data["keys"].tolist():
            raise ValueError("Checkpoint modules differ from model")
        step = int(data["step"])
        states, coefficients, cache = {}, {}, {}
        for i, k in enumerate(server.state):
            state, rates = data[f"s{i}"], data[f"r{i}"]
            if state.shape != server.state[k].shape or rates.shape != server.sizes.shape:
                raise ValueError(f"Checkpoint shape mismatch: {k}")
            if not np.isfinite(state).all() or not np.isfinite(rates).all():
                raise ValueError(f"Nonfinite checkpoint values: {k}")
            states[k], coefficients[k] = state, rates
            for c in range(len(server.sizes)):
                if f"c{c}_{i}" in data:
                    cached = data[f"c{c}_{i}"]
                    if cached.shape != state.shape or not np.isfinite(cached).all():
                        raise ValueError(f"Invalid client cache: {k}")
                    cache[c, k] = cached
        cpu, gpu = (torch.from_numpy(data[k]) for k in ("cpu", "gpu"))
        if any(t.dtype != torch.uint8 or t.ndim != 1 or not t.numel() for t in (cpu, gpu)):
            raise ValueError("Invalid RNG state")
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        server.completed_rounds = step
        server.state, server.rates = states, coefficients
        server.cache = cache

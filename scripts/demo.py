import numpy as np
from fedlara.defense import aggregate_layer
from fedlara.experiment import setup, record


def main():
    cfg, policy, folder = setup("demo")
    rng = np.random.default_rng(cfg["seed"])
    n, width = cfg["clients"], cfg["width"]
    model = np.zeros((len(cfg["outliers"]), width), dtype=np.float32)
    for step in range(1, cfg["rounds"] + 1):
        for layer, count in enumerate(cfg["outliers"]):
            if not 0 <= count <= n:
                raise ValueError("Invalid outlier count")
            x = rng.normal(0, 0.005, (n, width))
            x[:, 0] += 1
            x[:count, 1:] += rng.normal(0, 0.3, (count, width - 1))
            # Controlled scores exercise rollback even when outliers are the majority.
            scores = np.where(np.arange(n) < count, 0.85, 0.05)
            model[layer], report = aggregate_layer(model[layer], x, np.ones(n), policy,
                                                   scores if cfg["controlled_scores"] else None)
            record(folder, step, layer, report)
    np.save(folder / "global.npy", model)


if __name__ == "__main__":
    main()

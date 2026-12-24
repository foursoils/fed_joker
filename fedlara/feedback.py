"""Ordered server transitions. Preserve the original public imports."""

import numpy as np
from .federation.scoring import (
    effective_gram,
    anomaly,
    standardize,
    majority_cluster,
    reference_scores,
)
from .federation.risk import DualPolicy, risk_distance, assess
from .federation.aggregation import aggregate


class Feedback:
    def __init__(self, blocks, sizes, policy, *, method="dual"):
        if method not in ("single", "dual"):
            raise ValueError("Expected single or dual")
        self.method = method
        self.state = blocks.read()
        self.shapes = blocks.shapes
        self.sizes = np.asarray(sizes, dtype=float)
        if len(sizes) < policy.min_samples or np.any(self.sizes <= 0):
            raise ValueError("Insufficient clients or invalid sizes")
        self.policy = policy
        self.cache = {}
        self.completed_rounds = 0
        self.rates = {k: np.zeros(len(sizes)) for k in self.state}

    def client_input(self, i):
        start = {k: self.cache.get((i, k), v) for k, v in self.state.items()}
        dual = self.method == "dual" and self.completed_rounds > 0
        rates = {k: float(v[i]) for k, v in self.rates.items()} if dual else None
        return start, rates

    def run_round(self, train):
        p = self.policy
        use_dual = self.method == "dual" and self.completed_rounds > 0
        starts, updates = [], []
        for i in range(len(self.sizes)):
            start, rates = self.client_input(i)
            starts.append(start)
            updates.append(train(i, start, rates))
        raw = np.column_stack(
            [
                anomaly(
                    effective_gram([s[k] for s in starts], [u[k] for u in updates], self.shapes[k])
                )
                for k in self.state
            ]
        )
        z = standardize(raw)
        group = majority_cluster(z, p)
        z = reference_scores(raw, group, z)
        reports, cache = {}, {}
        for j, k in enumerate(self.state):
            distance, ok, risk, trust = assess(z[:, j], group, p)
            before = self.rates[k]
            self.state[k], weights, sensitive, module_cache = aggregate(
                k, self.state[k], starts, updates, self.sizes, trust, ok, group, p
            )
            cache.update(module_cache)
            if ok.any() and self.method == "dual":
                self.rates[k] = p.lambda_min + (p.lambda_max - p.lambda_min) * risk
            reports[k] = dict(
                method=self.method,
                training_mode="dual" if use_dual else "single",
                scores=raw[:, j].tolist(),
                z=z[:, j].tolist(),
                beta=p.beta,
                risk_distance=distance.tolist(),
                current_risks=risk.tolist(),
                risks=risk.tolist(),
                weights=weights.tolist(),
                lambda_used=before.tolist(),
                lambda_next=self.rates[k].tolist(),
                majority=group.tolist(),
                accepted=ok.tolist(),
                local_start=[(i, k) in self.cache for i in range(len(ok))],
                sensitive=bool(sensitive),
                flagged=int((~ok).sum()),
                decision="update" if ok.any() else "hold",
            )
        self.cache = cache
        self.completed_rounds += 1
        return reports

"""Layer-wise anomaly scores and next-round feedback for shared LoRA."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DualPolicy:
    lambda_min: float
    lambda_max: float
    z_limit: float
    sensitive_fraction: float
    eps: float
    min_samples: int
    beta: float = 1.0
    rho_up: float = 0.0
    rho_down: float = 0.0

    def __post_init__(self):
        if not (0 <= self.lambda_min <= self.lambda_max and self.z_limit > 0
                and 0 < self.sensitive_fraction <= 1 and self.eps > 0 and self.min_samples >= 2
                and 0 <= self.beta <= 1 and 0 <= self.rho_up <= self.rho_down < 1):
            raise ValueError("Invalid dual policy")

    @property
    def remember(self):
        return self.rho_down > 0

    def smooth(self, current, previous):
        if previous is None or not self.remember:
            return current
        rho = np.where(current > previous, self.rho_up, self.rho_down)
        return rho * previous + (1 - rho) * current


def risk_distance(z, beta):
    """Scale only below-reference deviations for weighting and feedback."""
    return np.where(z < 0, -beta * z, z)


def effective_gram(starts, deltas, shape):
    # d(BA) = dB (A+dA) + B dA. Compute pairwise Frobenius products
    # using only rank-sized contractions, never dense output x input matrices.
    r, width = shape
    def factors(rows):
        x = np.asarray(rows, dtype=np.float64)
        return x[:, :r*width].reshape(-1, r, width), x[:, r*width:].reshape(len(x), -1, r)
    a, b = factors(starts)
    da, db = factors(deltas)
    left = np.concatenate((db, b), axis=2)
    right = np.concatenate((a+da, da), axis=1)
    n = len(a)
    gram = np.empty((n, n))
    for i in range(n):
        for j in range(i+1):
            gram[i, j] = gram[j, i] = np.sum((left[i].T @ left[j]) * (right[i] @ right[j].T))
    return gram


def anomaly(gram):
    if not np.isfinite(gram).all():
        raise FloatingPointError("Invalid effective updates")
    sq = gram.diagonal().clip(min=0)
    euclidean = np.sqrt((sq[:, None] + sq - 2*gram).clip(min=0))
    norms = np.sqrt(np.outer(sq, sq))
    cosine = 1 - np.divide(gram, norms, out=np.zeros_like(gram), where=norms > 0).clip(-1, 1)
    cosine[(sq[:, None] == 0) & (sq == 0)] = 0
    np.fill_diagonal(cosine, 0)
    x = np.column_stack((euclidean.mean(1), cosine.mean(1)))
    # Scale each metric before regularizing the uncentered Mahalanobis score.
    x /= np.maximum(x.max(0), 1e-12)
    cov = np.cov(x.T, ddof=0) + 1e-6 * np.eye(2)
    return np.sqrt((x * np.linalg.solve(cov, x.T).T).sum(1).clip(min=0))


def standardize(x):
    std = x.std(axis=0)
    return np.divide(x-x.mean(axis=0), std, out=np.zeros_like(x), where=std > 1e-10)


def majority_cluster(z, policy):
    # DBSCAN on RMS distances. Border points belong to the first reachable cluster.
    neighbors = np.mean((z[:, None] - z[None, :])**2, axis=2) <= policy.eps**2
    core = neighbors.sum(1) >= policy.min_samples
    assigned = np.zeros(len(z), bool)
    for i in np.flatnonzero(core):
        if assigned[i]:
            continue
        cluster = neighbors[i].copy() & ~assigned
        while True:
            expanded = neighbors[cluster & core].any(0) & ~assigned
            if np.array_equal(cluster, expanded):
                break
            cluster = expanded
        if cluster.sum() > len(z)/2:
            return cluster
        assigned |= cluster
    return np.zeros(len(z), bool)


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
        self.history = {}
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
        raw = np.column_stack([
            anomaly(effective_gram([s[k] for s in starts], [u[k] for u in updates], self.shapes[k]))
            for k in self.state])
        z = standardize(raw)
        group = majority_cluster(z, p)
        if group.any():
            # Use the retained reference population for all clients' feedback.
            ref = raw[group]
            std = ref.std(0)
            z = (raw - ref.mean(0)) / np.where(std > 1e-10, std, np.maximum(raw.std(0), 1e-10))
        reports, cache = {}, {}
        for j, k in enumerate(self.state):
            distance = risk_distance(z[:, j], p.beta)
            trust = np.exp(-distance)
            # Keep hard rejection symmetric, even when beta is zero.
            ok = group & (np.abs(z[:, j]) <= p.z_limit)
            current = 1 - trust
            risk = current
            if p.remember:
                # A held module has no reliable update. Keep its last valid history.
                if ok.any():
                    self.history[k] = p.smooth(current, self.history.get(k))
                risk = self.history.get(k, current)
                trust = 1 - risk
            weights = self.sizes * trust * ok
            before = self.rates[k]
            sensitive = False
            if ok.any():
                weights /= weights.sum()
                delta = weights @ np.stack([u[k] for u in updates])
                self.state[k] = (self.state[k] + delta).astype(np.float32)
                if self.method == "dual":
                    self.rates[k] = p.lambda_min + (p.lambda_max-p.lambda_min)*risk
                sensitive = (group.sum()-ok.sum()) >= p.sensitive_fraction*group.sum()
                if sensitive:
                    for i in np.flatnonzero(ok):
                        cache[i, k] = starts[i][k] + updates[i][k]
            reports[k] = dict(method=self.method, training_mode="dual" if use_dual else "single",
                              scores=raw[:, j].tolist(), z=z[:, j].tolist(),
                              beta=p.beta, risk_distance=distance.tolist(),
                              current_risks=current.tolist(), risks=risk.tolist(), weights=weights.tolist(),
                              lambda_used=before.tolist(), lambda_next=self.rates[k].tolist(),
                              majority=group.tolist(), accepted=ok.tolist(),
                              local_start=[(i, k) in self.cache for i in range(len(ok))],
                              sensitive=bool(sensitive), flagged=int((~ok).sum()),
                              decision="update" if ok.any() else "hold")
        self.cache = cache
        self.completed_rounds += 1
        return reports

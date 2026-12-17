"""Server-side aggregation. Each matrix has one flattened layer delta per row."""
from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Policy:
    threshold: float
    risk_limit: float
    intensity_weight: float
    gamma: float
    rank: int
    min_reference: int
    clip_ratio: float
    recover: bool = True
    gate: bool = True
    adaptive: bool = False
    centered: bool = False

    def __post_init__(self):
        if not (0 < self.threshold <= 1 and 0 < self.risk_limit <= 1
                and 0 <= self.intensity_weight <= 1):
            raise ValueError("Invalid score or risk threshold")
        if any(type(n) is not int or n < 1 for n in (self.rank, self.min_reference)):
            raise ValueError("rank and min_reference must be positive integers")
        if not all(0 < n < np.inf for n in (self.gamma, self.clip_ratio)):
            raise ValueError("Invalid exponent or projection bound")


def anomaly_scores(x):
    """Relative outlier heuristic, not a calibrated probability."""
    norms = np.linalg.norm(x, axis=1)
    unit = x / np.maximum(norms[:, None], 1e-12)
    cosine = unit @ unit.T
    cosine[np.ix_(norms == 0, norms == 0)] = 1
    distance = 1 - np.median(cosine, axis=1)
    log_norm = np.log(norms + 1e-12)

    def excess(values, floor, two_sided=False):
        diff = values - np.median(values)
        scale = max(1.4826 * np.median(np.abs(diff)), floor)
        return np.maximum(np.abs(diff) if two_sided else diff, 0) / scale

    z = np.maximum(excess(distance, 0.10), excess(log_norm, 0.25, True))
    return z / (3 + z)


def adaptive_scores(x):
    """Typical peer distance, with a relative floor for very tight cohorts."""
    gram = x @ x.T
    diag = gram.diagonal()
    d = np.sqrt(np.maximum(diag[:, None] + diag[None, :] - 2 * gram, 0))
    np.fill_diagonal(d, np.nan)
    if len(x) < 3:
        return np.zeros(len(x))
    radii = np.nanmedian(d, axis=1)
    median = np.median(radii)
    scale = max(1.4826 * np.median(np.abs(radii - median)), 0.05 * median, 1e-12)
    z = np.maximum(radii - median, 0) / scale
    return z / (z + 3)


def project(reference, suspect, policy):
    """Uncentered top right singular directions via a small client Gram matrix."""
    if policy.centered:
        # Recover only supported deviations around the benign mean. A zero
        # deviation then leaves the aggregate equal to dropping the outlier.
        center = reference.mean(0)
        residual = project(reference - center, suspect - center, replace(policy, centered=False))
        return np.broadcast_to(center, suspect.shape).copy() if residual is None else center + residual
    gram = reference @ reference.T
    values, vectors = np.linalg.eigh(gram.astype(np.float64))
    keep = np.flatnonzero(values > max(values[-1] * 1e-6, 0))[-policy.rank:]
    if not len(keep):
        return None
    basis = ((vectors[:, keep] / np.sqrt(values[keep])).T.astype(reference.dtype)
             @ reference)
    shared = (suspect @ basis.T) @ basis
    bound = policy.clip_ratio * np.median(np.linalg.norm(reference, axis=1))
    if bound <= 0:
        return None
    lengths = np.linalg.norm(shared, axis=1)
    return shared * np.minimum(1, bound / np.maximum(lengths[:, None], 1e-12))


def aggregate_layer(previous, deltas, sizes, policy, scores=None):
    """Return the chosen layer and audit data. Never mutate input arrays."""
    old = np.asarray(previous, dtype=np.float32)
    x = np.asarray(deltas, dtype=np.float32)
    sizes = np.asarray(sizes, dtype=float)
    if (old.ndim != 1 or not old.size or x.ndim != 2 or not len(x)
            or x.shape[1:] != old.shape or sizes.shape != (len(x),)
            or np.any(sizes <= 0) or not all(np.isfinite(a).all() for a in (old, x, sizes))):
        raise ValueError("Expected finite aligned [clients, parameters] deltas and positive sizes")
    detector = adaptive_scores if policy.adaptive else anomaly_scores
    s = np.asarray(detector(x) if scores is None else scores, dtype=float)
    if s.shape != sizes.shape or not np.all((s >= 0) & (s <= 1)):
        raise ValueError("Expected one score in [0,1] per client")
    suspect = s >= policy.threshold
    good = x[~suspect]
    weights = sizes * (1 - s) ** policy.gamma
    if policy.adaptive:
        weights[~suspect] = sizes[~suspect]
    cleaned = x.copy()
    recovered = None
    if suspect.any():
        if policy.recover and len(good) >= policy.min_reference:
            recovered = project(good, x[suspect], policy)
        if recovered is None:
            weights[suspect] = 0
        else:
            cleaned[suspect] = recovered
            negligible = np.linalg.norm(recovered, axis=1) <= (
                1e-6 * np.linalg.norm(x[suspect], axis=1))
            weights[np.flatnonzero(suspect)[negligible]] = 0

    total = weights.sum()
    candidate = old.copy()
    if total > 0:
        weights /= total
        candidate += weights.astype(x.dtype) @ cleaned
    if not np.isfinite(candidate).all():
        raise FloatingPointError("Non-finite candidate layer")

    # Use original, unweighted scores so high-risk clients cannot disappear from risk.
    a = policy.intensity_weight
    risk = float(a * s.mean() + (1 - a) * suspect.mean())
    reason = "update"
    if not total:
        reason = "no_weight"
    elif policy.gate and risk >= policy.risk_limit:
        reason = "high_risk"
    report = dict(scores=s.tolist(), weights=weights.tolist(), risk=risk,
                  flagged=int(suspect.sum()), decision=reason,
                  recovered=int(np.count_nonzero(suspect & (weights > 0))),
                  candidate_norm=float(np.linalg.norm(candidate - old)))
    return (candidate if reason == "update" else old.copy()), report

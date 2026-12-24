"""Score effective low-rank updates and select the reference group."""

import numpy as np


def effective_gram(starts, deltas, shape):
    # d(BA) = dB (A+dA) + B dA. Compute pairwise Frobenius products
    # using only rank-sized contractions, never dense output x input matrices.
    r, width = shape

    def factors(rows):
        x = np.asarray(rows, dtype=np.float64)
        return x[:, : r * width].reshape(-1, r, width), x[:, r * width :].reshape(len(x), -1, r)

    a, b = factors(starts)
    da, db = factors(deltas)
    left = np.concatenate((db, b), axis=2)
    right = np.concatenate((a + da, da), axis=1)
    n = len(a)
    gram = np.empty((n, n))
    for i in range(n):
        for j in range(i + 1):
            gram[i, j] = gram[j, i] = np.sum((left[i].T @ left[j]) * (right[i] @ right[j].T))
    return gram


def anomaly(gram):
    if not np.isfinite(gram).all():
        raise FloatingPointError("Invalid effective updates")
    sq = gram.diagonal().clip(min=0)
    euclidean = np.sqrt((sq[:, None] + sq - 2 * gram).clip(min=0))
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
    return np.divide(x - x.mean(axis=0), std, out=np.zeros_like(x), where=std > 1e-10)


def majority_cluster(z, policy):
    # DBSCAN on RMS distances. Border points belong to the first reachable cluster.
    neighbors = np.mean((z[:, None] - z[None, :]) ** 2, axis=2) <= policy.eps**2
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
        if cluster.sum() > len(z) / 2:
            return cluster
        assigned |= cluster
    return np.zeros(len(z), bool)


def reference_scores(raw, group, z):
    """Use retained clients to rescale the scores of all clients."""
    if not group.any():
        return z
    ref = raw[group]
    std = ref.std(0)
    return (raw - ref.mean(0)) / np.where(std > 1e-10, std, np.maximum(raw.std(0), 1e-10))

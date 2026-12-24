"""Apply one module update in deterministic client order."""

import numpy as np


def aggregate(key, state, starts, updates, sizes, trust, ok, group, policy):
    weights = sizes * trust * ok
    if not ok.any():
        return state, weights, False, {}
    weights /= weights.sum()
    delta = weights @ np.stack([u[key] for u in updates])
    state = (state + delta).astype(np.float32)
    sensitive = (group.sum() - ok.sum()) >= policy.sensitive_fraction * group.sum()
    cache = {}
    if sensitive:
        for i in np.flatnonzero(ok):
            cache[i, key] = starts[i][key] + updates[i][key]
    return state, weights, bool(sensitive), cache

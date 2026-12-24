"""Asymmetric weighting from current-round scores."""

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

    def __post_init__(self):
        if not (
            0 <= self.lambda_min <= self.lambda_max
            and self.z_limit > 0
            and 0 < self.sensitive_fraction <= 1
            and self.eps > 0
            and self.min_samples >= 2
            and 0 <= self.beta <= 1
        ):
            raise ValueError("Invalid dual policy")


def risk_distance(z, beta):
    """Scale only below-reference deviations for weighting and feedback."""
    return np.where(z < 0, -beta * z, z)


def assess(z, group, policy):
    distance = risk_distance(z, policy.beta)
    trust = np.exp(-distance)
    # The hard gate remains symmetric, independently of beta.
    ok = group & (np.abs(z) <= policy.z_limit)
    return distance, ok, 1 - trust, trust

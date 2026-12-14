"""95% bootstrap confidence intervals and McNemar's test on paired solve outcomes."""

from __future__ import annotations

from math import comb

import numpy as np


def bootstrap_ci(
    values, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Returns (mean, low, high)."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def mcnemar(solved_a, solved_b) -> float:
    """Exact two-sided McNemar p-value for paired per-instance solve outcomes."""
    a = np.asarray(solved_a, dtype=bool)
    b = np.asarray(solved_b, dtype=bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)

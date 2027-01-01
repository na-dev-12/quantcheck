"""Standard-library exact binomial / Wilson CI and McNemar significance helpers."""

from __future__ import annotations

import math


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval [lo, hi] for proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pair counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial tail P(X <= k) for X ~ Binomial(n, 0.5) in log-space for stability
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_comb = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_comb + log_half_n)
    return min(1.0, 2.0 * tail)

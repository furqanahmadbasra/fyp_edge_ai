"""Exact confidence intervals for proportions measured on few patients.

With 5 or 10 pneumonia patients a recall such as 4/5 has a very wide interval; reporting it as a single number would
suggest precision that does not exist. The Clopper-Pearson interval is exact (conservative) for a binomial proportion.
"""

from __future__ import annotations

import math


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) interval for successes / trials; (nan, nan) when there are no trials."""
    if trials <= 0:
        return float("nan"), float("nan")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    from scipy.stats import beta

    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    high = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return low, high


def patients_needed(expected: float, half_width: float, alpha: float = 0.05) -> int:
    """Rough number of patients for a normal-approximation interval of +-half_width around `expected` (e.g. recall)."""
    z = {0.05: 1.959964, 0.1: 1.644854, 0.01: 2.575829}.get(alpha)
    if z is None:
        raise ValueError("alpha must be 0.05, 0.1 or 0.01")
    return math.ceil(z * z * expected * (1 - expected) / (half_width * half_width))

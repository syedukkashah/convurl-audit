"""Small, dependency-free statistics: Wilson interval, Cohen's kappa, seeded bootstrap."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float, float]:
    """(proportion, low, high) Wilson score interval; NaNs when n == 0."""
    if n <= 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def percent_agreement(a: Sequence, b: Sequence) -> float:
    if len(a) == 0:
        return math.nan
    return float(np.mean([x == y for x, y in zip(a, b)]))


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Unweighted Cohen's kappa. NaN when undefined (no pairs, or p_e == 1: both raters constant)."""
    n = len(a)
    if n == 0 or n != len(b):
        return math.nan
    cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in cats)
    if math.isclose(pe, 1.0):
        return math.nan
    return (po - pe) / (1 - pe)


def bootstrap_ci(a: Sequence, b: Sequence, fn, seed: int, n_boot: int = 2000,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of fn(a*, b*) over paired resamples; NaN-valued resamples are ignored."""
    n = len(a)
    if n < 2:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(list(a[idx]), list(b[idx]))
        if not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return (math.nan, math.nan)
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def bootstrap_mean_ci(values: Sequence[float], weights: Sequence[float], seed: int,
                      n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float, float]:
    """Weighted (Hajek) mean with a percentile bootstrap CI over items."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    if len(v) == 0 or w.sum() <= 0:
        return (math.nan, math.nan, math.nan)
    est = float((v * w).sum() / w.sum())
    if len(v) < 2:
        return (est, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(v), len(v))
        if w[idx].sum() > 0:
            vals.append((v[idx] * w[idx]).sum() / w[idx].sum())
    return (est, float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))

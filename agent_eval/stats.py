"""Bootstrap confidence intervals, resampling over tasks.

Tasks are the unit of resampling: they are what we sampled from the space of
possible user requests. Repeated trials of one task are not independent
evidence, so they are averaged into one per-task score first.

The reported estimate is always the *observed* mean on the real data. The
bootstrap only supplies the interval (percentile method).
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int


def _percentile_interval(stats: list[float], level: float) -> tuple[float, float]:
    stats = sorted(stats)
    tail = (1 - level) / 2
    lo = stats[int(tail * len(stats))]
    hi = stats[min(len(stats) - 1, int((1 - tail) * len(stats)))]
    return lo, hi


def bootstrap_mean(values: list[float], *, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> Interval:
    if not values:
        raise ValueError("no values to bootstrap")
    rng, n = random.Random(seed), len(values)
    means = [sum(rng.choices(values, k=n)) / n for _ in range(n_boot)]
    lo, hi = _percentile_interval(means, level)
    return Interval(sum(values) / n, lo, hi, n)


def paired_bootstrap_diff(candidate: list[float], baseline: list[float], *, n_boot: int = 10_000,
                          seed: int = 0, level: float = 0.95) -> Interval:
    """CI for mean(candidate - baseline), resampling *pairs* so per-task difficulty cancels out."""
    if len(candidate) != len(baseline):
        raise ValueError("paired samples must have equal length")
    return bootstrap_mean([c - b for c, b in zip(candidate, baseline)], n_boot=n_boot, seed=seed, level=level)


def verdict(diff: Interval) -> str:
    """Plain-language reading of a paired difference."""
    if diff.low == diff.high == 0:
        return "identical on every task"
    if diff.low <= 0 <= diff.high:
        return "not distinguishable"
    return "candidate better" if diff.low > 0 else "candidate worse"

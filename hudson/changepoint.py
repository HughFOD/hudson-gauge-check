"""When did the offset start and stop, how big was it, and how sure are we?

Model: the daily gap (Green Island minus the two upstream gauges) has a
baseline level, plus a step that switches on at day `a` and off at day `b`:

    gap(t) = baseline + step * [a <= t < b] + noise

The two change points are found by least squares over every possible pair
(an "epidemic" change-point model: on, then off). This replaces the earlier
rule of thumb (months above 1,000 cfs) with a fitted model.

Uncertainty comes from a moving-block bootstrap: the fitted model's residuals
are resampled in 4-week blocks (so storms and dry spells keep their real
day-to-day persistence), added back to the fitted step, and the change points
are refitted. Repeating this gives 95% ranges for the start, end and size.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

MIN_SEGMENT_DAYS = 30


def _best_pair(x: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray, min_len: int):
    """Indices (a, b) maximising the between-segment sum of squares; b is exclusive."""
    n = len(x)
    S = np.concatenate([[0.0], np.cumsum(x)])
    A, B = np.meshgrid(a_idx, b_idx, indexing="ij")
    n_in = B - A
    ok = (n_in >= min_len) & (n - n_in >= min_len)
    n_in = np.where(ok, n_in, 1)
    sum_in = S[B] - S[A]
    mean_in = sum_in / n_in
    mean_out = (S[-1] - sum_in) / np.maximum(n - n_in, 1)
    gain = np.where(ok, n_in * (n - n_in) / n * (mean_in - mean_out) ** 2, -np.inf)
    i, j = np.unravel_index(np.argmax(gain), gain.shape)
    a, b = int(A[i, j]), int(B[i, j])
    inside = np.zeros(n, bool)
    inside[a:b] = True
    return a, b, float(x[inside].mean() - x[~inside].mean()), float(x[~inside].mean())


def _block_resample(r: np.ndarray, block: int, rng) -> np.ndarray:
    n = len(r)
    starts = rng.integers(0, n, size=n // block + 1)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
    return r[idx]


def fit(daily: pl.DataFrame, n_boot: int = 1000, block: int = 28, window: int = 150,
        seed: int = 0, min_len: int = MIN_SEGMENT_DAYS) -> dict:
    """daily: columns date, gap_cfs (one row per day with enough good data)."""
    d = daily.select("date", "gap_cfs").drop_nulls().sort("date")
    dates = d["date"].to_list()
    raw = d["gap_cfs"].to_numpy().astype(float)
    lo, hi = np.percentile(raw, [1, 99])
    x = np.clip(raw, lo, hi)              # a handful of storm days shouldn't move the change points
    n = len(x)
    idx = np.arange(n + 1)

    a, b, step, base = _best_pair(x, idx[:-1], idx, min_len)
    fitted = np.where((idx[:-1] >= a) & (idx[:-1] < b), base + step, base)
    resid = x - fitted

    # bootstrap: search near the fitted points (a full search per replicate is unnecessary)
    rng = np.random.default_rng(seed)
    a_rng = np.arange(max(0, a - window), min(n, a + window))
    b_rng = np.arange(max(1, b - window), min(n + 1, b + window))
    boots = []
    for _ in range(n_boot):
        xb = fitted + _block_resample(resid, block, rng)
        boots.append(_best_pair(xb, a_rng, b_rng, min_len))
    B = np.array(boots, dtype=float)

    def day(i):
        i = int(np.clip(round(i), 0, n - 1))
        return dates[i]

    def end_day(i):  # b is exclusive: the offset's last day is b - 1
        return day(i - 1)

    lo_a, hi_a = np.percentile(B[:, 0], [2.5, 97.5])
    lo_b, hi_b = np.percentile(B[:, 1], [2.5, 97.5])
    s_lo, s_hi = np.percentile(B[:, 2], [2.5, 97.5])
    b_lo, b_hi = np.percentile(B[:, 3], [2.5, 97.5])
    inside = (idx[:-1] >= a) & (idx[:-1] < b)
    return {
        "start": day(a), "start_lo": day(lo_a), "start_hi": day(hi_a),
        "end": end_day(b), "end_lo": end_day(lo_b), "end_hi": end_day(hi_b),
        "step_cfs": step, "step_lo": float(s_lo), "step_hi": float(s_hi),
        "baseline_cfs": base, "baseline_lo": float(b_lo), "baseline_hi": float(b_hi),
        "median_inside_cfs": float(np.median(raw[inside])), "median_outside_cfs": float(np.median(raw[~inside])),
        "days_inside": int(inside.sum()), "days_total": n,
        "share_variance_explained": float(1 - np.var(resid) / np.var(x)),
        "n_boot": n_boot, "block_days": block,
    }


def synthetic(n_days: int = 1400, start: date = date(2022, 1, 1), on: int = 330, off: int = 665,
              step: float = 2500, base: float = 100, sd: float = 1200, seed: int = 1) -> pl.DataFrame:
    """A test series with a known step, autocorrelated noise and a few storm spikes."""
    rng = np.random.default_rng(seed)
    e = np.zeros(n_days)
    for i in range(1, n_days):
        e[i] = 0.8 * e[i - 1] + rng.normal(0, sd * 0.6)
    spikes = rng.random(n_days) < 0.02
    e[spikes] += rng.normal(0, 8000, spikes.sum())
    t = np.arange(n_days)
    gap = base + step * ((t >= on) & (t < off)) + e
    return pl.DataFrame({"date": [start + timedelta(days=int(i)) for i in t], "gap_cfs": gap})

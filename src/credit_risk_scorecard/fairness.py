"""A basic group check: does the decision treat groups differently at the threshold?

For each group, at a fixed threshold on the model score:
  approval_rate   share of applicants approved
  tpr             share of actual defaulters the model flags (true positive rate)
  fpr             share of non-defaulters the model flags, i.e. good customers declined
  observed_rate   actual default rate in the group
  mean_pd         mean calibrated PD in the group (compare with observed_rate)

What this shows: whether approval and error rates differ by group on this data.
What it does not show: why. A gap can come from a real difference in default rates,
from proxies for the group in other features, or from the group column itself, which
is a model input here. It is not a legal assessment and says nothing about groups that
are not in the data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def age_band(days_birth: pd.Series) -> pd.Series:
    years = -days_birth / 365.25  # the youngest applicant in the data is 20
    return pd.cut(
        years, bins=[0, 30, 45, 60, 200], right=False, labels=["20-29", "30-44", "45-59", "60+"]
    ).astype(str)


def group_table(
    groups: ArrayLike,
    y_true: ArrayLike,
    raw_score: ArrayLike,
    calibrated_pd: ArrayLike,
    threshold: float,
    min_n: int = 100,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "group": np.asarray(groups),
            "y": np.asarray(y_true, dtype=int),
            "flag": (np.asarray(raw_score) >= threshold).astype(int),
            "pd": np.asarray(calibrated_pd, dtype=float),
        }
    )
    rows = []
    for g, d in df.groupby("group"):
        if len(d) < min_n:
            continue
        pos, neg = d[d.y == 1], d[d.y == 0]
        rows.append(
            {
                "group": g,
                "n": len(d),
                "observed_rate": d.y.mean(),
                "mean_pd": d.pd.mean(),
                "approval_rate": 1 - d.flag.mean(),
                "tpr": pos.flag.mean() if len(pos) else np.nan,
                "fpr": neg.flag.mean() if len(neg) else np.nan,
            }
        )
    return pd.DataFrame(rows)


GROUP_METRICS = ("observed_rate", "mean_pd", "approval_rate", "tpr", "fpr")


def _group_stats(
    codes: np.ndarray, n_groups: int, w: np.ndarray, cols: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Per-group metrics from row weights `w`: 1 for every row, or the number of times
    a bootstrap draw picked the row. Same definitions as group_table."""
    s = {k: np.bincount(codes, weights=w * v, minlength=n_groups) for k, v in cols.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "n": s["one"],
            "observed_rate": s["y"] / s["one"],
            "mean_pd": s["pd"] / s["one"],
            "approval_rate": 1 - s["flag"] / s["one"],
            "tpr": s["flag_y"] / s["y"],
            "fpr": s["flag_ny"] / s["ny"],
        }


def group_table_ci(
    groups: ArrayLike,
    y_true: ArrayLike,
    raw_score: ArrayLike,
    calibrated_pd: ArrayLike,
    threshold: float,
    gaps: Sequence[tuple[str, str]] = (),
    n_boot: int = 1000,
    seed: int = 42,
    min_n: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """group_table with 95% bootstrap intervals, plus intervals on the gaps between groups.

    Rows are resampled with replacement, as in evaluate.bootstrap_ci, and the threshold
    stays fixed (it was set on the calibration split). Returns (table, gap_table).
    `table` has the group_table columns plus `<metric>_lo` and `<metric>_hi`.
    `gap_table` has one row per pair (a, b) in `gaps` and per metric: value is
    metric(a) minus metric(b), with its own interval. Groups under `min_n` rows are left
    out, as in group_table. A group with no defaulters (or none without) has a NaN rate.
    """
    g = np.asarray(groups)
    y = np.asarray(y_true, dtype=float)
    flag = (np.asarray(raw_score) >= threshold).astype(float)
    cols = {
        "one": np.ones(len(y)),
        "y": y,
        "ny": 1 - y,
        "flag": flag,
        "flag_y": flag * y,
        "flag_ny": flag * (1 - y),
        "pd": np.asarray(calibrated_pd, dtype=float),
    }
    labels, codes = np.unique(g, return_inverse=True)
    codes = np.asarray(codes).ravel()
    point = _group_stats(codes, len(labels), np.ones(len(y)), cols)
    keep = point["n"] >= min_n
    rng = np.random.default_rng(seed)
    draws = {m: np.empty((n_boot, len(labels))) for m in GROUP_METRICS}
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
        s = _group_stats(codes, len(labels), w, cols)
        for m in GROUP_METRICS:
            draws[m][i] = s[m]

    def interval(d: np.ndarray) -> tuple[float, float]:
        if np.isnan(d).all():
            return float("nan"), float("nan")
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        return float(lo), float(hi)

    rows = []
    for j in np.flatnonzero(keep):
        row: dict[str, Any] = {"group": labels[j], "n": int(point["n"][j])}
        for m in GROUP_METRICS:
            row[m] = float(point[m][j])
            row[f"{m}_lo"], row[f"{m}_hi"] = interval(draws[m][:, j])
        rows.append(row)
    index = {str(lab): j for j, lab in enumerate(labels)}
    gap_rows = []
    for a, b in gaps:
        for m in GROUP_METRICS:
            d = draws[m][:, index[a]] - draws[m][:, index[b]]
            lo, hi = interval(d)
            gap_rows.append(
                {
                    "a": a,
                    "b": b,
                    "metric": m,
                    "value": float(point[m][index[a]] - point[m][index[b]]),
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(gap_rows)

"""Stability checks: PSI of the score and CSI of the inputs, train part against test part.

PSI (population stability index) compares two shares across the same bins:
    sum over bins of (new share - reference share) * ln(new share / reference share).
CSI is the same number for one input feature. Common reading: under 0.10 is stable,
0.10 to 0.25 is a moderate shift, above 0.25 is a large shift.

Home Credit has no application dates. Both parts here are random draws from one table, so
this is a split-to-split check: it shows the code works and the two parts match. It is
not an out-of-time test and says nothing about drift after launch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .woe_scorecard import psi, score_psi

__all__ = ["ACT", "WATCH", "csi", "csi_table", "psi", "score_psi", "status"]

WATCH = 0.10
ACT = 0.25


def status(value: float) -> str:
    """The monitoring reading of a PSI or CSI value."""
    if value >= ACT:
        return "large shift"
    if value >= WATCH:
        return "moderate shift"
    return "stable"


def csi(ref: np.ndarray, new: np.ndarray, n_bins: int = 10) -> float:
    """PSI of one input. Bins are reference quantiles, and missing values get a bin."""
    ref = np.asarray(ref, dtype=float)
    new = np.asarray(new, dtype=float)
    r, n = ref[~np.isnan(ref)], new[~np.isnan(new)]
    cuts = (
        np.unique(np.quantile(r, np.linspace(0, 1, n_bins + 1)[1:-1])) if len(r) else np.array([])
    )
    a = np.append(
        np.bincount(np.searchsorted(cuts, r, side="right"), minlength=len(cuts) + 1),
        np.isnan(ref).sum(),
    )
    b = np.append(
        np.bincount(np.searchsorted(cuts, n, side="right"), minlength=len(cuts) + 1),
        np.isnan(new).sum(),
    )
    return psi(a / a.sum(), b / b.sum())


def csi_table(
    ref: np.ndarray, new: np.ndarray, names: Sequence[str], columns: Sequence[int]
) -> list[dict[str, Any]]:
    """CSI for the given columns of two matrices."""
    rows = []
    for j in columns:
        v = csi(ref[:, j], new[:, j])
        rows.append({"feature": names[j], "csi": v, "status": status(v)})
    return rows

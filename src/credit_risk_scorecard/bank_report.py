"""Bank-style tables from saved scores: cutoffs, score bands and group fairness.

Everything here is a pure function of arrays, so the same code runs on the champion
and on the scorecard. bank_run.py feeds them the saved test scores.

  cutoff_table   decline rate 5% to 40%: approval rate, recall, default rate among the
                 approved, and expected loss on the approved book (LGD from expected_loss.py)
  score_bands    scorecard points cut into bands whose default rate falls as points rise
  adverse_impact approval and default rates by group, and each group's approval rate as a
                 share of the best-treated group's (the adverse impact ratio)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .expected_loss import expected_loss_table
from .fairness import age_band

RATES = tuple(round(r, 2) for r in np.arange(0.05, 0.4001, 0.05))
FOUR_FIFTHS = 0.8


def cutoff_table(
    y: np.ndarray,
    ead: np.ndarray,
    risk_te: np.ndarray,
    risk_cal: np.ndarray,
    pd_te: np.ndarray,
    rates: Sequence[float] = RATES,
) -> pd.DataFrame:
    """One row per decline rate. A higher risk value means a riskier applicant.

    The cutoff for each rate is the quantile of the calibration-part risk values
    (`risk_cal`), as in model.py, and is applied to the test part.
    """
    y = np.asarray(y, dtype=float)
    rows = []
    for rate in rates:
        thr = float(np.quantile(risk_cal, 1 - rate))
        declined = np.asarray(risk_te) >= thr
        approved = ~declined
        el = expected_loss_table(y, ead, risk_te, pd_te, thr)
        rows.append(
            {
                "decline_rate": rate,
                "cutoff": thr,
                "approval_rate": float(approved.mean()),
                "recall": float(y[declined].sum() / y.sum()),
                "default_rate_approved": float(y[approved].mean()),
                "expected_loss": el["el_calibrated_pd"],
                "loss_implied_by_outcomes": el["loss_implied_by_outcomes"],
                "approved_exposure": el["approved_exposure"],
            }
        )
    return pd.DataFrame(rows)


def _is_falling(rates: np.ndarray) -> bool:
    return bool(np.all(np.diff(rates) < 0))


def score_bands(
    points_tr: np.ndarray,
    y_tr: np.ndarray,
    points_te: np.ndarray,
    y_te: np.ndarray,
    max_bands: int = 10,
) -> pd.DataFrame:
    """Bands cut at train-score quantiles. More points means lower risk.

    Starts at `max_bands` equal-size bands and merges to fewer until the default rate
    falls from each band to the next on both the train and the test part. The cuts use
    only the train scores. A band count of 2 or more is always returned.
    """
    if max_bands < 2:
        raise ValueError("max_bands must be at least 2")
    y_tr = np.asarray(y_tr, dtype=float)
    y_te = np.asarray(y_te, dtype=float)
    for n_bands in range(max_bands, 1, -1):
        cuts = np.unique(np.quantile(points_tr, np.linspace(0, 1, n_bands + 1)[1:-1]))
        b_tr = np.searchsorted(cuts, points_tr, side="right")
        b_te = np.searchsorted(cuts, points_te, side="right")
        k = len(cuts) + 1
        n_tr, n_te = np.bincount(b_tr, minlength=k), np.bincount(b_te, minlength=k)
        if n_tr.min() == 0 or n_te.min() == 0:
            continue
        r_tr = np.bincount(b_tr, weights=y_tr, minlength=k) / n_tr
        r_te = np.bincount(b_te, weights=y_te, minlength=k) / n_te
        if (_is_falling(r_tr) and _is_falling(r_te)) or n_bands == 2:
            lows = np.concatenate([[np.min(points_tr)], cuts])
            highs = np.concatenate([cuts, [np.max(points_tr)]])
            return pd.DataFrame(
                {
                    "band": np.arange(1, k + 1),
                    "points_from": lows,
                    "points_to": highs,
                    "applicants_test": n_te,
                    "default_rate_test": r_te,
                    "applicants_train": n_tr,
                    "default_rate_train": r_tr,
                }
            )
    raise ValueError("the scores have too few distinct values for 2 bands")


def adverse_impact(
    groups: np.ndarray,
    y: np.ndarray,
    declined: np.ndarray,
    min_n: int = 100,
) -> pd.DataFrame:
    """Approval and default rates by group, with the adverse impact ratio.

    approval_rate: share of the group approved. default_rate: share of the whole group
    with the bad outcome. default_rate_approved: the same among approved applicants only.
    The ratio is the group's approval rate over the highest approval rate of any group.
    Below 0.8 is the usual flag (the "four-fifths" rule of thumb).
    """
    df = pd.DataFrame(
        {"group": np.asarray(groups), "y": np.asarray(y, dtype=float),
         "declined": np.asarray(declined, dtype=bool)}
    )  # fmt: skip
    rows = []
    for g, d in df.groupby("group"):
        if len(d) < min_n:
            continue
        approved = d[~d.declined]
        rows.append(
            {
                "group": g,
                "n": len(d),
                "approval_rate": 1 - float(d.declined.mean()),
                "default_rate": float(d.y.mean()),
                "default_rate_approved": float(approved.y.mean()) if len(approved) else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    best = out["approval_rate"].max()
    out["adverse_impact_ratio"] = out["approval_rate"] / best
    out["below_four_fifths"] = out["adverse_impact_ratio"] < FOUR_FIFTHS
    return out


def fairness_at_cutoff(
    gender: np.ndarray, days_birth: np.ndarray, y: np.ndarray, declined: np.ndarray
) -> dict[str, pd.DataFrame]:
    """adverse_impact by gender (F and M only) and by the four age bands of fairness.py."""
    g = np.asarray(gender)
    keep = np.isin(g, ["F", "M"])
    bands = age_band(pd.Series(days_birth)).to_numpy()
    return {
        "gender": adverse_impact(g[keep], np.asarray(y)[keep], np.asarray(declined)[keep]),
        "age_band": adverse_impact(bands, y, declined),
    }

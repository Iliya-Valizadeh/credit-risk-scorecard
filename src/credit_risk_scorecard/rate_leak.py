"""How much does the current loan's price add, and is the final model calibrated?

A lender may set the interest rate after judging the person. The rate is not in the data, but
the loan amount and the monthly payment together give it away. This check refits the single
LightGBM with the locked settings and without any column that holds the current loan's
monthly payment, length or rate. Columns about past loans stay, since a lender knows those.

It was added after the final model had been scored, so it is a check, not a new choice.
The refit runs on Kaggle: `python cloud/send.py refit --models lgbm --without-rate`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from sklearn.metrics import roc_auc_score

from . import evaluate as E
from .config import DATA_DIR, ROOT

APPLICATION_COLUMNS = (
    "num__AMT_ANNUITY",
    "num__ANNUITY_INCOME_RATIO",
    "num__ANNUITY_CREDIT_RATIO",
    "AF_ANNUITY_TO_INCOME",
    "AF_ANNUITY_TO_CREDIT",
    "AF_LOAN_TERM_MONTHS",
    "AF_GOODS_TO_ANNUITY",
    "AF_ANNUITY_PER_PERSON",
    "AF_EXT2_X_TERM",
    "AF_EXT3_X_TERM",
)
PAST_LOANS_ONLY = ("rate_past_mean", "rate_past_max", "rate_past_last")
N_BINS = 10


def shows_current_rate(column: str) -> bool:
    """True if a column holds the current loan's payment, length or rate."""
    if column in APPLICATION_COLUMNS:
        return True
    return column.startswith("rate_") and column not in PAST_LOANS_ONLY


def without_rate(columns: list[str]) -> list[str]:
    return [c for c in columns if not shows_current_rate(c)]


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> list[dict[str, Any]]:
    """Mean predicted risk and real default rate in groups of equal size."""
    groups = np.array_split(np.argsort(p, kind="mergesort"), n_bins)
    return [
        {"n": len(g), "predicted": float(p[g].mean()), "observed": float(y[g].mean())}
        for g in groups
    ]


def main() -> None:
    folder = DATA_DIR / "features"
    path = (folder / "full_scores_test.parquet").as_posix()
    with duckdb.connect() as con:
        rows = con.execute(f"SELECT SK_ID_CURR, TARGET, full_pd FROM '{path}'").fetchnumpy()
    ids, y = np.asarray(rows["SK_ID_CURR"]), np.asarray(rows["TARGET"], dtype=int)
    p = np.asarray(rows["full_pd"], dtype=float)
    base = float(y.mean())
    out: dict[str, Any] = {
        "calibration": {
            "brier": E.brier(y, p),
            "brier_same_guess_for_all": base * (1 - base),
            "ece": E.ece(y, p),
            "bins": calibration_bins(y, p),
        }
    }
    E.plot_calibration(
        y, {"Final model": p}, path=ROOT / "reports" / "figures" / "final_calibration.png"
    )
    new = folder / "no_rate_scores.npz"
    if new.exists():
        out["without_rate"] = compare(ids, y, folder / "full_refit_scores.npz", new)
        protocol = json.loads((ROOT / "reports" / "full_protocol.json").read_text(encoding="utf-8"))
        columns = protocol["features"]["selected_features"]
        out["without_rate"]["columns_removed"] = len(columns) - len(without_rate(columns))
    text = json.dumps(out, indent=2) + "\n"
    (ROOT / "reports" / "rate_leak.json").write_text(text, encoding="utf-8")
    print(text)


def compare(ids: np.ndarray, y: np.ndarray, full: Path, new: Path) -> dict[str, Any]:
    """Test ROC-AUC with and without the columns, on the same people."""
    scores = {}
    for name, path in (("with_rate", full), ("without_rate", new)):
        z = np.load(path)
        at = {int(i): k for k, i in enumerate(z["id_test"])}
        scores[name] = np.asarray(z["test_lgbm"], dtype=float)[[at[int(i)] for i in ids]]
    ci = E.bootstrap_ci(y, scores, n_boot=300, seed=42, diff=("with_rate", "without_rate"))
    auc = {k: float(roc_auc_score(y, v)) for k, v in scores.items()}
    return {
        "roc_auc": auc,
        "ci": ci,
        "drop": auc["with_rate"] - auc["without_rate"],
    }


if __name__ == "__main__":
    main()

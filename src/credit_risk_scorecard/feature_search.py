"""Rate every group of columns with the quick check and compare it with the full runs.

    python -m credit_risk_scorecard.feature_search            # about 5 minutes
    python -m credit_risk_scorecard.feature_search --strict   # also the slow strict checks

Reads the train part only and writes reports/feature_search.json. The full runs come from
the ablation checkpoint, where each group was added and all five folds were trained again.
"""

from __future__ import annotations

import gc
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import ablation_v2 as A
from . import extra_columns as E
from . import features_full as FF
from . import loan_level as L
from . import model as M
from . import quick_check as Q
from .config import DATA_DIR
from .new_families import train_folds

REPORT_NAME = "feature_search.json"
CHECKPOINT_NAME = "full_ablation_checkpoint.json"
BASE_ARM = "app_native_unweighted"


def row(r: Q.GroupCheck) -> dict[str, Any]:
    return {
        "group": r.name,
        "n_columns": r.n_columns,
        "gain": round(r.gain, 5),
        "fold_gain": [round(g, 5) for g in r.fold_gain],
        "shuffled_gain": round(r.shuffled_gain, 5),
        "verdict": r.verdict,
        "seconds": r.seconds,
    }


def full_gains(checkpoint: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Gain and training time of each group when everything is trained again."""
    out, before = {}, checkpoint[BASE_ARM]["cv_roc_auc_mean"]
    for name, arm in checkpoint.items():
        if name.startswith("+ "):
            now = arm["cv_roc_auc_mean"]
            out[name[2:]] = {"gain": round(now - before, 5), "seconds": arm["fit_seconds"]}
            before = now
    return out


def compare(quick: list[dict[str, Any]], full: dict[str, dict[str, float]]) -> dict[str, Any]:
    """How well the quick check copies the full runs, and how much time it saves."""
    both = [r for r in quick if r["group"] in full]
    a = np.array([r["gain"] for r in both])
    b = np.array([full[r["group"]]["gain"] for r in both])
    fast = sum(r["seconds"] for r in both)
    slow = sum(full[r["group"]]["seconds"] for r in both)
    return {
        "groups": len(both),
        "correlation": round(float(np.corrcoef(a, b)[0, 1]), 3),
        "same_order": bool(np.array_equal(np.argsort(a), np.argsort(b))),
        "quick_seconds": round(fast, 1),
        "full_seconds": round(slow, 1),
        "times_faster": round(slow / fast, 1),
        "full": full,
    }


def strict_cohorts(
    apps: pd.DataFrame, y: np.ndarray, fold: np.ndarray, start: np.ndarray
) -> tuple[Q.GroupCheck, Q.GroupCheck]:
    """Cohort history looks good in the normal check. The strict one shows how much is real."""
    keys = E.cohort_keys(apps)
    normal = Q.check_group("cohort history", E.cohort_train(keys, y, fold), y, fold, start)

    def build(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mine = keys.iloc[tr].reset_index(drop=True)
        return E.cohort_train(mine, y[tr], fold[tr]), E.cohort_new(mine, y[tr], keys.iloc[va])

    return normal, Q.check_outcome_group("cohort history, strict", build, y, fold, start)


def strict_loans(
    source: str,
    ids: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    start: np.ndarray,
    data_dir: Path,
) -> Q.GroupCheck:
    """Past-loan scores rebuilt for every fold without that fold's outcomes."""
    loans = L.build_loans(source, data_dir)
    loans = loans[loans[FF.ID_COL].isin(ids)].reset_index(drop=True)

    def build(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = L.score_loans(loans, ids[tr], y[tr], fold[tr])
        table = L.summarise_scores(loans, scores, source)
        a, b = (FF.attach(pd.Series(ids[r]), table).to_numpy(np.float32) for r in (tr, va))
        return a, b

    return Q.check_outcome_group(f"loan_{source}, strict", build, y, fold, start)


def run(
    data_dir: Path = DATA_DIR,
    out_dir: Path = FF.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    strict: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    applications = pd.read_csv(data_dir / "application_train.csv")
    ids, y, fold = train_folds(applications)
    X_tr, _ = A.load_train_part(data_dir)
    _, [app] = FF.encode_application_native(X_tr)
    start = Q.base_scores(app, y, fold)
    base_auc = float(Q.fold_auc(y, start, fold).mean())
    log(f"application columns only: {base_auc:.5f}")
    rows: list[dict[str, Any]] = []

    def note(r: Q.GroupCheck, keep: bool = True) -> None:
        nonlocal start
        rows.append(row(r))
        log(f"{r.name}: {r.gain:+.5f} (shuffled {r.shuffled_gain:+.5f}) {r.verdict}")
        if keep and r.verdict == "adds signal":
            start = r.scores

    def table(name: str) -> np.ndarray:
        attached = FF.attach(X_tr[FF.ID_COL], FF.read_family(name, out_dir))
        return np.asarray(attached, dtype=np.float32)

    for name in FF.ALL_FAMILIES:
        note(Q.check_group(name, table(name), y, fold, start))
        gc.collect()
    history = start
    for source in L.SOURCES:
        if strict:
            note(strict_loans(source, ids, y, fold, history, data_dir), keep=False)
        note(Q.check_group(f"loan_{source}", table(f"loan_{source}"), y, fold, start))
    for name in ("rates", "surprise"):
        note(Q.check_group(name, table(name), y, fold, start))
    apps = applications.set_index(FF.ID_COL).loc[ids].reset_index()
    for r in strict_cohorts(apps, y, fold, start):
        note(r, keep=False)
    checkpoint = json.loads((out_dir / CHECKPOINT_NAME).read_text(encoding="utf-8"))
    report = {
        "train_rows": int(len(y)),
        "base_cv_roc_auc": round(base_auc, 5),
        "checks": rows,
        "against_full_runs": compare(rows, full_gains(checkpoint)),
        "note": "Practice folds of the train part. The test part is not read.",
    }
    reports.mkdir(exist_ok=True)
    (reports / REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":  # pragma: no cover
    run(strict="--strict" in sys.argv)

"""The search report: right arithmetic against the full runs, and a full small run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import feature_search as S
from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import loan_level as L
from credit_risk_scorecard import quick_check as Q
from credit_risk_scorecard.new_families import NEW_FAMILIES

CHECKPOINT = {
    S.BASE_ARM: {"cv_roc_auc_mean": 0.70, "fit_seconds": 9.0},
    "+ app_ratios": {"cv_roc_auc_mean": 0.71, "fit_seconds": 100.0},
    "+ bureau_full": {"cv_roc_auc_mean": 0.74, "fit_seconds": 300.0},
}


def test_comparison_with_the_full_runs() -> None:
    full = S.full_gains(CHECKPOINT)
    assert full["app_ratios"]["gain"] == pytest.approx(0.01)
    assert full["bureau_full"]["gain"] == pytest.approx(0.03)
    quick = [
        {"group": "app_ratios", "gain": 0.012, "seconds": 2.0},
        {"group": "bureau_full", "gain": 0.028, "seconds": 6.0},
        {"group": "rates", "gain": 0.001, "seconds": 5.0},
    ]
    out = S.compare(quick, full)
    assert out["groups"] == 2 and out["same_order"] and out["times_faster"] == 50.0


def test_small_run_writes_a_report_with_strict_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = full_synthetic_tables()
    apps = tables["application_train.csv"]
    apps["NAME_CONTRACT_TYPE"] = "Cash loans"
    for name in ("ORGANIZATION_TYPE", "OCCUPATION_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE"):
        if name not in apps:
            apps[name] = "x"
    for name, df in tables.items():
        df.to_csv(tmp_path / name, index=False)
    rng = np.random.default_rng(0)
    for fam in (*FF.ALL_FAMILIES, *NEW_FAMILIES):
        t = pd.DataFrame({FF.ID_COL: apps[FF.ID_COL], f"{fam}_x": rng.normal(size=len(apps))})
        V.write_table(t, FF.family_path(fam, tmp_path))
    (tmp_path / S.CHECKPOINT_NAME).write_text(json.dumps(CHECKPOINT), encoding="utf-8")
    quick = {"min_child_samples": 2, "min_data_in_bin": 1, "num_threads": 1}
    monkeypatch.setattr(L, "LOAN_PARAMS", {**L.LOAN_PARAMS, **quick})
    monkeypatch.setattr(Q, "QUICK_PARAMS", {**Q.QUICK_PARAMS, **quick})
    lines: list[str] = []
    out = S.run(tmp_path, tmp_path, tmp_path / "reports", strict=True, log=lines.append)
    names = [r["group"] for r in out["checks"]]
    assert "loan_prev, strict" in names and "cohort history, strict" in names
    assert json.loads((tmp_path / "reports" / S.REPORT_NAME).read_text(encoding="utf-8")) == out
    assert out["against_full_runs"]["groups"] == 2 and len(lines) == len(names) + 1

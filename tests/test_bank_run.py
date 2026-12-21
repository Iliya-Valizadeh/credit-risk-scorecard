from __future__ import annotations

import numpy as np
import pandas as pd

from credit_risk_scorecard import bank_run as R
from credit_risk_scorecard import model as M
from credit_risk_scorecard import woe_scorecard as W


def test_build_tables_and_fairness_long() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    risk = rng.uniform(size=n)
    y = (rng.uniform(size=n) < 0.03 + 0.3 * risk**2).astype(float)
    gender = rng.choice(["F", "M"], n)
    days = -rng.uniform(20, 70, n) * 365.25
    cal = rng.uniform(size=2000)
    t = R.build_tables(
        y, np.full(n, 1e3), gender, days, {"a": (risk, cal, risk), "b": (-risk, -cal, risk)}
    )
    assert set(t["cutoff"]) == {"a", "b"} and len(t["cutoff"]["a"]) == 8
    assert t["cutoff"]["a"]["recall"].iloc[3] > t["cutoff"]["b"]["recall"].iloc[3]
    long = R.fairness_long(t["fairness"])
    assert set(long["model"]) == {"a", "b"} and set(long["dimension"]) == {"gender", "age_band"}
    assert "adverse_impact_ratio" in long.columns


def test_scorecard_reasons_and_summary(applicants: pd.DataFrame) -> None:
    (X_tr, y_tr), _, (X_te, y_te) = M.split(applicants)
    sc = W.WoEScorecard().fit(X_tr, y_tr)
    p = sc.predict_pd(X_te)
    declined = p >= np.quantile(p, 0.8)
    f = R.scorecard_reason_frame(sc, X_te, np.arange(len(X_te)), p, declined)
    assert len(f) == declined.sum()
    assert f["reason_1"].str.contains("lost").all()
    s = R.scorecard_summary(y_te.to_numpy(), p, p, p, 20)
    assert s["roc_auc"]["scorecard"] == s["roc_auc"]["champion"]
    assert s["gap_champion_minus_scorecard"]["diff"] == 0
    assert s["scaling"] == {"pdo": 20.0, "base_points": 600.0, "base_odds_good_to_bad": 50.0}


def test_records_are_plain_rounded_rows() -> None:
    r = R.records(pd.DataFrame({"a": [1.23456789, 2.0], "g": ["x", "y"]}), 3)
    assert r == [{"a": 1.235, "g": "x"}, {"a": 2.0, "g": "y"}]

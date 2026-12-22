"""The hidden rate must match the loan formula and never read an outcome."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import implied_rate as R
from credit_risk_scorecard.features_full import ID_COL


def payment(credit: float, rate: float, months: float) -> float:
    return float(credit * rate / (1 - (1 + rate) ** -months))


def past_loans(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = rng.choice([12.0, 24.0, 48.0], n)
    credit = rng.uniform(50_000, 500_000, n)
    rate = rng.uniform(0.01, 0.03, n)
    return pd.DataFrame(
        {
            ID_COL: rng.integers(0, 300, n),
            "NAME_CONTRACT_TYPE": "Cash loans",
            "NAME_CONTRACT_STATUS": rng.choice(["Approved", "Refused"], n, p=[0.8, 0.2]),
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": credit * rate / (1 - (1 + rate) ** -months),
            "AMT_GOODS_PRICE": credit,
            "CNT_PAYMENT": months,
            "DAYS_DECISION": -rng.integers(1, 2000, n).astype(float),
            "SK_ID_PREV": np.arange(n),
        }
    )


@pytest.mark.parametrize(("rate", "months"), [(0.005, 12), (0.02, 36), (0.08, 6)])
def test_monthly_rate_recovers_a_known_rate(rate: float, months: int) -> None:
    got = R.monthly_rate(
        np.array([100_000.0]), np.array([payment(100_000, rate, months)]), np.array([months])
    )
    assert got[0] == pytest.approx(rate, abs=1e-8)


def test_monthly_rate_edges() -> None:
    credit = np.array([100.0, 100.0, np.nan, 100.0])
    pay = np.array([5.0, 0.0, 5.0, np.nan])
    got = R.monthly_rate(credit, pay, np.array([10.0, 10.0, 10.0, 10.0]))
    assert got[0] == pytest.approx(0, abs=1e-9)  # payments add up to less than the loan
    assert np.isnan(got[1:]).all()


def test_only_approved_fixed_length_loans_teach_the_length() -> None:
    p = past_loans(50)
    p.loc[0, ["NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS"]] = ["Revolving loans", "Approved"]
    kept = R.approved_loans(p)
    assert 0 not in kept.index
    assert (kept["NAME_CONTRACT_STATUS"] == "Approved").all()


def test_features_are_close_to_the_real_rate_and_ignore_outcomes(tmp_path: Path) -> None:
    previous = past_loans()
    apps = past_loans(300, seed=5).drop(
        columns=["NAME_CONTRACT_STATUS", "DAYS_DECISION", "SK_ID_PREV"]
    )
    apps[ID_COL] = np.arange(300)
    real = R.monthly_rate(
        *(apps[c].to_numpy() for c in ("AMT_CREDIT", "AMT_ANNUITY", "CNT_PAYMENT"))
    )
    out = R.rate_features(apps, previous, n_trees=80)
    assert len(out.columns) == 11 and out[ID_COL].tolist() == list(range(300))
    assert np.corrcoef(out["rate_now"], real)[0, 1] > 0.9
    first = previous[
        (previous[ID_COL] == out[ID_COL][0]) & (previous["NAME_CONTRACT_STATUS"] == "Approved")
    ]
    assert np.isnan(out["rate_past_mean"][0]) == first.empty
    apps.assign(TARGET=1).to_csv(tmp_path / "application_train.csv", index=False)
    previous.to_csv(tmp_path / "previous_application.csv", index=False)
    built = R.build_rates(tmp_path)
    assert "TARGET" not in built.columns and len(built) == 300

"""Cohort rates never include a person's own outcome, and score guesses use no outcome."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import extra_columns as E


def applications(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ORGANIZATION_TYPE": rng.choice(["School", "Trade"], n),
            "OCCUPATION_TYPE": pd.Series("Drivers", index=range(n)).where(rng.random(n) < 0.5),
            "NAME_INCOME_TYPE": "Working",
            "NAME_CONTRACT_TYPE": "Cash loans",
            "NAME_EDUCATION_TYPE": "Higher education",
            "AMT_CREDIT": 120_000.0,
            "AMT_ANNUITY": rng.choice([10_000.0, 5_000.0], n),
        }
    )


def test_cohort_rates_follow_the_real_rates() -> None:
    d = applications()
    y = np.where(d["ORGANIZATION_TYPE"] == "Trade", 1, 0)
    out = E.cohort_train(E.cohort_keys(d), y, np.arange(len(d)) % 5)
    assert out[y == 1, 0].min() > 0.85 and out[y == 0, 0].max() < 0.15


def test_own_fold_outcomes_do_not_change_own_rates() -> None:
    keys, fold = E.cohort_keys(applications()), np.arange(900) % 5
    y = np.random.default_rng(1).integers(0, 2, 900)
    flipped = np.where(fold == 2, 1 - y, y)
    a, b = E.cohort_train(keys, y, fold), E.cohort_train(keys, flipped, fold)
    assert np.array_equal(a[fold == 2], b[fold == 2])
    assert not np.array_equal(a[fold != 2], b[fold != 2])


def test_unknown_and_small_cohorts_go_to_the_overall_rate() -> None:
    keys = pd.DataFrame({"cohort_job": ["a"] * 98 + ["rare"] * 2})
    y = np.array([0] * 50 + [1] * 50)
    out = E.cohort_new(keys, y, pd.DataFrame({"cohort_job": ["new", "rare"]}))
    assert out[0, 0] == pytest.approx(0.5)
    assert out[1, 0] == pytest.approx((2 + 30 * 0.5) / 32)


def test_missing_values_form_a_cohort_and_gender_is_not_used() -> None:
    keys = E.cohort_keys(applications())
    assert keys["cohort_job"].str.contains("none").any()
    assert not any("GENDER" in c for cols in E.COHORTS.values() for c in cols)


def test_score_surprise_fills_gaps_and_takes_no_outcome() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1500, 3)).astype(np.float32)
    s = pd.DataFrame({n: X[:, 0] + rng.normal(0, 0.1, 1500) for n in E.SCORES})
    s.loc[:299, "EXT_SOURCE_1"] = np.nan
    out = E.score_surprise(X, s, np.arange(1500) % 5, n_trees=60)
    assert np.isfinite(out[:, 0]).all() and np.isnan(out[:300, 1]).all()
    assert np.corrcoef(out[:300, 0], X[:300, 0])[0, 1] > 0.9
    assert "y" not in inspect.signature(E.score_surprise).parameters

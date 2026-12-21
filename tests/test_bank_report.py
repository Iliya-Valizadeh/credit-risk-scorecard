from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import bank_report as B


def world(n: int = 20000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    risk = rng.uniform(size=n)
    y = (rng.uniform(size=n) < 0.02 + 0.3 * risk**2).astype(float)
    ead = rng.uniform(1000, 5000, n)
    return y, ead, risk


def test_cutoff_table_rows_follow_the_decline_rate() -> None:
    y, ead, risk = world()
    rng = np.random.default_rng(1)
    cal = rng.uniform(size=5000)
    t = B.cutoff_table(y, ead, risk, cal, 0.02 + 0.3 * risk**2)
    assert list(t["decline_rate"]) == [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    assert np.allclose(1 - t["approval_rate"], t["decline_rate"], atol=0.02)
    assert t["recall"].is_monotonic_increasing
    assert t["default_rate_approved"].is_monotonic_decreasing
    assert t["expected_loss"].is_monotonic_decreasing
    one = B.cutoff_table(y, ead, risk, cal, risk, rates=(0.2,))
    thr = float(np.quantile(cal, 0.8))
    assert one.loc[0, "recall"] == pytest.approx(y[risk >= thr].sum() / y.sum())


def test_score_bands_fall_in_default_rate_and_merge_when_they_do_not() -> None:
    rng = np.random.default_rng(2)
    pts = rng.normal(600, 40, 40000)
    y = (rng.uniform(size=40000) < 1 / (1 + np.exp((pts - 560) / 25))).astype(float)
    t = B.score_bands(pts[:20000], y[:20000], pts[20000:], y[20000:])
    assert t["default_rate_test"].is_monotonic_decreasing
    assert t["default_rate_train"].is_monotonic_decreasing
    assert t["applicants_test"].sum() == 20000 and t["applicants_train"].sum() == 20000
    assert (t["points_from"] <= t["points_to"]).all()
    noise = rng.uniform(size=40000) < 0.08  # no signal: bands cannot all fall
    merged = B.score_bands(pts[:20000], noise[:20000], pts[20000:], noise[20000:])
    assert len(merged) < 10
    two = B.score_bands(pts[:20000], noise[:20000], pts[20000:], noise[20000:], max_bands=2)
    assert len(two) == 2
    with pytest.raises(ValueError, match="at least 2"):
        B.score_bands(pts, noise, pts, noise, max_bands=1)


def test_score_bands_refuse_scores_that_cannot_make_two_bands() -> None:
    y = np.r_[np.zeros(90), np.ones(10)]
    with pytest.raises(ValueError, match="too few distinct"):
        B.score_bands(np.zeros(100), y[:100], np.zeros(100), y[:100], max_bands=4)


def test_adverse_impact_ratio_is_against_the_best_treated_group() -> None:
    g = np.array(["a"] * 1000 + ["b"] * 1000 + ["tiny"] * 5)
    declined = np.r_[np.arange(1000) < 100, np.arange(1000) < 400, np.ones(5, bool)]
    y = np.r_[np.zeros(1000), np.zeros(990).tolist() + [1] * 10, np.zeros(5)]
    t = B.adverse_impact(g, y, declined).set_index("group")
    assert "tiny" not in t.index
    assert t.loc["a", "approval_rate"] == pytest.approx(0.9)
    assert t.loc["b", "approval_rate"] == pytest.approx(0.6)
    assert t.loc["a", "adverse_impact_ratio"] == 1.0
    assert t.loc["b", "adverse_impact_ratio"] == pytest.approx(0.6 / 0.9)
    assert bool(t.loc["b", "below_four_fifths"]) and not bool(t.loc["a", "below_four_fifths"])
    assert t.loc["b", "default_rate"] == pytest.approx(0.01)


def test_a_group_with_nobody_approved_has_no_approved_default_rate() -> None:
    t = B.adverse_impact(
        np.array(["a"] * 200 + ["b"] * 200),
        np.zeros(400),
        np.r_[np.zeros(200, bool), np.ones(200, bool)],
    ).set_index("group")
    assert np.isnan(t.loc["b", "default_rate_approved"])
    assert t.loc["b", "adverse_impact_ratio"] == 0


def test_fairness_at_cutoff_uses_f_and_m_and_the_age_bands() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    gender = rng.choice(["F", "M", "XNA"], n, p=[0.6, 0.39, 0.01])
    days = -rng.uniform(20, 70, n) * 365.25
    out = B.fairness_at_cutoff(gender, days, rng.integers(0, 2, n), rng.uniform(size=n) < 0.2)
    assert set(out["gender"]["group"]) == {"F", "M"}
    assert set(out["age_band"]["group"]) == {"20-29", "30-44", "45-59", "60+"}
    assert isinstance(out["age_band"], pd.DataFrame)

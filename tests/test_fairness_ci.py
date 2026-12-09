"""Bootstrap intervals on the group table (fairness.group_table_ci)."""

import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import fairness


def _toy(n: int = 4000, seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    group = rng.choice(["F", "M"], n, p=[0.6, 0.4]).astype(object)
    group[:3] = "XNA"  # three rows: under min_n, so the group is dropped
    y = (rng.random(n) < np.where(group == "M", 0.12, 0.07)).astype(int)
    raw = np.clip(0.3 * y + rng.normal(0.4, 0.2, n), 0, 1)
    return {"group": group, "y": y, "raw": raw, "pd": raw * 0.2}


def test_point_values_match_group_table() -> None:
    d = _toy()
    base = fairness.group_table(d["group"], d["y"], d["raw"], d["pd"], 0.6)
    ci, _ = fairness.group_table_ci(d["group"], d["y"], d["raw"], d["pd"], 0.6, n_boot=20)
    assert list(ci["group"]) == list(base["group"]) == ["F", "M"]
    assert list(ci["n"]) == list(base["n"])
    for m in fairness.GROUP_METRICS:
        np.testing.assert_allclose(ci[m], base[m])


def test_intervals_bracket_the_point_value() -> None:
    d = _toy()
    ci, _ = fairness.group_table_ci(d["group"], d["y"], d["raw"], d["pd"], 0.6, n_boot=200)
    for m in fairness.GROUP_METRICS:
        assert (ci[f"{m}_lo"] <= ci[m]).all()
        assert (ci[m] <= ci[f"{m}_hi"]).all()
        assert (ci[f"{m}_lo"] < ci[f"{m}_hi"]).all()


def test_interval_width_matches_the_binomial_formula() -> None:
    # Two groups of 10,000 rows with a flag rate of 0.3: the 95% half-width of the
    # approval rate should be near 1.96 * sqrt(0.3 * 0.7 / 10,000) = 0.0090.
    rng = np.random.default_rng(7)
    n = 20_000
    g = np.repeat(["A", "B"], n // 2)
    flag_score = (rng.random(n) < 0.3).astype(float)
    y = rng.integers(0, 2, n)
    ci, _ = fairness.group_table_ci(g, y, flag_score, flag_score, 0.5, n_boot=400)
    half = (ci["approval_rate_hi"] - ci["approval_rate_lo"]) / 2
    np.testing.assert_allclose(half, 0.0090, rtol=0.25)


def test_gap_is_a_minus_b_with_its_own_interval() -> None:
    d = _toy()
    ci, gaps = fairness.group_table_ci(
        d["group"], d["y"], d["raw"], d["pd"], 0.6, gaps=[("M", "F")], n_boot=200
    )
    assert list(gaps["metric"]) == list(fairness.GROUP_METRICS)
    f, m = ci.set_index("group").loc["F"], ci.set_index("group").loc["M"]
    for r in gaps.itertuples():
        assert r.value == pytest.approx(m[r.metric] - f[r.metric])
        assert r.lo <= r.value <= r.hi


def test_same_seed_gives_the_same_intervals() -> None:
    d = _toy()
    a, _ = fairness.group_table_ci(d["group"], d["y"], d["raw"], d["pd"], 0.6, n_boot=30, seed=3)
    b, _ = fairness.group_table_ci(d["group"], d["y"], d["raw"], d["pd"], 0.6, n_boot=30, seed=3)
    c, _ = fairness.group_table_ci(d["group"], d["y"], d["raw"], d["pd"], 0.6, n_boot=30, seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert not a["tpr_lo"].equals(c["tpr_lo"])


def test_a_group_with_no_defaulters_has_a_nan_tpr_like_group_table() -> None:
    g = np.array(["A"] * 150 + ["B"] * 150)
    y = np.array([0] * 150 + [1, 0, 0] * 50)
    raw = np.linspace(0, 1, 300)
    base = fairness.group_table(g, y, raw, raw, 0.5)
    ci, _ = fairness.group_table_ci(g, y, raw, raw, 0.5, n_boot=20)
    assert np.isnan(base.loc[0, "tpr"]) and np.isnan(ci.loc[0, "tpr"])
    assert np.isnan(ci.loc[0, "tpr_lo"]) and np.isnan(ci.loc[0, "tpr_hi"])
    assert ci.loc[1, "tpr_lo"] <= ci.loc[1, "tpr"] <= ci.loc[1, "tpr_hi"]

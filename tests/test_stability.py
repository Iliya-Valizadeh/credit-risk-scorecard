from __future__ import annotations

import numpy as np
import pytest

from credit_risk_scorecard import stability as ST


def test_status_thresholds() -> None:
    assert ST.status(0.05) == "stable"
    assert ST.status(0.10) == "moderate shift"
    assert ST.status(0.24) == "moderate shift"
    assert ST.status(0.25) == "large shift"


def test_csi_is_zero_for_the_same_data_and_large_for_a_shift() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert ST.csi(a, a) == pytest.approx(0, abs=1e-9)
    assert ST.csi(a, a + 2) > ST.ACT
    b = a.copy()
    b[:2500] = np.nan
    assert ST.csi(a, b) > ST.ACT  # missing values get their own bin


def test_csi_handles_an_all_missing_reference() -> None:
    assert ST.csi(np.full(10, np.nan), np.full(10, np.nan)) == pytest.approx(0, abs=1e-9)


def test_csi_table_and_score_psi() -> None:
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(4000, 3)), rng.normal(size=(4000, 3))
    rows = ST.csi_table(A, B, ["a", "b", "c"], [2, 0])
    assert [r["feature"] for r in rows] == ["c", "a"]
    assert all(r["status"] == "stable" for r in rows)
    assert ST.score_psi(A[:, 0], B[:, 0]) < ST.WATCH

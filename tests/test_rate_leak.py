"""Tests for the check that removes the current loan's price."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from credit_risk_scorecard import rate_leak as R

ROOT = Path(__file__).resolve().parents[1]


def locked_columns() -> list[str]:
    text = (ROOT / "reports" / "full_protocol.json").read_text(encoding="utf-8")
    columns: list[str] = json.loads(text)["features"]["selected_features"]
    return columns


def test_every_listed_column_is_really_in_the_model() -> None:
    assert set(R.APPLICATION_COLUMNS) | set(R.PAST_LOANS_ONLY) <= set(locked_columns())


def test_no_column_with_the_current_payment_is_left() -> None:
    left = R.without_rate(locked_columns())
    assert len(left) == len(locked_columns()) - 17
    current = [c for c in left if "ANNUITY" in c and not c.startswith(("BF_", "PF_"))]
    assert current == []
    assert [c for c in left if c.startswith("rate_")] == list(R.PAST_LOANS_ONLY)


def test_calibration_bins_are_equal_and_right_for_a_true_model() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.4, 50_000)
    y = (rng.random(50_000) < p).astype(int)
    bins = R.calibration_bins(y, p)
    assert {b["n"] for b in bins} == {5000}
    assert all(abs(b["predicted"] - b["observed"]) < 0.03 for b in bins)


def test_compare_lines_people_up_by_id(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    ids, y = np.arange(400), rng.integers(0, 2, 400)
    good = y + rng.normal(0, 0.5, 400)
    np.savez(tmp_path / "a.npz", id_test=ids, test_lgbm=good)
    order = rng.permutation(400)
    np.savez(tmp_path / "b.npz", id_test=ids[order], test_lgbm=good[order])
    out = R.compare(ids, y, tmp_path / "a.npz", tmp_path / "b.npz")
    assert out["drop"] == 0
    assert out["roc_auc"]["with_rate"] > 0.8

"""Tests for the check that removes the current loan's price."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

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


def test_the_whole_check_runs_on_saved_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    ids, y = np.arange(400) + 1000, (rng.random(400) < 0.2).astype(int)
    good = np.clip(0.2 + 0.3 * (y - 0.2) + rng.normal(0, 0.1, 400), 0.01, 0.99)
    features, reports = tmp_path / "data" / "features", tmp_path / "reports"
    features.mkdir(parents=True)
    (reports / "figures").mkdir(parents=True)
    table = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "full_pd": good})
    with duckdb.connect() as con:
        con.register("t", table)
        con.execute(f"COPY t TO '{(features / 'full_scores_test.parquet').as_posix()}'")
    # The two score files list the same people in another order.
    turn = rng.permutation(400)
    np.savez(features / "full_refit_scores.npz", id_test=ids[turn], test_lgbm=good[turn])
    np.savez(features / "no_rate_scores.npz", id_test=ids, test_lgbm=rng.random(400))
    columns = ["num__AMT_ANNUITY", "rate_past_mean", "num__AMT_CREDIT"]
    protocol = json.dumps({"features": {"selected_features": columns}})
    (reports / "full_protocol.json").write_text(protocol, encoding="utf-8")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "DATA_DIR", tmp_path / "data")
    R.main()
    saved = json.loads((reports / "rate_leak.json").read_text(encoding="utf-8"))
    assert saved["without_rate"]["columns_removed"] == 1
    assert saved["without_rate"]["drop"] > 0.2
    assert saved["without_rate"]["roc_auc"]["with_rate"] == pytest.approx(roc_auc_score(y, good))
    assert (reports / "figures" / "final_calibration.png").exists()

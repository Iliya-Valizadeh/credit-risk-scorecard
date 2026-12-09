"""The multi-split check on synthetic data. Reports go to a temporary folder."""

import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk_scorecard import model as M
from credit_risk_scorecard import split_check as S
from credit_risk_scorecard.synthetic import make_applicants


def test_split_seed_changes_the_split_but_not_its_sizes(applicants: pd.DataFrame) -> None:
    (a_tr, _), _, (a_te, _) = M.split(applicants)
    (b_tr, _), _, (b_te, _) = M.split(applicants, seed=7)
    (c_tr, _), _, (c_te, _) = M.split(applicants, seed=7)
    assert (len(a_tr), len(a_te)) == (len(b_tr), len(b_te))
    assert not a_te.index.equals(b_te.index)
    assert b_te.index.equals(c_te.index)


def test_seed_42_is_the_headline_split(applicants: pd.DataFrame) -> None:
    (a_tr, _), _, (a_te, _) = M.split(applicants)
    (b_tr, _), _, (b_te, _) = M.split(applicants, seed=42)
    assert a_te.index.equals(b_te.index) and a_tr.index.equals(b_tr.index)


def test_run_seed_returns_every_metric_in_range(applicants: pd.DataFrame) -> None:
    r = S.run_seed(applicants, seed=1)
    assert set(S.METRICS) <= set(r)
    assert 0.5 < r["logreg_roc_auc"] <= 1 and 0.5 < r["lightgbm_roc_auc"] <= 1
    assert r["gap_roc_auc"] == pytest.approx(r["lightgbm_roc_auc"] - r["logreg_roc_auc"])
    assert 0 <= r["isotonic_ece"] < 0.2
    assert 0 < r["recall_at_20pct_decline"] <= 1


def test_spread_is_mean_sd_min_max() -> None:
    rows = [{k: float(i) for k in S.METRICS} for i in (1, 2, 3)]
    s = S.spread(rows)["lightgbm_roc_auc"]
    assert s == {"mean": 2.0, "sd": 1.0, "min": 1.0, "max": 3.0}
    assert S.spread(rows[:1])["gap_roc_auc"]["sd"] != S.spread(rows[:1])["gap_roc_auc"]["sd"]  # NaN


def test_main_writes_the_report_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    df = make_applicants(n=1500, seed=4)
    monkeypatch.setattr(M, "load_frame", lambda from_db=False: df)
    monkeypatch.setattr(M, "REPORTS_DIR", tmp_path)
    S.main(seeds=(42, 1))
    out = json.loads((tmp_path / "split_check.json").read_text(encoding="utf-8"))
    assert out["seeds"] == [42, 1] and len(out["per_seed"]) == 2
    assert [r["seed"] for r in out["per_seed"]] == [42, 1]
    md = (tmp_path / "split_check.md").read_text(encoding="utf-8")
    assert "# Results on five random splits" in md
    assert "Spread over the seeds" in capsys.readouterr().out

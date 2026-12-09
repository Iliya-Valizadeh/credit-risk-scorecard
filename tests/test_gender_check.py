"""The gender check on synthetic data. Reports go to a temporary folder."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from credit_risk_scorecard import gender_check as G
from credit_risk_scorecard import model as M
from credit_risk_scorecard.synthetic import make_applicants


def test_gender_rows_returns_women_then_men(
    trained: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    m, _ = trained
    f, mm = G.gender_rows(m)
    assert (f["group"], mm["group"]) == ("F", "M")
    assert set(G.GROUP_COLS) <= set(f)


def test_proxy_table_columns_and_ordering(
    trained: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    _, art = trained
    proxies, most_corr = G.proxy_table(art, top_shap=5, min_corr=0.0)
    assert {"feature", "corr_with_male", "mean_abs_shap", "shap_rank"} <= set(most_corr.columns)
    assert len(most_corr) <= 10
    assert (proxies["shap_rank"] <= 5).all()
    assert proxies["shap_rank"].is_monotonic_increasing
    assert (most_corr["corr_with_male"].abs() <= 1 + 1e-9).all()


def test_gender_predictability_is_an_auc(
    trained: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    _, art = trained
    auc = G.gender_predictability(art)
    assert 0.0 <= auc <= 1.0


def test_group_intervals_cover_the_gender_and_age_tables(
    trained: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    m, art = trained
    iv = G.group_intervals(art, n_boot=30)
    point = {r["group"]: r for r in m["fairness"]["gender"]}
    for r in iv["gender"]:
        assert r["approval_rate"] == pytest.approx(point[r["group"]]["approval_rate"])
        assert r["approval_rate_lo"] <= r["approval_rate"] <= r["approval_rate_hi"]
    assert {r["metric"] for r in iv["gender_gap_m_minus_f"]} >= {"approval_rate", "tpr", "fpr"}
    assert {r["a"] for r in iv["age_gap_20_29_minus_60plus"]} == {G.YOUNGEST}
    assert {r["group"] for r in iv["age_band"]} <= {"20-29", "30-44", "45-59", "60+"}


def test_roc_auc_cost_is_zero_for_the_same_run_and_rejects_other_rows(
    trained: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    _, art = trained
    same = G.roc_auc_cost_of_dropping_gender(art, art, n_boot=20)
    assert same == {"value": 0.0, "lo": 0.0, "hi": 0.0}
    other = dict(art, y_te=art["y_te"].iloc[::-1])
    with pytest.raises(ValueError, match="same test rows"):
        G.roc_auc_cost_of_dropping_gender(art, other, n_boot=20)


def test_main_writes_the_report_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    df: pd.DataFrame = make_applicants(n=2000, seed=5)
    monkeypatch.setattr(M, "load_frame", lambda from_db=False: df)
    monkeypatch.setattr(M, "REPORTS_DIR", tmp_path)
    G.main()
    md = (tmp_path / "gender_check.md").read_text(encoding="utf-8")
    assert "# Taking CODE_GENDER out of the model" in md
    out = json.loads((tmp_path / "gender_check.json").read_text(encoding="utf-8"))
    assert {"with_gender", "without_gender", "gender_predictability_auc"} <= set(out)
    assert out["intervals"]["n_boot"] == G.N_BOOT
    assert {"with_gender", "without_gender", "roc_auc_with_minus_without"} <= set(out["intervals"])
    assert "## 95% intervals" in md
    assert "Gap (men minus women)" in capsys.readouterr().out

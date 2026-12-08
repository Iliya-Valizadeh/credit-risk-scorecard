"""The class-weighting check on synthetic data. Reports go to a temporary folder."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import features as F
from credit_risk_scorecard import model as M
from credit_risk_scorecard import weighting_check as W
from credit_risk_scorecard.synthetic import make_applicants


def _scores(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, dict[str, dict[str, object]]]:
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = M.split(df)
    pre = F.build_preprocessor(X_tr)
    Xtr = pre.fit_transform(X_tr).astype(np.float32)
    Xcal = pre.transform(X_cal).astype(np.float32)
    Xte = pre.transform(X_te).astype(np.float32)
    s = {v: W.fit_variant(Xtr, y_tr, Xcal, Xte, v == "weighted") for v in W.VARIANTS}
    return y_cal, y_te, s


def test_weighting_inflates_the_raw_scores(applicants: pd.DataFrame) -> None:
    y_cal, y_te, s = _scores(applicants)
    out = {v: W.summarize(y_cal, y_te, s[v]) for v in W.VARIANTS}
    for model in ("logreg", "lightgbm"):
        assert out["weighted"][model]["mean_pd"] > 2 * out["unweighted"][model]["mean_pd"]
    # Unweighted scores already sit near the observed rate, so ECE is smaller.
    assert out["unweighted"]["lightgbm"]["ece"] < out["weighted"]["lightgbm"]["ece"]
    # Calibration brings the weighted model's mean PD back to the observed rate.
    assert out["weighted"]["lightgbm_isotonic"]["mean_pd"] == pytest.approx(y_te.mean(), abs=0.02)


def test_decisions_flag_about_the_target_share() -> None:
    rng = np.random.default_rng(0)
    p_cal = rng.random(5000)
    y = (rng.random(5000) < 0.1).astype(int)
    d = W.decisions(y, rng.random(5000), p_cal)
    assert d["flag_rate"] == pytest.approx(0.20, abs=0.03)
    assert d["threshold"] == pytest.approx(0.80, abs=0.03)
    # With scores unrelated to the outcome, recall is near the flag rate.
    assert d["recall"] == pytest.approx(d["flag_rate"], abs=0.08)


def test_paired_differences_are_zero_for_identical_scores(applicants: pd.DataFrame) -> None:
    y_cal, y_te, s = _scores(applicants)
    d = W.paired_differences(y_te, s["weighted"], s["weighted"], n_boot=20)
    for model in ("logreg", "lightgbm"):
        for metric in ("roc_auc", "pr_auc"):
            assert d[model][metric] == {"value": 0.0, "lo": 0.0, "hi": 0.0}


def test_main_writes_the_report_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    df = make_applicants(n=1500, seed=2)
    monkeypatch.setattr(M, "load_frame", lambda from_db=False: df)
    monkeypatch.setattr(M, "REPORTS_DIR", tmp_path)
    W.main(n_boot=20)
    out = json.loads((tmp_path / "weighting_check.json").read_text(encoding="utf-8"))
    assert {"weighted", "unweighted", "paired_differences", "n_boot"} <= set(out)
    md = (tmp_path / "weighting_check.md").read_text(encoding="utf-8")
    assert "# Class weighting: with and without" in md
    assert "## Decisions at the 20% decline rate" in md
    assert "Weighted minus unweighted" in capsys.readouterr().out

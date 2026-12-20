"""History aggregation on tiny hand-checked frames, plus the ablation on synthetic data."""

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import features as F
from credit_risk_scorecard import history as H
from credit_risk_scorecard import history_check as HC
from credit_risk_scorecard import history_tuning as T
from credit_risk_scorecard import model as M
from credit_risk_scorecard.config import DATA_DIR
from credit_risk_scorecard.synthetic import make_applicants, make_history

NAN = np.nan


def test_bureau_features_counts_sums_and_ratios() -> None:
    b = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 2],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active", "Closed"],
            "DAYS_CREDIT": [-100.0, -500.0, -30.0, -900.0],
            "CREDIT_DAY_OVERDUE": [0.0, 10.0, 0.0, 0.0],
            "AMT_CREDIT_SUM": [1000.0, 3000.0, 1000.0, 0.0],
            "AMT_CREDIT_SUM_DEBT": [500.0, 0.0, 500.0, NAN],
            "AMT_CREDIT_SUM_OVERDUE": [0.0, 20.0, 0.0, NAN],
        }
    )
    out = H.bureau_features(b).set_index("SK_ID_CURR")
    a = out.loc[1]
    assert (a["BUR_N_CREDITS"], a["BUR_N_ACTIVE"], a["BUR_N_CLOSED"]) == (3, 2, 1)
    assert a["BUR_N_WITH_OVERDUE_DAYS"] == 1 and a["BUR_MAX_DAYS_OVERDUE"] == 10
    assert a["BUR_CREDIT_SUM"] == 5000 and a["BUR_DEBT_SUM"] == 1000
    assert a["BUR_DEBT_MEAN"] == pytest.approx(1000 / 3)
    assert a["BUR_OVERDUE_SUM"] == 20
    assert a["BUR_DEBT_TO_CREDIT"] == pytest.approx(0.2)
    assert a["BUR_DAYS_SINCE_LATEST"] == 30
    # Applicant 2: zero total credit and no debt figure give missing ratios, not inf.
    assert np.isnan(out.loc[2, "BUR_DEBT_TO_CREDIT"]) and np.isnan(out.loc[2, "BUR_DEBT_SUM"])


def test_previous_features_refusals_and_amounts() -> None:
    p = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1, 2],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Refused", "Canceled", "Approved"],
            "AMT_APPLICATION": [1000.0, 500.0, 500.0, 200.0, 0.0],
            "AMT_CREDIT": [800.0, 0.0, 0.0, 0.0, 100.0],
            "DAYS_DECISION": [-300.0, -200.0, -50.0, -400.0, -10.0],
        }
    )
    out = H.previous_features(p).set_index("SK_ID_CURR")
    a = out.loc[1]
    assert (a["PREV_N_APPS"], a["PREV_N_APPROVED"], a["PREV_N_REFUSED"]) == (4, 1, 2)
    assert a["PREV_REFUSAL_RATE"] == 0.5
    assert a["PREV_ASKED_MEAN"] == pytest.approx(550)
    assert a["PREV_GRANTED_MEAN"] == 800  # approved applications only
    assert a["PREV_GRANTED_TO_ASKED"] == pytest.approx(0.8)
    assert a["PREV_DAYS_SINCE_LATEST"] == 50
    assert np.isnan(out.loc[2, "PREV_GRANTED_TO_ASKED"])  # asked for 0: no ratio


def test_installment_features_lateness_and_underpayment() -> None:
    i = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1, 2],
            "DAYS_INSTALMENT": [-100.0, -70.0, -40.0, -10.0, -50.0],
            "DAYS_ENTRY_PAYMENT": [-105.0, -60.0, -40.0, NAN, NAN],
            "AMT_INSTALMENT": [100.0, 100.0, 100.0, 100.0, 100.0],
            "AMT_PAYMENT": [100.0, 100.0, 50.0, NAN, NAN],
        }
    )
    out = H.installment_features(i).set_index("SK_ID_CURR")
    a = out.loc[1]
    assert a["INST_N"] == 4
    # Days late: early counts as 0, then 10, then 0, then unpaid (left out).
    assert a["INST_DAYS_LATE_MEAN"] == pytest.approx(10 / 3)
    assert a["INST_DAYS_LATE_MAX"] == 10
    assert a["INST_SHARE_LATE"] == pytest.approx(1 / 3)
    assert a["INST_SHARE_UNDERPAID"] == 0.5  # the half payment and the unpaid one
    assert np.isnan(out.loc[2, "INST_SHARE_LATE"])


def test_aggregators_never_see_the_target() -> None:
    for _, agg in H.GROUPS.values():
        assert "TARGET" not in inspect.getsource(agg)
    h = make_history(make_applicants(n=300))
    for agg_name, (_, agg) in H.GROUPS.items():
        assert "TARGET" not in agg(h[agg_name]).columns


def test_add_history_fills_counts_with_zero_and_keeps_rows() -> None:
    apps = pd.DataFrame({"SK_ID_CURR": [5, 6, 7], "TARGET": [0, 1, 0]})
    b = pd.DataFrame(
        {
            "SK_ID_CURR": [6],
            "CREDIT_ACTIVE": ["Active"],
            "DAYS_CREDIT": [-5.0],
            "CREDIT_DAY_OVERDUE": [0.0],
            "AMT_CREDIT_SUM": [10.0],
            "AMT_CREDIT_SUM_DEBT": [5.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0],
        }
    )
    out = H.add_history(apps, [H.bureau_features(b)])
    assert out["SK_ID_CURR"].tolist() == [5, 6, 7]
    assert out["BUR_N_CREDITS"].tolist() == [0, 1, 0]
    assert out["BUR_DEBT_SUM"].isna().tolist() == [True, False, True]
    assert H.history_columns([H.bureau_features(b)])[0] == "BUR_N_CREDITS"
    assert H.add_history(apps, []).equals(apps)


def test_readers_pick_only_the_needed_columns(tmp_path: Path) -> None:
    cols = {**H.BUREAU_COLS, "EXTRA": "x"}
    pd.DataFrame({c: [1] for c in cols}).assign(CREDIT_ACTIVE="Active").to_csv(
        tmp_path / "bureau.csv", index=False
    )
    b = H.read_bureau(tmp_path)
    assert list(b.columns) == list(H.BUREAU_COLS) and b["AMT_CREDIT_SUM"].dtype == "float32"
    for name, fn, spec in [
        ("previous_application.csv", H.read_previous, H.PREVIOUS_COLS),
        ("installments_payments.csv", H.read_installments, H.INSTALLMENT_COLS),
    ]:
        pd.DataFrame({c: [1] for c in spec}).assign(
            **({"NAME_CONTRACT_STATUS": "Approved"} if "NAME_CONTRACT_STATUS" in spec else {})
        ).to_csv(tmp_path / name, index=False)
        assert list(fn(tmp_path).columns) == list(spec)
    assert len(H.history_table("bureau", tmp_path)) == 1


def test_synthetic_history_has_unique_group_rows_and_gaps() -> None:
    apps = make_applicants(n=500)
    h = make_history(apps)
    assert set(h) == set(H.GROUPS)
    n_with = h["bureau"]["SK_ID_CURR"].nunique()
    assert 0.6 * len(apps) < n_with < len(apps)  # some applicants have no history
    assert H.bureau_features(h["bureau"])["SK_ID_CURR"].is_unique


def test_paired_bootstrap_and_group_shares() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    good = y + rng.normal(0, 0.6, 400)
    bad = rng.normal(0, 1, 400)
    ci = HC.paired_bootstrap(
        y, {"base": bad, "x": good}, {"base": 0.3 + 0 * bad, "x": 0.3 + 0 * bad}, n_boot=50
    )
    assert ci["roc_auc"]["x minus base"]["lo"] > 0  # a clearly better score
    assert set(ci) == {"roc_auc", "pr_auc", "brier"}
    sv = np.array([[1.0, 1.0, 2.0, 0.0]])
    shares = HC.group_shares(sv, ["num__A", "num__BUR_N", "num__PREV_N", "num__INST_N"])
    assert shares["application"] == 0.25 and shares["previous"] == 0.5
    assert sum(shares.values()) == pytest.approx(1.0)


def test_ablation_runs_on_synthetic_data_and_main_writes_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    apps = make_applicants(n=2500, seed=3)
    tables = {g: H.GROUPS[g][1](t) for g, t in make_history(apps).items()}
    monkeypatch.setattr(HC, "FIGURES_DIR", tmp_path)
    tuning = {
        "tuned_params": {"learning_rate": 0.1, "num_leaves": 7, "n_estimators": 30},
        "untuned": {"cv_auc_mean": 0.70},
        "tuned_cv_auc_mean": 0.71,
        "chosen_by_cv": "tuned",
    }
    r = HC.run(apps, tables, n_boot=20, tuning=tuning)
    assert list(r["arms"]) == [*HC.ARMS, HC.TUNED]
    t = r["arms"][HC.TUNED]
    assert t["cv_roc_auc"] == 0.71 and r["arms"][HC.UNTUNED]["cv_roc_auc"] == 0.70
    assert "gap_vs_untuned" in t and "gap_vs_base" in t
    d = r["decision"]
    assert d["best_arm"] == HC.TUNED
    assert d["base"]["expected_loss"]["lgd"] == 0.45
    assert {g["group"] for g in d["best"]["gender"]} <= {"F", "M"}
    assert 0 < d["best"]["operating_point"]["recall"] <= 1
    assert "Decision view" in HC.markdown(r) and "n/a" in HC.markdown(r)
    assert r["arms"]["all, untuned"]["n_features_encoded"] > r["arms"]["base"]["n_features_encoded"]
    assert "gap_vs_base" not in r["arms"]["base"] and "gap_vs_base" in r["arms"]["all, untuned"]
    assert (tmp_path / "history_calibration.png").exists()
    assert sum(r["shap_group_share_all"].values()) == pytest.approx(1.0)
    assert "# History features: ablation" in HC.markdown(r)

    monkeypatch.setattr(M, "load_frame", lambda from_db=False: apps)
    monkeypatch.setattr(M, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(H, "history_table", lambda g, d=DATA_DIR: tables[g])
    HC.main(n_boot=10)  # no tuning file yet: five arms
    assert (
        "all, tuned" not in json.loads((tmp_path / "history_check.json").read_text("utf-8"))["arms"]
    )
    assert HC.run(apps, tables, n_boot=5, figures=False)["decision"]["best_arm"] == HC.UNTUNED
    out = json.loads((tmp_path / "history_check.json").read_text(encoding="utf-8"))
    assert out["n_boot"] == 10 and (tmp_path / "history_check.md").exists()
    assert "Gap to base" in capsys.readouterr().out


def test_arm_test_parts_match_the_headline_split() -> None:
    apps = make_applicants(n=1500, seed=5)
    tables = {g: H.GROUPS[g][1](t) for g, t in make_history(apps).items()}
    (_, _), (_, _), (X_te, _) = M.split(apps)
    f = HC.fit_arm(apps, tables, ("bureau", "installments"))
    assert f["test_index"].equals(X_te.index)


def test_a_mismatched_test_part_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    apps = make_applicants(n=800, seed=6)
    tables = {g: H.GROUPS[g][1](t) for g, t in make_history(apps).items()}
    real = HC.fit_arm

    def shifted(
        df: pd.DataFrame,
        t: dict[str, pd.DataFrame],
        groups: tuple[str, ...],
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out = real(df, t, groups, params)
        if groups:
            out["test_index"] = out["test_index"][::-1][1:]
        return out

    monkeypatch.setattr(HC, "fit_arm", shifted)
    with pytest.raises(RuntimeError, match="different test part"):
        HC.run(apps, tables, n_boot=5, figures=False)


def test_sample_configs_are_fixed_and_inside_the_search_space() -> None:
    a = T.sample_configs(30)
    assert a == T.sample_configs(30) and a != T.sample_configs(30, seed=1)
    for c in a:
        assert 0.02 <= c["learning_rate"] <= 0.05 and c["num_leaves"] in (15, 31, 63, 127)
        assert c["min_child_samples"] in (20, 50, 100, 200)
        assert 0.5 <= c["colsample_bytree"] <= 0.9 and 0.6 <= c["subsample"] <= 1.0
        assert 0.1 <= c["reg_lambda"] <= 50 and c["subsample_freq"] == 1


def test_tune_returns_a_table_and_picks_the_best_mean_cv_auc(tmp_path: Path) -> None:
    apps = make_applicants(n=1500, seed=8)
    (X_tr, y_tr), _, _ = M.split(apps)
    X = F.build_preprocessor(X_tr).fit_transform(X_tr).astype(np.float32)
    lines: list[str] = []
    r = T.tune(X, y_tr, n_configs=2, n_splits=3, log=lines.append, max_trees=40)
    assert len(r["search"]) == 2 and len(lines) == 3
    assert len(r["search"][0]["fold_auc"]) == 3 and len(r["untuned"]["fold_auc"]) == 3
    best = max(r["search"], key=lambda t: t["cv_auc_mean"])
    assert r["best_config"] == best["config"]
    assert r["tuned_params"]["n_estimators"] == int(np.median(best["best_iteration"]))
    assert r["chosen_by_cv"] in ("tuned", "untuned")
    assert r["untuned"]["best_iteration"] == [T.UNTUNED_TREES] * 3


def test_tuning_main_writes_the_report_and_uses_no_test_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    apps = make_applicants(n=1200, seed=9)
    tables = {g: H.GROUPS[g][1](t) for g, t in make_history(apps).items()}
    seen: list[int] = []

    def fake_tune(X: np.ndarray, y: pd.Series, n: int) -> dict[str, Any]:
        seen.append(len(y))
        return {"chosen_by_cv": "untuned"}

    monkeypatch.setattr(M, "load_frame", lambda from_db=False: apps)
    monkeypatch.setattr(H, "history_table", lambda g, d=DATA_DIR: tables[g])
    monkeypatch.setattr(T, "tune", fake_tune)
    out = tmp_path / "t.json"
    T.main(n_configs=1, path=out)
    assert json.loads(out.read_text(encoding="utf-8")) == {"chosen_by_cv": "untuned"}
    assert seen == [int(len(apps) * 0.6)]  # only the train part reaches the search
    monkeypatch.setattr(M, "REPORTS_DIR", tmp_path)
    T.main(n_configs=1)
    assert (tmp_path / T.TUNING_PATH_NAME).exists()

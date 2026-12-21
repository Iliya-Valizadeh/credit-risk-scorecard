"""features_v2 on tiny hand-checked frames, plus the phase A ablation on synthetic data."""

import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import ablation_v2 as A
from credit_risk_scorecard import features as F
from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import model as M
from credit_risk_scorecard.synthetic import make_applicants, make_v2_inputs

NAN = np.nan


def con_with(**frames: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, df in frames.items():
        con.register(name, df)
    return con


def app_frame(**cols: list[float]) -> pd.DataFrame:
    """One or more applicants. Columns not given are missing for everyone."""
    n = len(next(iter(cols.values())))
    base = {c: [NAN] * n for c in V.TABLES["application"][1]}
    return pd.DataFrame({**base, **cols})


def test_app_domain_ratios_and_ext_source_summary() -> None:
    app = app_frame(
        SK_ID_CURR=[1, 2, 3],
        EXT_SOURCE_1=[0.2, NAN, NAN],
        EXT_SOURCE_2=[0.4, 0.5, NAN],
        EXT_SOURCE_3=[0.6, 0.7, NAN],
        AMT_CREDIT=[120000.0, 50000.0, 10.0],
        AMT_ANNUITY=[10000.0, 0.0, NAN],
        AMT_GOODS_PRICE=[90000.0, 50000.0, NAN],
        AMT_INCOME_TOTAL=[200000.0, 90000.0, 1.0],
        CNT_FAM_MEMBERS=[4.0, 3.0, 0.0],
        DAYS_BIRTH=[-10000.0, -20000.0, -1.0],
        DAYS_EMPLOYED=[-2000.0, V.DAYS_EMPLOYED_SENTINEL, -1.0],
        DAYS_ID_PUBLISH=[-1000.0, -4000.0, NAN],
        DAYS_LAST_PHONE_CHANGE=[-500.0, -100.0, NAN],
    )
    out = V.app_domain(con_with(application=app)).set_index("SK_ID_CURR")
    a, b, c = out.loc[1], out.loc[2], out.loc[3]
    assert a["APP_EXT_MEAN"] == pytest.approx(0.4)
    assert (a["APP_EXT_MIN"], a["APP_EXT_MAX"]) == (pytest.approx(0.2), pytest.approx(0.6))
    assert a["APP_EXT_STD"] == pytest.approx(0.2)
    assert a["APP_EXT_PRODUCT"] == pytest.approx(0.2 * 0.4 * 0.6)
    assert a["APP_EXT_N_MISSING"] == 0 and b["APP_EXT_N_MISSING"] == 1
    # with a score missing the product is missing, the mean uses what is there
    assert np.isnan(b["APP_EXT_PRODUCT"]) and b["APP_EXT_MEAN"] == pytest.approx(0.6)
    assert c["APP_EXT_N_MISSING"] == 3 and np.isnan(c["APP_EXT_MEAN"])
    assert a["APP_LOAN_TERM_MONTHS"] == pytest.approx(12)
    assert np.isnan(b["APP_LOAN_TERM_MONTHS"])  # zero annuity
    assert a["APP_GOODS_TO_CREDIT"] == pytest.approx(0.75)
    assert a["APP_EMPLOYED_TO_BIRTH"] == pytest.approx(0.2)
    assert np.isnan(b["APP_EMPLOYED_TO_BIRTH"])  # the 365243 sentinel is not a duration
    assert a["APP_INCOME_PER_PERSON"] == pytest.approx(50000)
    assert np.isnan(c["APP_INCOME_PER_PERSON"])  # no family members recorded
    assert a["APP_ID_PUBLISH_TO_BIRTH"] == pytest.approx(0.1)
    assert a["APP_PHONE_CHANGE_TO_BIRTH"] == pytest.approx(0.05)
    assert out.dtypes.map(str).eq("float32").all()


def test_app_domain_counts_documents_and_bureau_requests() -> None:
    docs = {f"FLAG_DOCUMENT_{i}": [0.0, 0.0] for i in range(2, 22)}
    docs["FLAG_DOCUMENT_3"] = [1.0, 0.0]
    docs["FLAG_DOCUMENT_8"] = [1.0, 0.0]
    docs["FLAG_DOCUMENT_21"] = [1.0, 0.0]
    app = app_frame(
        SK_ID_CURR=[1, 2],
        AMT_REQ_CREDIT_BUREAU_HOUR=[0.0, NAN],
        AMT_REQ_CREDIT_BUREAU_DAY=[1.0, NAN],
        AMT_REQ_CREDIT_BUREAU_WEEK=[0.0, NAN],
        AMT_REQ_CREDIT_BUREAU_MON=[2.0, NAN],
        AMT_REQ_CREDIT_BUREAU_QRT=[0.0, NAN],
        AMT_REQ_CREDIT_BUREAU_YEAR=[5.0, NAN],
        **docs,
    )
    out = V.app_domain(con_with(application=app)).set_index("SK_ID_CURR")
    assert out.loc[1, "APP_N_DOCUMENTS"] == 3 and out.loc[2, "APP_N_DOCUMENTS"] == 0
    assert out.loc[1, "APP_N_BUREAU_REQ_NONZERO"] == 3
    assert np.isnan(out.loc[2, "APP_N_BUREAU_REQ_NONZERO"])


def test_bureau_balance_late_share_worst_status_and_recency() -> None:
    bureau = pd.DataFrame({"SK_ID_CURR": [7, 7, 8], "SK_ID_BUREAU": [100, 101, 102]})
    bb = pd.DataFrame(
        {
            "SK_ID_BUREAU": [100] * 4 + [101] * 2 + [102],
            "MONTHS_BALANCE": [0, -1, -2, -3, 0, -5, 0],
            "STATUS": ["0", "2", "C", "1", "C", "X", "C"],
        }
    )
    out = V.bureau_balance(con_with(bureau=bureau, bureau_balance=bb)).set_index("SK_ID_CURR")
    s = out.loc[7]
    # loan 100: 4 months, 2 late (-1 and -3), worst 2, last late 1 month ago.
    # loan 101: 2 months, none late, no numeric status.
    assert s["BB_N_LOANS"] == 2
    assert (s["BB_MONTHS_MEAN"], s["BB_MONTHS_MAX"]) == (3, 4)
    assert (s["BB_LATE_SHARE_MEAN"], s["BB_LATE_SHARE_MAX"]) == (0.25, 0.5)
    assert (s["BB_WORST_STATUS_MEAN"], s["BB_WORST_STATUS_MAX"]) == (2, 2)
    assert s["BB_MONTHS_SINCE_LATE_MAX"] == 1 and s["BB_MONTHS_SINCE_LATE_MIN"] == 1
    assert np.isnan(out.loc[8, "BB_MONTHS_SINCE_LATE_MEAN"])  # never late
    assert out.loc[8, "BB_LATE_SHARE_MAX"] == 0


def test_pos_cash_dpd_stats_and_last_12_months() -> None:
    pos = pd.DataFrame(
        {
            "SK_ID_PREV": [1, 1, 1, 2, 2],
            "SK_ID_CURR": [5, 5, 5, 5, 5],
            "MONTHS_BALANCE": [-30, -11, -1, -20, -2],
            "NAME_CONTRACT_STATUS": ["Active", "Active", "Completed", "Active", "Active"],
            "SK_DPD": [10, 0, 0, 0, 20],
            "SK_DPD_DEF": [10, 0, 0, 0, 0],
        }
    )
    out = V.pos_cash(con_with(pos_cash=pos)).set_index("SK_ID_CURR").loc[5]
    assert out["POS_N_MONTHS"] == 5 and out["POS_N_MONTHS_L12"] == 3
    assert (out["POS_DPD_MEAN"], out["POS_DPD_MAX"]) == (6, 20)
    assert (out["POS_DPD_DEF_MEAN"], out["POS_DPD_DEF_MAX"]) == (2, 10)
    assert out["POS_DPD_SHARE"] == pytest.approx(2 / 5)
    # months -11, -1, -2 only: dpd 0, 0, 20
    assert out["POS_DPD_MEAN_L12"] == pytest.approx(20 / 3)
    assert out["POS_DPD_MAX_L12"] == 20 and out["POS_DPD_DEF_MAX_L12"] == 0
    assert out["POS_DPD_SHARE_L12"] == pytest.approx(1 / 3)
    assert out["POS_COMPLETED_SHARE"] == 0.5  # contract 1 completed, contract 2 not


def test_credit_card_utilisation_drawings_and_payment_to_minimum() -> None:
    card = pd.DataFrame(
        {
            "SK_ID_CURR": [3, 3, 3, 4],
            "MONTHS_BALANCE": [-10, -5, -1, -2],
            "AMT_BALANCE": [10000.0, 50000.0, 25000.0, 100.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [100000.0, 100000.0, 50000.0, 0.0],
            "AMT_DRAWINGS_CURRENT": [0.0, 3000.0, 3000.0, 0.0],
            "CNT_DRAWINGS_CURRENT": [0.0, 1.0, 2.0, 0.0],
            "AMT_INST_MIN_REGULARITY": [1000.0, 1000.0, 2000.0, 0.0],
            "AMT_PAYMENT_TOTAL_CURRENT": [1000.0, 3000.0, 1000.0, 50.0],
            "SK_DPD": [0, 0, 9, 0],
            "SK_DPD_DEF": [0, 0, 3, 0],
        }
    )
    out = V.credit_card(con_with(credit_card=card)).set_index("SK_ID_CURR")
    a = out.loc[3]
    assert a["CC_N_MONTHS"] == 3
    assert a["CC_UTIL_MEAN"] == pytest.approx((0.1 + 0.5 + 0.5) / 3)
    assert a["CC_UTIL_MAX"] == pytest.approx(0.5)
    assert a["CC_UTIL_MEAN_L6"] == pytest.approx(0.5)  # months -5 and -1
    assert a["CC_DRAWN_PER_MONTH"] == pytest.approx(2000)
    assert a["CC_DRAWINGS_PER_MONTH"] == pytest.approx(1)
    assert a["CC_PAY_TO_MIN_MEAN"] == pytest.approx((1 + 3 + 0.5) / 3)
    assert (a["CC_DPD_MAX"], a["CC_DPD_DEF_MAX"]) == (9, 3)
    assert a["CC_DPD_SHARE"] == pytest.approx(1 / 3)
    assert np.isnan(out.loc[4, "CC_UTIL_MEAN"])  # a zero limit gives no utilisation
    assert np.isnan(out.loc[4, "CC_PAY_TO_MIN_MEAN"])  # nor a zero minimum


def recent_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    inst = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1, 1],
            # the first two are due within a year, the third is two years back
            "DAYS_INSTALMENT": [-10.0, -100.0, -700.0, -20.0, -30.0],
            "DAYS_ENTRY_PAYMENT": [-5.0, -100.0, -690.0, NAN, -40.0],
            "AMT_INSTALMENT": [100.0, 100.0, 100.0, 100.0, 100.0],
            "AMT_PAYMENT": [100.0, 50.0, 100.0, NAN, 100.0],
        }
    )
    prev = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1, 2],
            "NAME_CONTRACT_STATUS": ["Approved", "Approved", "Refused", "Refused", "Canceled"],
            "DAYS_DECISION": [-100.0, -900.0, -300.0, -1000.0, -5.0],
            "AMT_ANNUITY": [1100.0, 1000.0, NAN, NAN, 10.0],
            "AMT_CREDIT": [10000.0, 10000.0, 5000.0, 5000.0, 10.0],
            "CNT_PAYMENT": [12.0, 24.0, NAN, NAN, 1.0],
        }
    )
    return inst, prev


def test_recent_history_installments_in_the_last_year() -> None:
    inst, prev = recent_inputs()
    out = V.recent_history(con_with(installments=inst, previous=prev)).set_index("SK_ID_CURR")
    a = out.loc[1]
    # in the window: rows 1, 2, 4, 5. Row 4 was never paid, so it is out of the lateness
    # numbers. Late: row 1 is 5 days late, row 2 is on time, row 5 is early (0).
    assert a["INST365_N"] == 4
    assert a["INST365_SHARE_LATE"] == pytest.approx(1 / 3)
    assert a["INST365_DAYS_LATE_MEAN"] == pytest.approx(5 / 3)
    # underpaid: row 2 (50 of 100) and row 4 (nothing paid)
    assert a["INST365_SHARE_UNDERPAID"] == pytest.approx(0.5)


def test_recent_history_previous_applications_by_decision() -> None:
    inst, prev = recent_inputs()
    out = V.recent_history(con_with(installments=inst, previous=prev)).set_index("SK_ID_CURR")
    a = out.loc[1]
    assert (a["PREVR_N_APPROVED_2Y"], a["PREVR_N_REFUSED_2Y"]) == (1, 1)
    assert a["PREVR_REFUSED_SHARE_2Y"] == pytest.approx(0.5)
    # rate: 1100 * 12 / 10000 - 1 = 0.32 and 1000 * 24 / 10000 - 1 = 1.4
    assert a["PREVR_RATE_APPROVED_MEAN"] == pytest.approx((0.32 + 1.4) / 2)
    assert a["PREVR_RATE_APPROVED_MAX"] == pytest.approx(1.4)
    assert (a["PREVR_DAYS_SINCE_APPROVED"], a["PREVR_DAYS_SINCE_REFUSED"]) == (100, 300)
    # applicant 2 has only a cancelled application, and no instalments at all
    b = out.loc[2]
    assert b["PREVR_N_APPROVED_2Y"] == 0 and np.isnan(b["PREVR_RATE_APPROVED_MEAN"])
    assert b["PREVR_REFUSED_SHARE_2Y"] == 0 and np.isnan(b["INST365_N"])


def test_no_family_selects_target() -> None:
    for sql in V.QUERIES.values():
        assert not re.search(r"target", sql, re.IGNORECASE)
    for _csv, cols in V.TABLES.values():
        assert "TARGET" not in cols


def test_families_run_on_frames_that_have_no_target_column() -> None:
    """A family that asked for TARGET would raise here, because no table has it."""
    inputs = make_v2_inputs(make_applicants(200))
    assert "TARGET" in inputs["application_train.csv"].columns
    app = inputs["application_train.csv"].drop(columns="TARGET")
    con = con_with(
        application=app,
        bureau=inputs["bureau.csv"],
        bureau_balance=inputs["bureau_balance.csv"],
        pos_cash=inputs["POS_CASH_balance.csv"],
        credit_card=inputs["credit_card_balance.csv"],
        installments=inputs["installments_payments.csv"],
        previous=inputs["previous_application.csv"],
    )
    for name, fn in V.FAMILY_FUNCTIONS.items():
        out = fn(con)
        assert "TARGET" not in out.columns and V.ID_COL in out.columns, name
        assert out[V.ID_COL].is_unique and len(out) > 0, name
        assert out.drop(columns=V.ID_COL).dtypes.map(str).eq("float32").all(), name
        assert not np.isinf(out.drop(columns=V.ID_COL).to_numpy()).any(), name
    assert list(V.QUERIES) == list(V.FAMILIES)


def test_attach_fills_counts_with_zero_and_keeps_the_order_of_the_ids() -> None:
    fam = pd.DataFrame(
        {"SK_ID_CURR": [1, 3], "CC_N_MONTHS": [4.0, 2.0], "CC_UTIL_MEAN": [0.3, 0.9]}
    )
    out = V.attach(pd.Series([3, 2, 1]), fam)
    assert out["CC_N_MONTHS"].tolist() == [2, 0, 4]
    assert out["CC_UTIL_MEAN"].isna().tolist() == [False, True, False]
    assert out["CC_UTIL_MEAN"].iloc[0] == pytest.approx(0.9)


def write_inputs(tmp_path: Path, n: int = 400) -> pd.DataFrame:
    inputs = make_v2_inputs(make_applicants(n))
    for name, df in inputs.items():
        df.to_csv(tmp_path / name, index=False)
    return inputs["application_train.csv"]


def test_build_all_reads_the_csvs_and_writes_float32_parquet(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    write_inputs(data)
    out_dir = tmp_path / "features"
    cols = V.build_all(data, out_dir, log=lambda s: None)
    assert set(cols) == set(V.FAMILIES)
    for name in V.FAMILIES:
        got = V.read_family(name, out_dir)
        assert list(got.columns) == [V.ID_COL, *cols[name]]
        assert got.drop(columns=V.ID_COL).dtypes.map(str).eq("float32").all()
    assert (tmp_path / ".duckdb_tmp").exists()


def test_train_part_matches_model_split_in_rows_and_order(tmp_path: Path) -> None:
    apps = write_inputs(tmp_path)
    (X_tr, y_tr), _, _ = M.split(apps)
    X, y = A.load_train_part(tmp_path)
    assert X.index.tolist() == X_tr.index.tolist()
    assert y.tolist() == y_tr.tolist()
    pd.testing.assert_frame_equal(X, X_tr[X.columns])
    assert "TARGET" not in X.columns and F.ID_COL in X.columns


def test_free_ram_is_a_positive_number_or_none() -> None:
    free = A.free_ram_mb()
    assert free is None or free > 0


def small_blocks(n: int = 600, seed: int = 0) -> tuple[A.Blocks, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    y = (signal + rng.normal(size=n) > 1.0).astype(int)
    blocks: A.Blocks = {
        A.CURRENT: (["a", "b"], np.c_[signal, rng.normal(size=n)].astype(np.float32)),
        "app_domain": (["c"], rng.normal(size=(n, 1)).astype(np.float32)),
        "pos_cash": (["d", "dead"], np.c_[rng.normal(size=n), np.zeros(n)].astype(np.float32)),
    }
    return blocks, y, np.arange(n) + 100


TUNED = {"learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10, "n_estimators": 50}


def test_run_gives_cumulative_arms_leave_one_out_and_a_pruning_check(tmp_path: Path) -> None:
    blocks, y, ids = small_blocks()
    logs: list[str] = []
    ckpt = tmp_path / "ckpt.json"
    r = A.run(
        blocks, y, ids, TUNED, tmp_path / "oof.parquet", n_splits=3, max_trees=30,
        stopping_rounds=5, log=logs.append, checkpoint=ckpt,
    )  # fmt: skip
    assert [a["arm"] for a in r["arms"]] == [A.CURRENT, "+ app_domain", "+ pos_cash"]
    assert [a["n_features"] for a in r["arms"]] == [2, 3, 5]
    assert [x["dropped"] for x in r["leave_one_family_out"]] == ["app_domain", "pos_cash"]
    assert r["leave_one_family_out"][1]["n_features"] == 3
    for a in r["arms"]:
        assert len(a["fold_roc_auc"]) == 3 and a["cv_roc_auc_sd"] >= 0
        assert 0.5 < a["cv_roc_auc_mean"] <= 1 and a["cv_pr_auc_mean"] > 0
    assert r["families"]["pos_cash"] == ["d", "dead"]
    # the all-zero column never gains, so it is the one the pruning check drops
    assert r["pruning"]["dropped_features"] == ["dead"]
    assert r["pruning"]["arm"]["n_features"] == 4
    assert r["pruning"]["kept"] == (
        r["pruning"]["arm"]["cv_roc_auc_mean"] >= r["pruning"]["full_cv_roc_auc_mean"]
    )
    oof = V.read_table(tmp_path / "oof.parquet")
    assert oof[V.ID_COL].tolist() == ids.tolist() and oof["oof"].between(0, 1).all()
    assert oof["TARGET"].tolist() == y.tolist()
    assert sorted(oof["fold"].unique()) == [0, 1, 2]
    json.dumps(r)  # no arrays left in the result
    # a second run reuses the checkpoint for everything except the full arm
    logs.clear()
    A.run(
        blocks, y, ids, TUNED, tmp_path / "oof.parquet", n_splits=3, max_trees=30,
        stopping_rounds=5, log=logs.append, checkpoint=ckpt,
    )  # fmt: skip
    assert sum("from checkpoint" in s for s in logs) >= 3


def test_run_without_a_zero_gain_feature_skips_pruning(tmp_path: Path) -> None:
    blocks, y, ids = small_blocks()
    blocks["pos_cash"] = (["d"], blocks["pos_cash"][1][:, :1])
    r = A.run(
        blocks, y, ids, TUNED, tmp_path / "oof.parquet", n_splits=2, max_trees=20,
        stopping_rounds=5, log=lambda s: None,
    )  # fmt: skip
    assert r["pruning"]["n_dropped"] == 0 and r["pruning"]["arm"] is None
    assert r["pruning"]["kept"] is False


def test_main_runs_end_to_end_on_synthetic_csvs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    write_inputs(data, 600)
    out_dir, reports = tmp_path / "features", tmp_path / "reports"
    reports.mkdir()
    (reports / "history_tuning.json").write_text(json.dumps({"tuned_params": TUNED}), "utf-8")
    V.build_all(data, out_dir, log=lambda s: None)
    A.main(data, out_dir, reports, n_splits=2, max_trees=20)
    out = json.loads((reports / A.REPORT_NAME).read_text(encoding="utf-8"))
    assert len(out["arms"]) == 6 and len(out["leave_one_family_out"]) == 5
    assert out["n_rows"] == 360 and out["total_runtime_seconds"] >= 0
    assert set(out["families"]) == {A.CURRENT, *V.FAMILIES}
    assert (out_dir / A.OOF_NAME).exists() and (out_dir / "hist_bureau.parquet").exists()
    assert "[saved]" in capsys.readouterr().out

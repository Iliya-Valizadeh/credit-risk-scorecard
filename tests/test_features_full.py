"""Unit tests for features_full: SQL aggregates, cross ratios, native encoding and leak checks."""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard.synthetic import make_applicants

NAN = np.nan


def _con(**frames: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, df in frames.items():
        con.register(name, df)
    return con


def test_no_target_or_gender_in_sql_or_table_schemas() -> None:
    for name, sql in FF.QUERIES.items():
        assert not re.search(r"\bTARGET\b", sql, re.I), f"TARGET in {name}"
        assert not re.search(r"\bCODE_GENDER\b", sql, re.I), f"CODE_GENDER in {name}"
    for view, (_, cols) in FF.TABLES.items():
        assert "TARGET" not in cols, f"TARGET in {view}"
        assert "CODE_GENDER" not in cols, f"CODE_GENDER in {view}"


def test_build_all_and_attach_on_synthetic_csvs(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "features"
    data_dir.mkdir()
    tables = full_synthetic_tables(n=100, seed=11)
    for fname, df in tables.items():
        df.to_csv(data_dir / fname, index=False)

    logs: list[str] = []
    cols = FF.build_all(data_dir=data_dir, out_dir=out_dir, log=logs.append)
    assert set(cols) == set(FF.ALL_FAMILIES)
    assert len(logs) == len(FF.ALL_FAMILIES)

    ids = tables["application_train.csv"]["SK_ID_CURR"]
    for fam in FF.ALL_FAMILIES:
        p = FF.family_path(fam, out_dir)
        assert p.exists()
        tbl = FF.read_family(fam, out_dir)
        assert tbl[FF.ID_COL].is_unique
        assert tbl.drop(columns=FF.ID_COL).dtypes.map(str).eq("float32").all()
        att = FF.attach(ids, tbl)
        assert len(att) == len(ids)
        for c in att.columns.intersection(list(FF.COUNT_COLUMNS)):
            assert not att[c].isna().any()


def test_app_ratios_and_sentinel_handling() -> None:
    tables = full_synthetic_tables(n=10, seed=3)
    app = tables["application_train.csv"].drop(columns=["TARGET", "CODE_GENDER"]).copy()
    app.loc[0, "DAYS_EMPLOYED"] = FF.DAYS_SENTINEL
    app.loc[0, "EXT_SOURCE_1"] = 0.2
    app.loc[0, "EXT_SOURCE_2"] = 0.4
    app.loc[0, "EXT_SOURCE_3"] = 0.6
    out = FF.run_query(_con(application=app), FF.APP_RATIOS_SQL).set_index("SK_ID_CURR")
    r0 = out.loc[app.loc[0, "SK_ID_CURR"]]
    assert r0["AF_EMPLOYED_IS_SENTINEL"] == 1.0
    assert np.isnan(r0["AF_EMPLOYED_TO_BIRTH"])
    assert r0["AF_EXT_MEAN"] == pytest.approx(0.4)
    assert r0["AF_EXT_PROD_123"] == pytest.approx(0.048)
    assert r0["AF_EXT_PROD_23"] == pytest.approx(0.24)


def test_encode_application_native_keeps_nans_and_drops_excluded() -> None:
    app = make_applicants(n=60, seed=5)
    X_tr = app.iloc[:40].drop(columns=["TARGET"]).copy()
    X_te = app.iloc[40:].drop(columns=["TARGET"]).copy()
    names, [M_tr, M_te] = FF.encode_application_native(X_tr, (X_te,))
    assert not any("CODE_GENDER" in n for n in names)
    assert not any("SK_ID_CURR" in n for n in names)
    assert "num__APP_RAW_N_MISSING" in names
    assert M_tr.dtype == np.float32 and M_te.dtype == np.float32
    assert M_tr.shape == (40, len(names)) and M_te.shape == (20, len(names))
    # EXT_SOURCE_2 has NaNs in synthetic data and must stay NaN (no median fill)
    ext_i = names.index("num__EXT_SOURCE_2")
    assert np.isnan(M_tr[:, ext_i]).any()

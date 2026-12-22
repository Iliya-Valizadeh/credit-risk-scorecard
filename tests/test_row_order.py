"""The order of the rows in the raw files must not change any feature.

Two loans on the same day used to make "the last loan" a random pick, so two builds of the
same data gave different columns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import implied_rate as R
from credit_risk_scorecard import loan_level as L


@pytest.fixture(scope="module")
def two_orders(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The same tables twice, the second time shuffled. Days are coarse, so ties are common."""
    first = tmp_path_factory.mktemp("a") / "data"
    second = tmp_path_factory.mktemp("b") / "data"
    for folder in (first, second):
        folder.mkdir()
    for name, df in full_synthetic_tables(n=200).items():
        if name == "previous_application.csv":
            df["DAYS_DECISION"] = (df["DAYS_DECISION"] // 400) * 400
        if name == "application_train.csv":
            df["NAME_CONTRACT_TYPE"] = "Cash loans"
        if name in ("POS_CASH_balance.csv", "credit_card_balance.csv"):  # like the real files
            df = df.drop_duplicates(["SK_ID_PREV", "MONTHS_BALANCE"])
        df.to_csv(first / name, index=False)
        df.sample(frac=1, random_state=5).to_csv(second / name, index=False)
    return first, second


def same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    a, b = (t.sort_values(FF.ID_COL).reset_index(drop=True) for t in (a, b))
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        x, y = a[c].to_numpy(np.float64), b[c].to_numpy(np.float64)
        assert np.allclose(x, y, rtol=1e-5, atol=1e-6, equal_nan=True), c


@pytest.mark.parametrize("family", FF.ALL_FAMILIES)
def test_families_do_not_depend_on_row_order(
    two_orders: tuple[Path, Path], family: str, tmp_path: Path
) -> None:
    built = []
    for i, folder in enumerate(two_orders):
        out = tmp_path / str(i)
        out.mkdir()
        needs = FF.ALL_FAMILIES if family == "cross_ratios" else (family,)
        FF.build_all(folder, out, families=needs, log=lambda _: None)
        built.append(FF.read_family(family, out))
    same(*built)


def test_loans_and_rates_do_not_depend_on_row_order(two_orders: tuple[Path, Path]) -> None:
    same(*(R.build_rates(folder) for folder in two_orders))
    for source in L.SOURCES:
        a, b = (L.build_loans(source, folder) for folder in two_orders)
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))

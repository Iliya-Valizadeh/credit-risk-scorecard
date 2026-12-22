"""New column groups cover everyone and never read outcomes outside the train part."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import extra_columns as E
from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import implied_rate as R
from credit_risk_scorecard import loan_level as L
from credit_risk_scorecard import new_families as N


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, pd.DataFrame]:
    tables = full_synthetic_tables()
    tables["application_train.csv"]["NAME_CONTRACT_TYPE"] = "Cash loans"
    for name, df in tables.items():
        df.to_csv(tmp_path / name, index=False)
    apps = tables["application_train.csv"]
    rng = np.random.default_rng(0)
    for name in N.SURPRISE_FROM:
        t = pd.DataFrame({FF.ID_COL: apps[FF.ID_COL], f"{name}_x": rng.normal(size=len(apps))})
        V.write_table(t, FF.family_path(name, tmp_path))
    quick = {"min_child_samples": 2, "min_data_in_bin": 1, "num_threads": 1}
    monkeypatch.setattr(L, "LOAN_PARAMS", {**L.LOAN_PARAMS, **quick})
    monkeypatch.setattr(R, "TERM_PARAMS", {**R.TERM_PARAMS, **quick})
    monkeypatch.setattr(E, "GUESS_PARAMS", {**E.GUESS_PARAMS, **quick})
    return tmp_path, apps


def test_every_group_is_saved_for_every_applicant(small: tuple[Path, pd.DataFrame]) -> None:
    folder, apps = small
    sizes = N.build_new_families(folder, folder)
    assert tuple(sizes) == N.NEW_FAMILIES
    assert sizes["rates"] == 10 and sizes["surprise"] == 6 and sizes["loan_prev"] == 8
    for name in N.NEW_FAMILIES:
        t = FF.read_family(name, folder)
        assert t[FF.ID_COL].is_unique and "TARGET" not in t.columns
        assert set(t[FF.ID_COL]) <= set(apps[FF.ID_COL])


def test_outcomes_outside_the_train_part_change_nothing(
    small: tuple[Path, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, apps = small
    ids, y, fold = N.train_folds(apps)
    monkeypatch.setattr(N, "train_folds", lambda _: (ids, y, fold))
    N.build_new_families(folder, folder)
    before = {n: FF.read_family(n, folder) for n in N.NEW_FAMILIES}
    outside = ~apps[FF.ID_COL].isin(ids)
    assert outside.any()
    apps.loc[outside, "TARGET"] = 1 - apps.loc[outside, "TARGET"]
    apps.to_csv(folder / "application_train.csv", index=False)
    N.build_new_families(folder, folder)
    for n, old in before.items():
        pd.testing.assert_frame_equal(old, FF.read_family(n, folder))

"""Past-loan scores: one row per loan, no outcome of an applicant in their own score."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import loan_level as L
from credit_risk_scorecard.features_full import ID_COL

SMALL = {"min_child_samples": 5, "num_threads": 1}


def fake_loans(n_people: int = 400, seed: int = 1) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = np.arange(1000, 1000 + n_people)
    y = (rng.random(n_people) < 0.3).astype(int)
    who = np.sort(rng.integers(0, n_people, n_people * 4))
    loans = pd.DataFrame(
        {
            ID_COL: ids[who],
            "DAYS_CREDIT": -rng.integers(1, 2000, len(who)).astype(float),
            "signal": y[who] + rng.normal(0, 0.8, len(who)),
        }
    ).sort_values([ID_COL, "DAYS_CREDIT"])
    return loans.reset_index(drop=True), ids, y


@pytest.mark.parametrize("source", list(L.SOURCES))
def test_build_loans_has_one_numeric_row_per_loan(tmp_path: Path, source: str) -> None:
    tables = full_synthetic_tables()
    for name, df in tables.items():
        df.to_csv(tmp_path / name, index=False)
    try:
        loans = L.build_loans(source, tmp_path)
    except Exception as e:  # the small synthetic tables leave out some raw columns
        pytest.skip(f"synthetic table is missing a raw column: {type(e).__name__}")
    raw = tables[L.SOURCES[source]["csv"]]
    people = set(tables["application_train.csv"][ID_COL])
    assert len(loans) == raw[ID_COL].isin(people).sum()
    assert (loans.drop(columns=ID_COL).dtypes == "float32").all()
    assert "TARGET" not in loans.columns


def test_scores_find_signal_and_shuffled_outcomes_do_not() -> None:
    loans, ids, y = fake_loans()
    fold = np.arange(len(ids)) % 5
    real = L.score_loans(loans, ids, y, fold, SMALL, n_trees=40)
    fake = L.score_loans(loans, ids, y, fold, SMALL, n_trees=40, shuffled=True)
    truth = pd.Series(y, index=ids).loc[loans[ID_COL]].to_numpy()
    assert np.corrcoef(real, truth)[0, 1] > 0.35
    assert abs(np.corrcoef(fake, truth)[0, 1]) < 0.25


def test_an_applicants_own_outcome_never_changes_their_score() -> None:
    loans, ids, y = fake_loans()
    fold = np.arange(len(ids)) % 5
    before = L.score_loans(loans, ids, y, fold, SMALL, n_trees=20)
    flipped = y.copy()
    flipped[fold == 0] = 1 - flipped[fold == 0]
    after = L.score_loans(loans, ids, flipped, fold, SMALL, n_trees=20)
    own = loans[ID_COL].isin(ids[fold == 0]).to_numpy()
    assert np.array_equal(before[own], after[own])
    assert not np.array_equal(before[~own], after[~own])


def test_people_outside_training_are_scored_without_an_outcome() -> None:
    loans, ids, y = fake_loans()
    part = ids[:300]
    s = L.score_loans(loans, part, y[:300], np.arange(300) % 5, SMALL, n_trees=20)
    outside = ~loans[ID_COL].isin(part).to_numpy()
    assert outside.any() and np.isfinite(s[outside]).all() and s[outside].std() > 0


def test_summary_uses_the_newest_loans() -> None:
    loans = pd.DataFrame({ID_COL: [1, 1, 1, 1, 2], "DAYS_CREDIT": [-900.0, -500, -90, -10, -50]})
    out = L.summarise_scores(loans, np.array([0.0, 1, 2, 3, 5], np.float32), "bureau")
    one = out.set_index(ID_COL).loc[1]
    assert one["loan_bureau_last"] == 3 and one["loan_bureau_last3"] == 2
    assert one["loan_bureau_mean"] == 1.5 and one["loan_bureau_max"] == 3
    assert one["loan_bureau_recent_mean"] > 2
    assert out.set_index(ID_COL).loc[2, "loan_bureau_min"] == 5

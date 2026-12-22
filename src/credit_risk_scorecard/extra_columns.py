"""Two small groups of columns that passed the quick check.

Cohort history: how often people with the same job, or with the same kind of loan, missed
payments. It uses past outcomes, so a training applicant's own fold is always left out,
and small cohorts are pulled toward the overall rate.

Outside score surprise: the three outside credit scores are strong, but often missing. A
model guesses each one from the rest of the file. The guess fills the gap, and the
distance between the real score and the guess shows what the outside agency knows that
this file does not. No repayment outcome is used for it.

Gender is not used in either group.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

SCORES = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
COHORTS: dict[str, tuple[str, ...]] = {
    "cohort_job": ("ORGANIZATION_TYPE", "OCCUPATION_TYPE", "NAME_INCOME_TYPE"),
    "cohort_loan": ("loan_months", "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE"),
}
PULL = 30  # a cohort of 30 people counts half its own rate and half the overall one
GUESS_PARAMS: dict[str, Any] = {
    "objective": "l2",
    "learning_rate": 0.1,
    "num_leaves": 31,
    "feature_fraction": 0.4,
    "max_bin": 63,
    "num_threads": 4,
    "seed": 42,
    "verbose": -1,
}


def cohort_keys(applications: pd.DataFrame) -> pd.DataFrame:
    """One text key per cohort. Missing values form their own cohort."""
    months = (applications["AMT_CREDIT"] / applications["AMT_ANNUITY"]).round()
    d = applications.assign(loan_months=months)
    keys = {}
    for name, cols in COHORTS.items():
        key = pd.Series("", index=d.index)
        for c in cols:
            key = key + "|" + d[c].astype("object").where(d[c].notna(), "none").astype(str)
        keys[name] = key
    return pd.DataFrame(keys)


def _rate(keys: pd.Series, y: np.ndarray, wanted: pd.Series) -> np.ndarray:
    overall = float(y.mean())
    g = pd.Series(y, index=keys.to_numpy()).groupby(level=0)
    rate = (g.sum() + PULL * overall) / (g.size() + PULL)
    return np.asarray(wanted.map(rate).fillna(overall), dtype=np.float64)


def cohort_train(keys: pd.DataFrame, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Cohort rates for training applicants, each from the other folds only."""
    out = np.zeros(keys.shape)
    for k in np.unique(fold):
        own = fold == k
        for j, c in enumerate(keys.columns):
            out[own, j] = _rate(keys.loc[~own, c], y[~own], keys.loc[own, c])
    return out.astype(np.float32)


def cohort_new(keys: pd.DataFrame, y: np.ndarray, new_keys: pd.DataFrame) -> np.ndarray:
    """Cohort rates for new applicants, from all training applicants."""
    cols = [_rate(keys[c], y, new_keys[c]) for c in keys.columns]
    return np.column_stack(cols).astype(np.float32)


def score_surprise(
    X: np.ndarray, scores: pd.DataFrame, fold: np.ndarray, n_trees: int = 200
) -> np.ndarray:
    """A guess and a gap for each outside score. A person is never in their own guess model.

    Fold -1 marks people outside the train part. Their guess comes from a model fitted on
    the whole train part, and they never help to fit any guess.
    """
    cols = []
    for name in SCORES:
        real = scores[name].to_numpy(dtype=np.float64)
        others = scores[[s for s in SCORES if s != name]].to_numpy(dtype=np.float32)
        Z = np.column_stack([X, others]).astype(np.float32)
        guess = np.zeros(len(real))
        for k in np.unique(fold):
            use = (fold != k) & (fold >= 0) & ~np.isnan(real)
            model = lgb.train(GUESS_PARAMS, lgb.Dataset(Z[use], real[use]), n_trees)
            guess[fold == k] = model.predict(Z[fold == k])
        cols += [guess, real - guess]
    return np.column_stack(cols).astype(np.float32)

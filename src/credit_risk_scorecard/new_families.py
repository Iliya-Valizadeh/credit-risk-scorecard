"""Save the new column groups as tables for every applicant.

The final scoring code reads one table per group, so each new group is saved in the same
form as the older ones. Outcomes of the train part are the only ones ever read. People in
the calibration and test parts get the average of the fold models, or a model fitted on
the whole train part, and their own outcomes are never loaded into this file.

    python -m credit_risk_scorecard.new_families
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import extra_columns as E
from . import features_full as FF
from . import features_v2 as V
from . import implied_rate as R
from . import loan_level as L
from . import model as M
from .config import DATA_DIR, RANDOM_STATE

NEW_FAMILIES = ("loan_prev", "loan_bureau", "rates", "surprise")
SURPRISE_FROM = ("bureau_full", "previous_full")


def train_folds(applications: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applicant ids, outcomes and fold numbers of the train part, in the usual split."""
    (X_tr, y_tr), _, _ = M.split(applications)
    y = y_tr.to_numpy()
    fold = np.zeros(len(y), dtype=np.int64)
    folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    for k, (_, va) in enumerate(folds.split(np.zeros(len(y)), y)):
        fold[va] = k
    return X_tr[FF.ID_COL].to_numpy(), y, fold


def surprise_table(
    applications: pd.DataFrame, ids: np.ndarray, fold: np.ndarray, out_dir: Path
) -> pd.DataFrame:
    """Score guesses for everyone, from application numbers and the two largest families."""
    everyone = applications[FF.ID_COL]
    where = pd.Series(fold, index=ids).reindex(everyone.to_numpy()).fillna(-1)
    drop = [FF.ID_COL, "TARGET", *E.SCORES]
    numbers = applications.drop(columns=drop).select_dtypes("number").to_numpy(np.float32)
    blocks = [numbers]
    for name in SURPRISE_FROM:
        blocks.append(FF.attach(everyone, FF.read_family(name, out_dir)).to_numpy(np.float32))
    values = E.score_surprise(
        np.hstack(blocks), applications[list(E.SCORES)], where.to_numpy(dtype=np.int64)
    )
    cols = [f"{kind}_{s.lower()}" for s in E.SCORES for kind in ("guess", "gap")]
    out = pd.DataFrame(values, columns=cols)
    out.insert(0, FF.ID_COL, everyone.to_numpy())
    return out


def build_new_families(
    data_dir: Path = DATA_DIR,
    out_dir: Path = FF.FEATURES_DIR,
    names: tuple[str, ...] = NEW_FAMILIES,
) -> dict[str, int]:
    """Write one table per group and return the number of columns in each."""
    applications = pd.read_csv(data_dir / "application_train.csv")
    ids, y, fold = train_folds(applications)
    sizes = {}
    for name in names:
        if name == "rates":
            table = R.build_rates(data_dir)
        elif name == "surprise":
            table = surprise_table(applications, ids, fold, out_dir)
        else:
            source = name.removeprefix("loan_")
            loans = L.build_loans(source, data_dir)
            table = L.summarise_scores(loans, L.score_loans(loans, ids, y, fold), source)
            del loans
        V.write_table(table, FF.family_path(name, out_dir))
        sizes[name] = table.shape[1] - 1
        print(f"{name}: {len(table):,} applicants, {sizes[name]} columns", flush=True)
        del table
        gc.collect()
    return sizes


if __name__ == "__main__":  # pragma: no cover
    build_new_families()

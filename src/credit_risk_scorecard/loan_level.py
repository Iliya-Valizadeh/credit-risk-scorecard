"""Score every past loan on its own, then combine the scores for each applicant.

Averaging a person's past loans treats an old, small, repaid loan like a recent, refused
one. Here a model first looks at each past loan alone and learns which kinds of loan go
with a missed payment on the current one. The loan scores are then summarised per person.
The idea comes from the 17th place Home Credit solution (github.com/NoxMoon).

How leakage is kept out:
  - the folds are made over applicants, so all loans of one person stay together
  - a training applicant is only scored by models that never saw that applicant's outcome
  - the number of trees is fixed up front, so no outcome decides when to stop
  - applicants outside the training part get the average of the fold models
`shuffled=True` trains on shuffled outcomes. Its features must add nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import DATA_DIR
from .features_full import DAYS_SENTINEL, ID_COL, MEMORY_LIMIT, connect

N_TREES = 350
LOAN_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 200,
    "feature_fraction": 0.4,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "max_bin": 63,
    "num_threads": 4,
    "verbose": -1,
}

_NULL_DAYS = ", ".join(
    f"NULLIF({c}, {DAYS_SENTINEL}) AS {c}"
    for c in (
        "DAYS_FIRST_DRAWING",
        "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION",
        "DAYS_LAST_DUE",
        "DAYS_TERMINATION",
    )
)

# One row per past Home Credit application, with how that loan was then paid.
PREVIOUS_LOANS_SQL = f"""
WITH inst AS (
    SELECT SK_ID_PREV,
        COUNT(*) AS inst_n,
        AVG(CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0 END) AS inst_late_share,
        MAX(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT) AS inst_days_late_max,
        AVG(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT) AS inst_days_late_mean,
        AVG(CASE WHEN DAYS_INSTALMENT > -365 THEN DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT END)
            AS inst_days_late_last_year,
        SUM(AMT_PAYMENT) / NULLIF(SUM(AMT_INSTALMENT), 0) AS inst_paid_ratio,
        SUM(CASE WHEN AMT_PAYMENT < AMT_INSTALMENT THEN 1 ELSE 0 END) AS inst_underpaid_n,
        MAX(DAYS_INSTALMENT) AS inst_last_day,
        MAX(NUM_INSTALMENT_VERSION) AS inst_versions
    FROM installments GROUP BY SK_ID_PREV
), pos AS (
    SELECT SK_ID_PREV,
        COUNT(*) AS pos_months,
        MAX(SK_DPD) AS pos_dpd_max,
        AVG(CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0 END) AS pos_late_share,
        MAX(MONTHS_BALANCE) AS pos_last_month,
        ARG_MAX(CNT_INSTALMENT_FUTURE, MONTHS_BALANCE) AS pos_left_to_pay
    FROM pos_cash GROUP BY SK_ID_PREV
), card AS (
    SELECT SK_ID_PREV,
        COUNT(*) AS card_months,
        AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) AS card_use_mean,
        MAX(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) AS card_use_max,
        ARG_MAX(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0), MONTHS_BALANCE) AS card_use_last,
        SUM(AMT_DRAWINGS_ATM_CURRENT) / NULLIF(SUM(AMT_DRAWINGS_CURRENT), 0) AS card_cash_share,
        MAX(SK_DPD) AS card_dpd_max
    FROM credit_card GROUP BY SK_ID_PREV
)
SELECT p.* REPLACE ({_NULL_DAYS}),
    AMT_CREDIT / NULLIF(AMT_APPLICATION, 0) AS credit_to_asked,
    AMT_CREDIT / NULLIF(AMT_GOODS_PRICE, 0) AS credit_to_price,
    AMT_CREDIT / NULLIF(AMT_ANNUITY, 0) AS loan_length,
    AMT_ANNUITY * CNT_PAYMENT / NULLIF(AMT_CREDIT, 0) AS total_cost_ratio,
    inst.* EXCLUDE (SK_ID_PREV), pos.* EXCLUDE (SK_ID_PREV), card.* EXCLUDE (SK_ID_PREV)
FROM read_csv('{{path}}', header=true) p
LEFT JOIN inst USING (SK_ID_PREV)
LEFT JOIN pos USING (SK_ID_PREV)
LEFT JOIN card USING (SK_ID_PREV)
WHERE p.SK_ID_CURR IN (SELECT SK_ID_CURR FROM application)
"""

# One row per loan at another bank, with its month-by-month status.
BUREAU_LOANS_SQL = """
WITH bal AS (
    SELECT SK_ID_BUREAU,
        COUNT(*) AS bal_months,
        AVG(CASE WHEN STATUS IN ('1','2','3','4','5') THEN 1.0 ELSE 0 END) AS bal_late_share,
        MAX(CASE WHEN STATUS IN ('1','2','3','4','5') THEN CAST(STATUS AS INT) ELSE 0 END)
            AS bal_worst,
        MAX(CASE WHEN STATUS IN ('1','2','3','4','5') THEN MONTHS_BALANCE END) AS bal_last_late,
        AVG(CASE WHEN STATUS = 'X' THEN 1.0 ELSE 0 END) AS bal_unknown_share
    FROM bureau_balance GROUP BY SK_ID_BUREAU
)
SELECT b.*,
    AMT_CREDIT_SUM_DEBT / NULLIF(AMT_CREDIT_SUM, 0) AS debt_share,
    AMT_CREDIT_SUM_OVERDUE / NULLIF(AMT_CREDIT_SUM_DEBT, 0) AS overdue_share,
    AMT_CREDIT_SUM_DEBT / NULLIF(AMT_CREDIT_SUM_LIMIT, 0) AS debt_to_limit,
    DAYS_CREDIT_ENDDATE - DAYS_CREDIT AS planned_days,
    DAYS_ENDDATE_FACT - DAYS_CREDIT_ENDDATE AS closed_late_days,
    DAYS_CREDIT_ENDDATE / NULLIF(DAYS_CREDIT, 0) AS time_left_ratio,
    bal.* EXCLUDE (SK_ID_BUREAU)
FROM read_csv('{path}', header=true) b
LEFT JOIN bal USING (SK_ID_BUREAU)
WHERE b.SK_ID_CURR IN (SELECT SK_ID_CURR FROM application)
"""

SOURCES: dict[str, dict[str, Any]] = {
    "prev": {
        "sql": PREVIOUS_LOANS_SQL,
        "csv": "previous_application.csv",
        "views": ("application", "installments", "pos_cash", "credit_card"),
        "key": "SK_ID_PREV",
        "days": "DAYS_DECISION",
    },
    "bureau": {
        "sql": BUREAU_LOANS_SQL,
        "csv": "bureau.csv",
        "views": ("application", "bureau_balance"),
        "key": "SK_ID_BUREAU",
        "days": "DAYS_CREDIT",
    },
}


def build_loans(
    source: str, data_dir: Path = DATA_DIR, memory_limit: str = MEMORY_LIMIT
) -> pd.DataFrame:
    """One float32 row per past loan. Text columns become whole-number codes."""
    spec = SOURCES[source]
    con: duckdb.DuckDBPyConnection = connect(
        data_dir, views=spec["views"], memory_limit=memory_limit
    )
    con.execute("SET preserve_insertion_order=false")
    sql = spec["sql"].replace("{path}", (data_dir / spec["csv"]).as_posix())
    out = con.execute(sql).df()
    con.close()
    out = out.sort_values([ID_COL, spec["days"], spec["key"]], kind="stable")
    ids = out.pop(ID_COL).astype("int32").to_numpy()
    out = out.drop(columns=spec["key"])
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            codes, _ = pd.factorize(out[c], sort=True)
            out[c] = np.where(codes < 0, np.nan, codes)
        out[c] = out[c].astype("float32").replace([np.inf, -np.inf], np.nan)
    out.insert(0, ID_COL, ids)
    return out.reset_index(drop=True)


def score_loans(
    loans: pd.DataFrame,
    train_ids: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    params: dict[str, Any] | None = None,
    n_trees: int = N_TREES,
    seed: int = 42,
    shuffled: bool = False,
) -> np.ndarray:
    """One score per loan (log odds). Loans of training applicants are scored out of fold."""
    target = np.random.default_rng(seed).permutation(y) if shuffled else y
    of_applicant = pd.Series(np.arange(len(train_ids)), index=train_ids)
    row = of_applicant.reindex(loans[ID_COL].to_numpy()).to_numpy()
    known = ~np.isnan(row)
    pos = np.where(known, row, 0).astype(np.int64)
    loan_y = np.where(known, target[pos], 0)
    loan_fold = np.where(known, fold[pos], -1)
    # Each person counts once, however many loans they had.
    weight = 1.0 / loans.groupby(ID_COL)[ID_COL].transform("size").to_numpy()
    X = loans.drop(columns=ID_COL).to_numpy(dtype=np.float32)
    out = np.zeros(len(loans), dtype=np.float64)
    folds = np.unique(fold)
    p = {**LOAN_PARAMS, **(params or {}), "seed": seed}
    for k in folds:
        tr = known & (loan_fold != k)
        data = lgb.Dataset(X[tr], loan_y[tr], weight=weight[tr], params=p)
        model = lgb.train(p, data, num_boost_round=n_trees)
        own = known & (loan_fold == k)
        out[own] = model.predict(X[own], raw_score=True)
        if (~known).any():
            out[~known] += np.asarray(model.predict(X[~known], raw_score=True)) / len(folds)
    return out.astype(np.float32)


def summarise_scores(loans: pd.DataFrame, score: np.ndarray, source: str) -> pd.DataFrame:
    """Combine the loan scores of each applicant. Rows come sorted from oldest to newest."""
    days = loans[SOURCES[source]["days"]].to_numpy(dtype=np.float64)
    recent = np.exp(np.nan_to_num(days, nan=-3650.0) / 365.0)
    d = pd.DataFrame(
        {ID_COL: loans[ID_COL].to_numpy(), "s": score, "w": recent, "ws": recent * score}
    )
    d["risk"] = 1.0 / (1.0 + np.exp(-d["s"]))
    g = d.groupby(ID_COL, sort=True)
    out = pd.DataFrame(
        {
            "mean": g["s"].mean(),
            "max": g["s"].max(),
            "min": g["s"].min(),
            "std": g["s"].std(),
            "last": g["s"].last(),
            "risk_sum": g["risk"].sum(),
            "recent_mean": g["ws"].sum() / g["w"].sum(),
        }
    )
    newest = d[g.cumcount(ascending=False) < 3]
    out["last3"] = newest.groupby(ID_COL)["s"].mean()
    out = out.add_prefix(f"loan_{source}_").astype("float32").reset_index()
    out[ID_COL] = out[ID_COL].astype("int32")
    return out

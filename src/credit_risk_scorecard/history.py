"""Credit-history features from the three Home Credit history tables.

Each group has its own function so it can be switched on and off (history_check.py does
this for the ablation). Every function takes one raw table and returns one row per
SK_ID_CURR. None of them sees TARGET, so none of them can leak it. The numbers are
per-applicant summaries (counts, sums, means, maxima), so computing them before the
train/test split does not move information between the parts.

Memory: each loader reads only the columns it needs, as float32, because the full
installments table is 13.6 million rows.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from .config import DATA_DIR

ID_COL = "SK_ID_CURR"

BUREAU_COLS = {
    "SK_ID_CURR": "int32",
    "CREDIT_ACTIVE": "str",
    "DAYS_CREDIT": "float32",
    "CREDIT_DAY_OVERDUE": "float32",
    "AMT_CREDIT_SUM": "float32",
    "AMT_CREDIT_SUM_DEBT": "float32",
    "AMT_CREDIT_SUM_OVERDUE": "float32",
}
PREVIOUS_COLS = {
    "SK_ID_CURR": "int32",
    "NAME_CONTRACT_STATUS": "str",
    "AMT_APPLICATION": "float32",
    "AMT_CREDIT": "float32",
    "DAYS_DECISION": "float32",
}
INSTALLMENT_COLS = {
    "SK_ID_CURR": "int32",
    "DAYS_INSTALMENT": "float32",
    "DAYS_ENTRY_PAYMENT": "float32",
    "AMT_INSTALMENT": "float32",
    "AMT_PAYMENT": "float32",
}


def _read(name: str, cols: dict[str, str], data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / name, usecols=list(cols), dtype=cols)


def read_bureau(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return _read("bureau.csv", BUREAU_COLS, data_dir)


def read_previous(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return _read("previous_application.csv", PREVIOUS_COLS, data_dir)


def read_installments(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return _read("installments_payments.csv", INSTALLMENT_COLS, data_dir)


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den, with a zero or missing denominator giving NaN."""
    return (num / den.where(den > 0)).astype("float32")


def bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    """Credits reported by other lenders, one row per applicant.

    DAYS_CREDIT counts back from the application date (negative), so
    BUR_DAYS_SINCE_LATEST is the number of days since the most recent credit opened.
    """
    b = pd.DataFrame(
        {
            ID_COL: bureau[ID_COL],
            "BUR_N_CREDITS": 1,
            "BUR_N_ACTIVE": (bureau["CREDIT_ACTIVE"] == "Active").astype("int32"),
            "BUR_N_CLOSED": (bureau["CREDIT_ACTIVE"] == "Closed").astype("int32"),
            "BUR_N_WITH_OVERDUE_DAYS": (bureau["CREDIT_DAY_OVERDUE"] > 0).astype("int32"),
            "BUR_CREDIT_SUM": bureau["AMT_CREDIT_SUM"],
            "BUR_DEBT_SUM": bureau["AMT_CREDIT_SUM_DEBT"],
            "BUR_OVERDUE_SUM": bureau["AMT_CREDIT_SUM_OVERDUE"],
            "BUR_MAX_DAYS_OVERDUE": bureau["CREDIT_DAY_OVERDUE"],
            "BUR_DAYS_SINCE_LATEST": -bureau["DAYS_CREDIT"],
            "BUR_DEBT_MEAN": bureau["AMT_CREDIT_SUM_DEBT"],
        }
    )
    g = b.groupby(ID_COL)
    out = g[["BUR_N_CREDITS", "BUR_N_ACTIVE", "BUR_N_CLOSED", "BUR_N_WITH_OVERDUE_DAYS"]].sum()
    out["BUR_CREDIT_SUM"] = g["BUR_CREDIT_SUM"].sum(min_count=1)
    out["BUR_DEBT_SUM"] = g["BUR_DEBT_SUM"].sum(min_count=1)
    out["BUR_DEBT_MEAN"] = g["BUR_DEBT_MEAN"].mean()
    out["BUR_OVERDUE_SUM"] = g["BUR_OVERDUE_SUM"].sum(min_count=1)
    out["BUR_MAX_DAYS_OVERDUE"] = g["BUR_MAX_DAYS_OVERDUE"].max()
    out["BUR_DAYS_SINCE_LATEST"] = g["BUR_DAYS_SINCE_LATEST"].min()
    out["BUR_DEBT_TO_CREDIT"] = _ratio(out["BUR_DEBT_SUM"], out["BUR_CREDIT_SUM"])
    return out.astype("float32").reset_index()


def previous_features(prev: pd.DataFrame) -> pd.DataFrame:
    """Earlier applications at Home Credit, one row per applicant."""
    status = prev["NAME_CONTRACT_STATUS"]
    asked = prev["AMT_APPLICATION"]
    granted = prev["AMT_CREDIT"]
    p = pd.DataFrame(
        {
            ID_COL: prev[ID_COL],
            "PREV_N_APPS": 1,
            "PREV_N_APPROVED": (status == "Approved").astype("int32"),
            "PREV_N_REFUSED": (status == "Refused").astype("int32"),
            "PREV_ASKED_MEAN": asked,
            "PREV_GRANTED_MEAN": granted.where(status == "Approved"),
            # Granted over asked, for approved applications that asked for something.
            "PREV_GRANTED_TO_ASKED": _ratio(granted, asked).where(status == "Approved"),
            "PREV_DAYS_SINCE_LATEST": -prev["DAYS_DECISION"],
        }
    )
    g = p.groupby(ID_COL)
    out = g[["PREV_N_APPS", "PREV_N_APPROVED", "PREV_N_REFUSED"]].sum()
    out["PREV_REFUSAL_RATE"] = out["PREV_N_REFUSED"] / out["PREV_N_APPS"]
    out["PREV_ASKED_MEAN"] = g["PREV_ASKED_MEAN"].mean()
    out["PREV_GRANTED_MEAN"] = g["PREV_GRANTED_MEAN"].mean()
    out["PREV_GRANTED_TO_ASKED"] = g["PREV_GRANTED_TO_ASKED"].mean()
    out["PREV_DAYS_SINCE_LATEST"] = g["PREV_DAYS_SINCE_LATEST"].min()
    return out.astype("float32").reset_index()


def installment_features(inst: pd.DataFrame) -> pd.DataFrame:
    """Payment behaviour on earlier loans, one row per applicant.

    Days late is the payment date minus the due date, floored at zero, so an early
    payment counts as on time. A row with no payment date is left out of the lateness
    numbers (the payment never happened or was not recorded). Underpaid means the paid
    amount was below the amount due, with a one-cent tolerance for rounding.
    """
    paid = inst["DAYS_ENTRY_PAYMENT"].notna()
    days_late = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    shortfall = inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"].fillna(0)
    i = pd.DataFrame(
        {
            ID_COL: inst[ID_COL],
            "INST_N": 1,
            "INST_DAYS_LATE_MEAN": days_late,
            "INST_DAYS_LATE_MAX": days_late,
            "INST_SHARE_LATE": (days_late > 0).astype("float32").where(paid),
            "INST_SHARE_UNDERPAID": (shortfall > 0.01).astype("float32"),
        }
    )
    g = i.groupby(ID_COL)
    out = g[["INST_N"]].sum()
    out["INST_DAYS_LATE_MEAN"] = g["INST_DAYS_LATE_MEAN"].mean()
    out["INST_DAYS_LATE_MAX"] = g["INST_DAYS_LATE_MAX"].max()
    out["INST_SHARE_LATE"] = g["INST_SHARE_LATE"].mean()
    out["INST_SHARE_UNDERPAID"] = g["INST_SHARE_UNDERPAID"].mean()
    return out.astype("float32").reset_index()


# name -> (loader, aggregator). Switch a group off by leaving its name out.
GROUPS: dict[str, tuple[Callable[[Path], pd.DataFrame], Callable[[pd.DataFrame], pd.DataFrame]]] = {
    "bureau": (read_bureau, bureau_features),
    "previous": (read_previous, previous_features),
    "installments": (read_installments, installment_features),
}


def history_table(group: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read one raw table and aggregate it. The raw table is freed before returning."""
    loader, aggregate = GROUPS[group]
    return aggregate(loader(data_dir))


def add_history(df: pd.DataFrame, tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Left-join aggregated tables onto the applications. Row order is unchanged.

    Applicants with no history get 0 for every count column (BUR_N_*, PREV_N_*, INST_N)
    and stay missing for the rest, which the model's imputer fills.
    """
    out = df
    for t in tables:
        out = out.merge(t, on=ID_COL, how="left", validate="one_to_one")
    counts = [c for c in out.columns if c.startswith(("BUR_N_", "PREV_N_")) or c == "INST_N"]
    out[counts] = out[counts].fillna(0)
    return out


def history_columns(tables: Iterable[pd.DataFrame]) -> list[str]:
    return [c for t in tables for c in t.columns if c != ID_COL]

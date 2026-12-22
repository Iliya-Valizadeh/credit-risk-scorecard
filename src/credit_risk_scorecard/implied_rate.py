"""Work out the interest rate hidden in a loan from its size and monthly payment.

The application data gives the amount and the monthly payment but not the number of
months, so the rate is not visible. Past approved loans do list the months. A small model
learns the usual length from those loans, and the length then gives the rate that makes
the payments add up to the amount.

Lenders charge more when they expect more risk, so the rate carries information that the
other columns do not. No repayment outcome is used anywhere in this file.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import DATA_DIR
from .features_full import ID_COL

MAX_RATE = 0.5  # 50% a month, far above any real loan here
PREVIOUS_COLUMNS = [
    ID_COL,
    "SK_ID_PREV",
    "NAME_CONTRACT_TYPE",
    "NAME_CONTRACT_STATUS",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "CNT_PAYMENT",
    "DAYS_DECISION",
]
TERM_PARAMS = {
    "objective": "l1",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "num_threads": 4,
    "seed": 42,
    "verbose": -1,
}


def monthly_rate(credit: np.ndarray, payment: np.ndarray, months: np.ndarray) -> np.ndarray:
    """The monthly rate at which `months` equal payments are worth `credit` today.

    Found by halving the range 40 times. Loans whose payments do not even add up to the
    amount get 0. Missing inputs stay missing.
    """
    c, a, n = (np.asarray(v, dtype=np.float64) for v in (credit, payment, months))
    low, high = np.zeros(len(c)), np.full(len(c), MAX_RATE)
    for _ in range(40):
        mid = (low + high) / 2
        value = a * (1 - (1 + mid) ** -n) / mid
        too_low = value > c
        low, high = np.where(too_low, mid, low), np.where(too_low, high, mid)
    out = (low + high) / 2
    bad = ~np.isfinite(c + a + n) | (c <= 0) | (a <= 0) | (n <= 0)
    return np.where(bad, np.nan, out)


def _inputs(d: pd.DataFrame) -> np.ndarray:
    credit, payment, price = d["AMT_CREDIT"], d["AMT_ANNUITY"], d["AMT_GOODS_PRICE"]
    out = np.column_stack(
        [
            credit,
            payment,
            credit / payment,
            price,
            credit / price,
            d["NAME_CONTRACT_TYPE"] == "Cash loans",
        ]
    )
    return out.astype(np.float32)


def approved_loans(previous: pd.DataFrame) -> pd.DataFrame:
    """Past loans with a fixed length: approved, not a credit card, and fully described."""
    p = previous
    keep = (
        (p["NAME_CONTRACT_STATUS"] == "Approved")
        & (p["NAME_CONTRACT_TYPE"] != "Revolving loans")
        & (p["CNT_PAYMENT"] > 0)
        & (p["AMT_ANNUITY"] > 0)
        & (p["AMT_CREDIT"] > 0)
    )
    return p[keep].sort_values([ID_COL, "DAYS_DECISION", "SK_ID_PREV"], kind="stable")


def fit_length(approved: pd.DataFrame, n_trees: int = 300) -> lgb.Booster:
    """Learn how many months a loan of this size and payment usually runs."""
    data = lgb.Dataset(_inputs(approved), approved["CNT_PAYMENT"].to_numpy())
    return lgb.train(TERM_PARAMS, data, num_boost_round=n_trees)


def rate_features(
    applications: pd.DataFrame, previous: pd.DataFrame, n_trees: int = 300
) -> pd.DataFrame:
    """Ten columns per applicant: today's hidden rate, past real rates, and the gaps."""
    past = approved_loans(previous)
    credit = applications["AMT_CREDIT"].to_numpy(dtype=np.float64)
    payment = applications["AMT_ANNUITY"].to_numpy(dtype=np.float64)
    price = applications["AMT_GOODS_PRICE"].fillna(applications["AMT_CREDIT"]).to_numpy()
    months = np.maximum(np.asarray(fit_length(past, n_trees).predict(_inputs(applications))), 1.0)
    now = monthly_rate(credit, payment, months)
    past = past.assign(
        rate=monthly_rate(
            past["AMT_CREDIT"].to_numpy(),
            past["AMT_ANNUITY"].to_numpy(),
            past["CNT_PAYMENT"].to_numpy(),
        )
    )
    by_person = past.groupby(ID_COL)["rate"]
    old = pd.DataFrame(
        {"mean": by_person.mean(), "max": by_person.max(), "last": by_person.last()}
    ).reindex(applications[ID_COL].to_numpy())
    out = pd.DataFrame(
        {
            ID_COL: applications[ID_COL].to_numpy(),
            "rate_months": months,
            "rate_now": now,
            "rate_now_on_price": monthly_rate(price, payment, months),
            "rate_total_cost": payment * months / credit,
        }
    )
    for k in old.columns:
        out[f"rate_past_{k}"] = old[k].to_numpy()
        out[f"rate_now_minus_{k}"] = now - old[k].to_numpy()
    body = out.drop(columns=ID_COL).astype("float32").replace([np.inf, -np.inf], np.nan)
    body.insert(0, ID_COL, out[ID_COL].astype("int32"))
    return body


def build_rates(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """The rate columns for every applicant in application_train.csv. TARGET is not read."""
    cols = [ID_COL, "NAME_CONTRACT_TYPE", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
    applications = pd.read_csv(data_dir / "application_train.csv", usecols=cols)
    previous = pd.read_csv(data_dir / "previous_application.csv", usecols=PREVIOUS_COLUMNS)
    return rate_features(applications, previous)

"""Synthetic applicants with the same column names as application_train.csv.

Used by the test fixtures (tests/conftest.py) and by `make demo`, so both run without
the real Kaggle data (ADR 0001, decision 4). There is one copy of the generator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_applicants(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ext2 = rng.uniform(0, 1, n)
    income = rng.lognormal(11.8, 0.5, n)
    credit = income * rng.uniform(1, 6, n)
    annuity = credit * rng.uniform(0.03, 0.08, n)
    days_birth = -rng.integers(21 * 365, 69 * 365, n)
    days_employed = -rng.integers(0, 40 * 365, n)
    days_employed[rng.random(n) < 0.15] = 365243  # the sentinel
    gender = rng.choice(["F", "M"], n, p=[0.65, 0.35])
    edu = rng.choice(["Secondary", "Higher education"], n)
    logit = -2.6 - 2.5 * (ext2 - 0.5) + 0.3 * (gender == "M")
    target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100000, 100000 + n),
            "TARGET": target,
            "CODE_GENDER": gender,
            "NAME_EDUCATION_TYPE": edu,
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_employed,
            "EXT_SOURCE_2": ext2,
        }
    )
    df.loc[rng.random(n) < 0.1, "EXT_SOURCE_2"] = np.nan
    return df


def make_history(applicants: pd.DataFrame, seed: int = 1) -> dict[str, pd.DataFrame]:
    """Synthetic bureau, previous_application and installments_payments tables.

    Same column names and units as the Kaggle files (days count back from the
    application). About a fifth of the applicants have no history at all. Riskier
    applicants (by TARGET) get slightly more refusals and late payments, so the history
    features carry a signal the model can find in the tests.
    """
    rng = np.random.default_rng(seed)
    ids = applicants["SK_ID_CURR"].to_numpy()
    risky = applicants["TARGET"].to_numpy() == 1
    has = rng.random(len(ids)) > 0.2

    def rows(k_max: int) -> np.ndarray:
        reps = np.where(has, rng.integers(1, k_max + 1, len(ids)), 0)
        return np.repeat(np.arange(len(ids)), reps)

    bi = rows(4)
    n = len(bi)
    bureau = pd.DataFrame(
        {
            "SK_ID_CURR": ids[bi],
            "CREDIT_ACTIVE": rng.choice(["Active", "Closed", "Sold"], n, p=[0.4, 0.55, 0.05]),
            "DAYS_CREDIT": -rng.integers(1, 3000, n).astype("float32"),
            "CREDIT_DAY_OVERDUE": rng.choice([0, 5, 40], n, p=[0.9, 0.07, 0.03]).astype("float32"),
            "AMT_CREDIT_SUM": rng.lognormal(11, 1, n).astype("float32"),
            "AMT_CREDIT_SUM_DEBT": rng.lognormal(10, 1, n).astype("float32"),
            "AMT_CREDIT_SUM_OVERDUE": np.zeros(n, dtype="float32"),
        }
    )
    pi = rows(5)
    n = len(pi)
    p_refuse = np.where(risky[pi], 0.4, 0.15)
    status = np.where(
        rng.random(n) < p_refuse, "Refused", rng.choice(["Approved", "Canceled"], n, p=[0.85, 0.15])
    )
    asked = rng.lognormal(10.5, 0.8, n).astype("float32")
    previous = pd.DataFrame(
        {
            "SK_ID_CURR": ids[pi],
            "NAME_CONTRACT_STATUS": status,
            "AMT_APPLICATION": asked,
            "AMT_CREDIT": (asked * rng.uniform(0.8, 1.1, n)).astype("float32"),
            "DAYS_DECISION": -rng.integers(1, 2500, n).astype("float32"),
        }
    )
    ii = rows(8)
    n = len(ii)
    due = -rng.integers(1, 2000, n).astype("float32")
    late = rng.exponential(np.where(risky[ii], 6.0, 1.5), n).astype("float32")
    amt = rng.lognormal(8.5, 0.7, n).astype("float32")
    installments = pd.DataFrame(
        {
            "SK_ID_CURR": ids[ii],
            "DAYS_INSTALMENT": due,
            "DAYS_ENTRY_PAYMENT": due + late - 2,
            "AMT_INSTALMENT": amt,
            "AMT_PAYMENT": amt * rng.choice([1.0, 0.8], n, p=[0.9, 0.1]).astype("float32"),
        }
    )
    installments.loc[rng.random(n) < 0.02, "DAYS_ENTRY_PAYMENT"] = np.nan
    return {"bureau": bureau, "previous": previous, "installments": installments}


def make_v2_inputs(applicants: pd.DataFrame, seed: int = 2) -> dict[str, pd.DataFrame]:
    """Synthetic raw tables for features_v2, keyed by the CSV file name in data/.

    The three tables from make_history get the extra columns features_v2 reads, and
    bureau_balance, POS_CASH_balance and credit_card_balance are new. The application
    table gets the columns that make_applicants leaves out.
    """
    rng = np.random.default_rng(seed)
    hist = make_history(applicants)
    n = len(applicants)
    app = applicants.copy()
    for c in ("EXT_SOURCE_1", "EXT_SOURCE_3"):
        app[c] = rng.uniform(0, 1, n)
        app.loc[rng.random(n) < 0.2, c] = np.nan
    app["AMT_GOODS_PRICE"] = app["AMT_CREDIT"] * rng.uniform(0.8, 1.0, n)
    app["CNT_FAM_MEMBERS"] = rng.integers(1, 6, n).astype("float64")
    app["DAYS_ID_PUBLISH"] = -rng.integers(0, 6000, n).astype("float64")
    app["DAYS_LAST_PHONE_CHANGE"] = -rng.integers(0, 4000, n).astype("float64")
    for i in range(2, 22):
        app[f"FLAG_DOCUMENT_{i}"] = (rng.random(n) < 0.05).astype("int64")
    for s in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR"):
        app[f"AMT_REQ_CREDIT_BUREAU_{s}"] = rng.integers(0, 3, n).astype("float64")

    bureau = hist["bureau"].copy()
    bureau["SK_ID_BUREAU"] = np.arange(5_000_000, 5_000_000 + len(bureau))
    months = rng.integers(1, 12, len(bureau))
    bb = pd.DataFrame(
        {
            "SK_ID_BUREAU": np.repeat(bureau["SK_ID_BUREAU"].to_numpy(), months),
            "MONTHS_BALANCE": np.concatenate([-np.arange(m) for m in months]),
        }
    )
    bb["STATUS"] = rng.choice(
        ["C", "X", "0", "1", "2", "5"], len(bb), p=[0.3, 0.1, 0.45, 0.08, 0.05, 0.02]
    )

    previous = hist["previous"].copy()
    previous["AMT_ANNUITY"] = previous["AMT_CREDIT"] / 12
    previous["CNT_PAYMENT"] = 12.0

    ids = app["SK_ID_CURR"].to_numpy()
    k = rng.integers(1, 4, len(ids)) * (rng.random(len(ids)) > 0.4)
    pi = np.repeat(np.arange(len(ids)), k)
    pos = pd.DataFrame(
        {
            "SK_ID_PREV": 1_000_000 + pi * 3 + rng.integers(0, 3, len(pi)),
            "SK_ID_CURR": ids[pi],
            "MONTHS_BALANCE": -rng.integers(1, 30, len(pi)),
            "NAME_CONTRACT_STATUS": rng.choice(["Active", "Completed"], len(pi)),
            "SK_DPD": rng.choice([0, 0, 0, 5, 40], len(pi)),
            "SK_DPD_DEF": rng.choice([0, 0, 0, 0, 20], len(pi)),
        }
    )
    ci = np.repeat(np.arange(len(ids)), rng.integers(0, 4, len(ids)) * (rng.random(len(ids)) > 0.7))
    limit = rng.choice([45000.0, 90000.0, 0.0], len(ci), p=[0.5, 0.45, 0.05])
    card = pd.DataFrame(
        {
            "SK_ID_CURR": ids[ci],
            "MONTHS_BALANCE": -rng.integers(1, 20, len(ci)),
            "AMT_BALANCE": limit * rng.uniform(0, 1, len(ci)),
            "AMT_CREDIT_LIMIT_ACTUAL": limit,
            "AMT_DRAWINGS_CURRENT": rng.choice([0.0, 500.0, 3000.0], len(ci)),
            "CNT_DRAWINGS_CURRENT": rng.choice([0.0, 1.0, 3.0], len(ci)),
            "AMT_INST_MIN_REGULARITY": rng.choice([0.0, 1500.0], len(ci), p=[0.1, 0.9]),
            "AMT_PAYMENT_TOTAL_CURRENT": rng.choice([0.0, 1500.0, 4000.0], len(ci)),
            "SK_DPD": rng.choice([0, 0, 0, 7], len(ci)),
            "SK_DPD_DEF": rng.choice([0, 0, 0, 7], len(ci)),
        }
    )
    return {
        "application_train.csv": app,
        "bureau.csv": bureau,
        "bureau_balance.csv": bb,
        "POS_CASH_balance.csv": pos,
        "credit_card_balance.csv": card,
        "installments_payments.csv": hist["installments"],
        "previous_application.csv": previous,
    }

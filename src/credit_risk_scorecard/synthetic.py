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


def make_full_inputs(applicants: pd.DataFrame, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Synthetic raw tables with all columns read by features_full."""
    rng = np.random.default_rng(seed)
    tables = make_v2_inputs(applicants, seed=seed + 1)
    nan = np.nan

    app = tables["application_train.csv"].copy()
    app["CNT_CHILDREN"] = rng.integers(0, 3, len(app)).astype("float64")
    app["DAYS_REGISTRATION"] = -rng.integers(100, 5000, len(app)).astype("float64")
    app["OWN_CAR_AGE"] = rng.choice([nan, 2.0, 8.0, 15.0], len(app))
    for col in (
        "FLAG_MOBIL",
        "FLAG_EMP_PHONE",
        "FLAG_WORK_PHONE",
        "FLAG_CONT_MOBILE",
        "FLAG_PHONE",
        "FLAG_EMAIL",
        "REG_REGION_NOT_LIVE_REGION",
        "REG_REGION_NOT_WORK_REGION",
        "LIVE_REGION_NOT_WORK_REGION",
        "REG_CITY_NOT_LIVE_CITY",
        "REG_CITY_NOT_WORK_CITY",
        "LIVE_CITY_NOT_WORK_CITY",
    ):
        app[col] = (rng.random(len(app)) < 0.2).astype("float64")
    app["OBS_30_CNT_SOCIAL_CIRCLE"] = rng.integers(0, 5, len(app)).astype("float64")
    app["DEF_30_CNT_SOCIAL_CIRCLE"] = rng.integers(0, 2, len(app)).astype("float64")
    app["OBS_60_CNT_SOCIAL_CIRCLE"] = app["OBS_30_CNT_SOCIAL_CIRCLE"]
    app["DEF_60_CNT_SOCIAL_CIRCLE"] = app["DEF_30_CNT_SOCIAL_CIRCLE"]
    app["REGION_RATING_CLIENT"] = rng.choice([1.0, 2.0, 3.0], len(app))
    app["REGION_RATING_CLIENT_W_CITY"] = app["REGION_RATING_CLIENT"]
    tables["application_train.csv"] = app

    bur = tables["bureau.csv"].copy()
    nb = len(bur)
    bur["DAYS_CREDIT_ENDDATE"] = bur["DAYS_CREDIT"] + rng.integers(180, 2000, nb)
    bur["DAYS_ENDDATE_FACT"] = np.where(
        bur["CREDIT_ACTIVE"] == "Closed",
        bur["DAYS_CREDIT_ENDDATE"] - rng.integers(-30, 90, nb),
        nan,
    )
    bur["AMT_CREDIT_MAX_OVERDUE"] = rng.choice([0.0, 500.0, nan], nb, p=[0.6, 0.2, 0.2])
    bur["CNT_CREDIT_PROLONG"] = rng.choice([0.0, 1.0], nb, p=[0.95, 0.05])
    bur["AMT_CREDIT_SUM_LIMIT"] = rng.choice([0.0, 50000.0, nan], nb)
    bur["CREDIT_TYPE"] = rng.choice(
        ["Consumer credit", "Credit card", "Microloan", "Mortgage", "Car loan"], nb
    )
    bur["DAYS_CREDIT_UPDATE"] = -rng.integers(1, 500, nb).astype("float64")
    bur["AMT_ANNUITY"] = rng.choice([0.0, 8000.0, nan], nb)
    tables["bureau.csv"] = bur

    prev = tables["previous_application.csv"].copy()
    np_ = len(prev)
    prev["SK_ID_PREV"] = np.arange(2_000_000, 2_000_000 + np_)
    prev["NAME_CONTRACT_TYPE"] = rng.choice(
        ["Cash loans", "Consumer loans", "Revolving loans"], np_
    )
    prev["AMT_DOWN_PAYMENT"] = rng.choice([0.0, 5000.0, nan], np_)
    prev["AMT_GOODS_PRICE"] = prev["AMT_CREDIT"] * rng.uniform(0.85, 1.0, np_)
    prev["HOUR_APPR_PROCESS_START"] = rng.integers(8, 20, np_).astype("float64")
    prev["RATE_DOWN_PAYMENT"] = rng.choice([0.0, 0.1, nan], np_)
    prev["CODE_REJECT_REASON"] = np.where(
        prev["NAME_CONTRACT_STATUS"] == "Refused",
        rng.choice(["HC", "LIMIT", "SCO", "SCOFR"], np_),
        "XAP",
    )
    prev["NAME_PRODUCT_TYPE"] = rng.choice(["XNA", "x-sell", "walk-in"], np_)
    prev["SELLERPLACE_AREA"] = rng.integers(10, 500, np_).astype("float64")
    prev["NAME_YIELD_GROUP"] = rng.choice(
        ["high", "middle", "low_normal", "low_action", "XNA"], np_
    )
    prev["DAYS_FIRST_DRAWING"] = np.where(rng.random(np_) < 0.2, 365243.0, -400.0)
    prev["DAYS_FIRST_DUE"] = -370.0
    prev["DAYS_LAST_DUE_1ST_VERSION"] = -100.0
    prev["DAYS_LAST_DUE"] = -120.0
    prev["DAYS_TERMINATION"] = np.where(rng.random(np_) < 0.2, 365243.0, -110.0)
    prev["NFLAG_INSURED_ON_APPROVAL"] = rng.choice([0.0, 1.0, nan], np_)
    tables["previous_application.csv"] = prev

    inst = tables["installments_payments.csv"].copy()
    ni = len(inst)
    inst["SK_ID_PREV"] = (
        3_000_000 + (inst["SK_ID_CURR"].to_numpy() % 50) * 10 + rng.integers(0, 2, ni)
    )
    inst["NUM_INSTALMENT_VERSION"] = rng.choice([0.0, 1.0, 2.0], ni)
    inst["NUM_INSTALMENT_NUMBER"] = rng.integers(1, 6, ni).astype("float64")
    tables["installments_payments.csv"] = inst

    pos = tables["POS_CASH_balance.csv"].copy()
    pos["CNT_INSTALMENT"] = 12.0
    pos["CNT_INSTALMENT_FUTURE"] = rng.integers(0, 12, len(pos)).astype("float64")
    tables["POS_CASH_balance.csv"] = pos

    cc = tables["credit_card_balance.csv"].copy()
    nc = len(cc)
    cc["SK_ID_PREV"] = 4_000_000 + cc["SK_ID_CURR"].to_numpy()
    cc["AMT_DRAWINGS_ATM_CURRENT"] = cc["AMT_DRAWINGS_CURRENT"] * 0.5
    cc["AMT_DRAWINGS_POS_CURRENT"] = cc["AMT_DRAWINGS_CURRENT"] * 0.5
    cc["CNT_DRAWINGS_ATM_CURRENT"] = rng.choice([0.0, 1.0, 2.0], nc)
    cc["CNT_DRAWINGS_POS_CURRENT"] = rng.choice([0.0, 1.0], nc)
    cc["AMT_PAYMENT_CURRENT"] = cc["AMT_PAYMENT_TOTAL_CURRENT"]
    cc["AMT_RECEIVABLE_PRINCIPAL"] = cc["AMT_BALANCE"] * 0.95
    cc["AMT_TOTAL_RECEIVABLE"] = cc["AMT_BALANCE"] * 1.02
    cc["CNT_INSTALMENT_MATURE_CUM"] = rng.integers(1, 24, nc).astype("float64")
    cc["NAME_CONTRACT_STATUS"] = "Active"
    tables["credit_card_balance.csv"] = cc
    return tables

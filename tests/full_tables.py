"""Synthetic loan history tables shared by the full-history tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard.synthetic import make_applicants, make_v2_inputs

NAN = np.nan


def full_synthetic_tables(n: int = 120, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Extend synthetic v2 inputs with all extra columns read by features_full."""
    rng = np.random.default_rng(seed)
    app_base = make_applicants(n=n, seed=seed)
    tables = make_v2_inputs(app_base, seed=seed + 1)

    app = tables["application_train.csv"].copy()
    app["CNT_CHILDREN"] = rng.integers(0, 3, len(app)).astype("float64")
    app["DAYS_REGISTRATION"] = -rng.integers(100, 5000, len(app)).astype("float64")
    app["OWN_CAR_AGE"] = rng.choice([NAN, 2.0, 8.0, 15.0], len(app))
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
        NAN,
    )
    bur["AMT_CREDIT_MAX_OVERDUE"] = rng.choice([0.0, 500.0, NAN], nb, p=[0.6, 0.2, 0.2])
    bur["CNT_CREDIT_PROLONG"] = rng.choice([0.0, 1.0], nb, p=[0.95, 0.05])
    bur["AMT_CREDIT_SUM_LIMIT"] = rng.choice([0.0, 50000.0, NAN], nb)
    bur["CREDIT_TYPE"] = rng.choice(
        ["Consumer credit", "Credit card", "Microloan", "Mortgage", "Car loan"], nb
    )
    bur["DAYS_CREDIT_UPDATE"] = -rng.integers(1, 500, nb).astype("float64")
    bur["AMT_ANNUITY"] = rng.choice([0.0, 8000.0, NAN], nb)
    tables["bureau.csv"] = bur

    prev = tables["previous_application.csv"].copy()
    np_ = len(prev)
    prev["SK_ID_PREV"] = np.arange(2_000_000, 2_000_000 + np_)
    prev["NAME_CONTRACT_TYPE"] = rng.choice(
        ["Cash loans", "Consumer loans", "Revolving loans"], np_
    )
    prev["AMT_DOWN_PAYMENT"] = rng.choice([0.0, 5000.0, NAN], np_)
    prev["AMT_GOODS_PRICE"] = prev["AMT_CREDIT"] * rng.uniform(0.85, 1.0, np_)
    prev["HOUR_APPR_PROCESS_START"] = rng.integers(8, 20, np_).astype("float64")
    prev["RATE_DOWN_PAYMENT"] = rng.choice([0.0, 0.1, NAN], np_)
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
    prev["DAYS_FIRST_DRAWING"] = np.where(rng.random(np_) < 0.2, FF.DAYS_SENTINEL, -400.0)
    prev["DAYS_FIRST_DUE"] = -370.0
    prev["DAYS_LAST_DUE_1ST_VERSION"] = -100.0
    prev["DAYS_LAST_DUE"] = -120.0
    prev["DAYS_TERMINATION"] = np.where(rng.random(np_) < 0.2, FF.DAYS_SENTINEL, -110.0)
    prev["NFLAG_INSURED_ON_APPROVAL"] = rng.choice([0.0, 1.0, NAN], np_)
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

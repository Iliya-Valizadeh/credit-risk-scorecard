"""Full-history feature tables aggregated one side table at a time with DuckDB.

Each family writes a cached float32 parquet file under data/features/full_<name>.parquet,
keyed by SK_ID_CURR (int32). None of the queries reads TARGET, and every feature is a
per-applicant summary computed from that applicant's own rows only.

Families:
  app_ratios      domain ratios, EXT_SOURCE combinations and missingness counts
  bureau_full     bureau joined with bureau_balance: all-time, active/closed, L12/L24
  previous_full   previous applications: approved/refused splits, L12/L24, latest app
  installments    installments_payments: row-level, true-installment, L6/L12/L24, trends
  pos_cash_full   POS_CASH_balance: month-level, L12/L24, active contract state
  credit_card     credit_card_balance: utilisation, ATM cash advances, L6/L12/L24, trends
  cross_ratios    ratios combining the current application with the cached history tables

Memory: DuckDB streams each raw CSV from disk with a 1200 MB limit and two threads, then
each table is cast to float32, written to parquet and freed with gc.collect().
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import features as F
from . import features_v2 as V
from .config import DATA_DIR

ID_COL = "SK_ID_CURR"
FEATURES_DIR = DATA_DIR / "features"
DAYS_SENTINEL = 365243
MEMORY_LIMIT = "1200MB"
THREADS = 2
PREFIX = "full_"

TABLES: dict[str, tuple[str, dict[str, str]]] = {
    "application": (
        "application_train.csv",
        {
            "SK_ID_CURR": "INTEGER",
            "AMT_INCOME_TOTAL": "DOUBLE",
            "AMT_CREDIT": "DOUBLE",
            "AMT_ANNUITY": "DOUBLE",
            "AMT_GOODS_PRICE": "DOUBLE",
            "CNT_CHILDREN": "DOUBLE",
            "CNT_FAM_MEMBERS": "DOUBLE",
            "DAYS_BIRTH": "DOUBLE",
            "DAYS_EMPLOYED": "DOUBLE",
            "DAYS_REGISTRATION": "DOUBLE",
            "DAYS_ID_PUBLISH": "DOUBLE",
            "OWN_CAR_AGE": "DOUBLE",
            "DAYS_LAST_PHONE_CHANGE": "DOUBLE",
            "EXT_SOURCE_1": "DOUBLE",
            "EXT_SOURCE_2": "DOUBLE",
            "EXT_SOURCE_3": "DOUBLE",
            "FLAG_MOBIL": "DOUBLE",
            "FLAG_EMP_PHONE": "DOUBLE",
            "FLAG_WORK_PHONE": "DOUBLE",
            "FLAG_CONT_MOBILE": "DOUBLE",
            "FLAG_PHONE": "DOUBLE",
            "FLAG_EMAIL": "DOUBLE",
            "REG_REGION_NOT_LIVE_REGION": "DOUBLE",
            "REG_REGION_NOT_WORK_REGION": "DOUBLE",
            "LIVE_REGION_NOT_WORK_REGION": "DOUBLE",
            "REG_CITY_NOT_LIVE_CITY": "DOUBLE",
            "REG_CITY_NOT_WORK_CITY": "DOUBLE",
            "LIVE_CITY_NOT_WORK_CITY": "DOUBLE",
            "OBS_30_CNT_SOCIAL_CIRCLE": "DOUBLE",
            "DEF_30_CNT_SOCIAL_CIRCLE": "DOUBLE",
            "OBS_60_CNT_SOCIAL_CIRCLE": "DOUBLE",
            "DEF_60_CNT_SOCIAL_CIRCLE": "DOUBLE",
            "REGION_RATING_CLIENT": "DOUBLE",
            "REGION_RATING_CLIENT_W_CITY": "DOUBLE",
            **{f"FLAG_DOCUMENT_{i}": "DOUBLE" for i in range(2, 22)},
            **{
                f"AMT_REQ_CREDIT_BUREAU_{s}": "DOUBLE"
                for s in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR")
            },
        },
    ),
    "bureau": (
        "bureau.csv",
        {
            "SK_ID_CURR": "INTEGER",
            "SK_ID_BUREAU": "INTEGER",
            "CREDIT_ACTIVE": "VARCHAR",
            "DAYS_CREDIT": "DOUBLE",
            "CREDIT_DAY_OVERDUE": "DOUBLE",
            "DAYS_CREDIT_ENDDATE": "DOUBLE",
            "DAYS_ENDDATE_FACT": "DOUBLE",
            "AMT_CREDIT_MAX_OVERDUE": "DOUBLE",
            "CNT_CREDIT_PROLONG": "DOUBLE",
            "AMT_CREDIT_SUM": "DOUBLE",
            "AMT_CREDIT_SUM_DEBT": "DOUBLE",
            "AMT_CREDIT_SUM_LIMIT": "DOUBLE",
            "AMT_CREDIT_SUM_OVERDUE": "DOUBLE",
            "CREDIT_TYPE": "VARCHAR",
            "DAYS_CREDIT_UPDATE": "DOUBLE",
            "AMT_ANNUITY": "DOUBLE",
        },
    ),
    "bureau_balance": (
        "bureau_balance.csv",
        {"SK_ID_BUREAU": "INTEGER", "MONTHS_BALANCE": "INTEGER", "STATUS": "VARCHAR"},
    ),
    "previous": (
        "previous_application.csv",
        {
            "SK_ID_PREV": "INTEGER",
            "SK_ID_CURR": "INTEGER",
            "NAME_CONTRACT_TYPE": "VARCHAR",
            "AMT_ANNUITY": "DOUBLE",
            "AMT_APPLICATION": "DOUBLE",
            "AMT_CREDIT": "DOUBLE",
            "AMT_DOWN_PAYMENT": "DOUBLE",
            "AMT_GOODS_PRICE": "DOUBLE",
            "HOUR_APPR_PROCESS_START": "DOUBLE",
            "RATE_DOWN_PAYMENT": "DOUBLE",
            "NAME_CONTRACT_STATUS": "VARCHAR",
            "DAYS_DECISION": "DOUBLE",
            "CODE_REJECT_REASON": "VARCHAR",
            "NAME_PRODUCT_TYPE": "VARCHAR",
            "SELLERPLACE_AREA": "DOUBLE",
            "CNT_PAYMENT": "DOUBLE",
            "NAME_YIELD_GROUP": "VARCHAR",
            "DAYS_FIRST_DRAWING": "DOUBLE",
            "DAYS_FIRST_DUE": "DOUBLE",
            "DAYS_LAST_DUE_1ST_VERSION": "DOUBLE",
            "DAYS_LAST_DUE": "DOUBLE",
            "DAYS_TERMINATION": "DOUBLE",
            "NFLAG_INSURED_ON_APPROVAL": "DOUBLE",
        },
    ),
    "installments": (
        "installments_payments.csv",
        {
            "SK_ID_PREV": "INTEGER",
            "SK_ID_CURR": "INTEGER",
            "NUM_INSTALMENT_VERSION": "DOUBLE",
            "NUM_INSTALMENT_NUMBER": "DOUBLE",
            "DAYS_INSTALMENT": "DOUBLE",
            "DAYS_ENTRY_PAYMENT": "DOUBLE",
            "AMT_INSTALMENT": "DOUBLE",
            "AMT_PAYMENT": "DOUBLE",
        },
    ),
    "pos_cash": (
        "POS_CASH_balance.csv",
        {
            "SK_ID_PREV": "INTEGER",
            "SK_ID_CURR": "INTEGER",
            "MONTHS_BALANCE": "INTEGER",
            "CNT_INSTALMENT": "DOUBLE",
            "CNT_INSTALMENT_FUTURE": "DOUBLE",
            "NAME_CONTRACT_STATUS": "VARCHAR",
            "SK_DPD": "DOUBLE",
            "SK_DPD_DEF": "DOUBLE",
        },
    ),
    "credit_card": (
        "credit_card_balance.csv",
        {
            "SK_ID_PREV": "INTEGER",
            "SK_ID_CURR": "INTEGER",
            "MONTHS_BALANCE": "INTEGER",
            "AMT_BALANCE": "DOUBLE",
            "AMT_CREDIT_LIMIT_ACTUAL": "DOUBLE",
            "AMT_DRAWINGS_ATM_CURRENT": "DOUBLE",
            "AMT_DRAWINGS_CURRENT": "DOUBLE",
            "AMT_DRAWINGS_POS_CURRENT": "DOUBLE",
            "AMT_INST_MIN_REGULARITY": "DOUBLE",
            "AMT_PAYMENT_CURRENT": "DOUBLE",
            "AMT_PAYMENT_TOTAL_CURRENT": "DOUBLE",
            "AMT_RECEIVABLE_PRINCIPAL": "DOUBLE",
            "AMT_TOTAL_RECEIVABLE": "DOUBLE",
            "CNT_DRAWINGS_ATM_CURRENT": "DOUBLE",
            "CNT_DRAWINGS_CURRENT": "DOUBLE",
            "CNT_DRAWINGS_POS_CURRENT": "DOUBLE",
            "CNT_INSTALMENT_MATURE_CUM": "DOUBLE",
            "NAME_CONTRACT_STATUS": "VARCHAR",
            "SK_DPD": "DOUBLE",
            "SK_DPD_DEF": "DOUBLE",
        },
    ),
}

COUNT_COLUMNS = frozenset(
    {
        "BF_N_CREDITS",
        "BF_N_ACTIVE",
        "BF_N_CLOSED",
        "BF_N_BAD_DEBT",
        "BF_N_TYPES",
        "BF_N_MICROLOAN",
        "BF_N_CREDIT_CARD",
        "BF_N_CONSUMER",
        "BF_N_MORTGAGE",
        "BF_N_CAR_LOAN",
        "BF_N_PROLONG",
        "BF_N_OVERDUE_DAYS",
        "BF_N_OVERDUE_AMT",
        "BF_N_MAX_OVERDUE",
        "BF_ACT_N_PAST_ENDDATE",
        "BF_L12_N",
        "BF_L12_N_ACTIVE",
        "BF_L24_N",
        "BF_L24_N_ACTIVE",
        "BF_BB_N_LOANS",
        "PF_N_APPS",
        "PF_N_APPROVED",
        "PF_N_REFUSED",
        "PF_N_CANCELED",
        "PF_N_UNUSED",
        "PF_N_CASH",
        "PF_N_CONSUMER",
        "PF_N_REVOLVING",
        "PF_N_REJ_HC",
        "PF_N_REJ_LIMIT",
        "PF_N_REJ_SCO",
        "PF_N_REJ_SCOFR",
        "PF_APP_N_STILL_OPEN",
        "PF_L12_N",
        "PF_L12_N_APPROVED",
        "PF_L12_N_REFUSED",
        "PF_L24_N",
        "PF_L24_N_APPROVED",
        "PF_L24_N_REFUSED",
        "IF_N_ROWS",
        "IF_N_LOANS",
        "IF_L6_N",
        "IF_L12_N",
        "IF_L24_N",
        "IF_TRUE_N_INST",
        "POSF_N_MONTHS",
        "POSF_N_CONTRACTS",
        "POSF_N_DEMAND",
        "POSF_L12_N",
        "POSF_L24_N",
        "POSF_N_ACTIVE_CONTRACTS",
        "POSF_N_CONTRACTS_WITH_DPD",
        "CCF_N_MONTHS",
        "CCF_N_CARDS",
        "CCF_L12_N_MONTHS",
    }
)

_DOCS = " + ".join(f"COALESCE(FLAG_DOCUMENT_{i}, 0)" for i in range(2, 22))
_CONTACTS = (
    "COALESCE(FLAG_MOBIL, 0) + COALESCE(FLAG_EMP_PHONE, 0) + COALESCE(FLAG_WORK_PHONE, 0) "
    "+ COALESCE(FLAG_CONT_MOBILE, 0) + COALESCE(FLAG_PHONE, 0) + COALESCE(FLAG_EMAIL, 0)"
)
_MISMATCH = (
    "COALESCE(REG_REGION_NOT_LIVE_REGION, 0) + COALESCE(REG_REGION_NOT_WORK_REGION, 0) "
    "+ COALESCE(LIVE_REGION_NOT_WORK_REGION, 0) + COALESCE(REG_CITY_NOT_LIVE_CITY, 0) "
    "+ COALESCE(REG_CITY_NOT_WORK_CITY, 0) + COALESCE(LIVE_CITY_NOT_WORK_CITY, 0)"
)
_LATE = "STATUS IN ('1', '2', '3', '4', '5')"
_SEVERE = "STATUS IN ('2', '3', '4', '5')"

APP_RATIOS_SQL = f"""
WITH a AS (
    SELECT *,
           list_filter([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3], lambda x: x IS NOT NULL) AS ext,
           NULLIF(DAYS_EMPLOYED, {DAYS_SENTINEL}) AS emp,
           -DAYS_BIRTH / 365.25 AS age_years
    FROM application
)
SELECT
    SK_ID_CURR,
    -- Core credit, annuity and goods ratios
    AMT_CREDIT / NULLIF(AMT_INCOME_TOTAL, 0)                 AS AF_CREDIT_TO_INCOME,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)                AS AF_ANNUITY_TO_INCOME,
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0)                      AS AF_ANNUITY_TO_CREDIT,
    AMT_CREDIT / NULLIF(AMT_ANNUITY, 0)                      AS AF_LOAN_TERM_MONTHS,
    AMT_CREDIT / NULLIF(AMT_GOODS_PRICE, 0)                  AS AF_CREDIT_TO_GOODS,
    AMT_GOODS_PRICE / NULLIF(AMT_CREDIT, 0)                  AS AF_GOODS_TO_CREDIT,
    AMT_CREDIT - AMT_GOODS_PRICE                             AS AF_CREDIT_MINUS_GOODS,
    AMT_GOODS_PRICE / NULLIF(AMT_INCOME_TOTAL, 0)            AS AF_GOODS_TO_INCOME,
    AMT_GOODS_PRICE / NULLIF(AMT_ANNUITY, 0)                 AS AF_GOODS_TO_ANNUITY,
    -- Employment, age and time ratios
    (DAYS_EMPLOYED = {DAYS_SENTINEL})::INT                   AS AF_EMPLOYED_IS_SENTINEL,
    emp / NULLIF(DAYS_BIRTH, 0)                              AS AF_EMPLOYED_TO_BIRTH,
    DAYS_BIRTH - emp                                         AS AF_BIRTH_MINUS_EMPLOYED,
    DAYS_ID_PUBLISH / NULLIF(DAYS_BIRTH, 0)                  AS AF_ID_TO_BIRTH,
    DAYS_REGISTRATION / NULLIF(DAYS_BIRTH, 0)                AS AF_REG_TO_BIRTH,
    DAYS_LAST_PHONE_CHANGE / NULLIF(DAYS_BIRTH, 0)           AS AF_PHONE_TO_BIRTH,
    DAYS_LAST_PHONE_CHANGE / NULLIF(emp, 0)                  AS AF_PHONE_TO_EMPLOYED,
    OWN_CAR_AGE / NULLIF(age_years, 0)                       AS AF_CAR_TO_BIRTH,
    OWN_CAR_AGE / NULLIF(-emp / 365.25, 0)                   AS AF_CAR_TO_EMPLOYED,
    AMT_INCOME_TOTAL / NULLIF(age_years, 0)                  AS AF_INCOME_PER_AGE,
    AMT_CREDIT / NULLIF(age_years, 0)                        AS AF_CREDIT_PER_AGE,
    -- Family and per-person capacity
    AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)            AS AF_INCOME_PER_PERSON,
    AMT_INCOME_TOTAL / (1.0 + COALESCE(CNT_CHILDREN, 0))     AS AF_INCOME_PER_CHILD,
    CNT_CHILDREN / NULLIF(CNT_FAM_MEMBERS, 0)                AS AF_CHILDREN_RATIO,
    CNT_FAM_MEMBERS - COALESCE(CNT_CHILDREN, 0)              AS AF_N_ADULTS,
    AMT_CREDIT / NULLIF(CNT_FAM_MEMBERS, 0)                  AS AF_CREDIT_PER_PERSON,
    AMT_ANNUITY / NULLIF(CNT_FAM_MEMBERS, 0)                 AS AF_ANNUITY_PER_PERSON,
    -- EXT_SOURCE summaries, products, differences and age interactions
    list_avg(ext)                                            AS AF_EXT_MEAN,
    list_min(ext)                                            AS AF_EXT_MIN,
    list_max(ext)                                            AS AF_EXT_MAX,
    list_aggregate(ext, 'stddev_samp')                       AS AF_EXT_STD,
    list_sum(ext)                                            AS AF_EXT_SUM,
    3 - len(ext)                                             AS AF_EXT_N_MISSING,
    (COALESCE(0.2 * EXT_SOURCE_1, 0)
     + COALESCE(0.4 * EXT_SOURCE_2, 0)
     + COALESCE(0.4 * EXT_SOURCE_3, 0))
    / NULLIF(
        (EXT_SOURCE_1 IS NOT NULL)::INT * 0.2
        + (EXT_SOURCE_2 IS NOT NULL)::INT * 0.4
        + (EXT_SOURCE_3 IS NOT NULL)::INT * 0.4, 0)          AS AF_EXT_WEIGHTED,
    EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3               AS AF_EXT_PROD_123,
    EXT_SOURCE_1 * EXT_SOURCE_2                              AS AF_EXT_PROD_12,
    EXT_SOURCE_1 * EXT_SOURCE_3                              AS AF_EXT_PROD_13,
    EXT_SOURCE_2 * EXT_SOURCE_3                              AS AF_EXT_PROD_23,
    EXT_SOURCE_1 - EXT_SOURCE_2                              AS AF_EXT_DIFF_12,
    EXT_SOURCE_2 - EXT_SOURCE_3                              AS AF_EXT_DIFF_23,
    EXT_SOURCE_1 - EXT_SOURCE_3                              AS AF_EXT_DIFF_13,
    EXT_SOURCE_2 / NULLIF(EXT_SOURCE_3, 0)                   AS AF_EXT_RATIO_23,
    EXT_SOURCE_1 / NULLIF(EXT_SOURCE_2, 0)                   AS AF_EXT_RATIO_12,
    list_avg(ext) * age_years                                AS AF_EXT_MEAN_X_AGE,
    list_avg(ext) / NULLIF(age_years, 0)                     AS AF_EXT_MEAN_DIV_AGE,
    EXT_SOURCE_1 / NULLIF(age_years, 0)                      AS AF_EXT1_DIV_AGE,
    EXT_SOURCE_2 * (AMT_CREDIT / NULLIF(AMT_ANNUITY, 0))     AS AF_EXT2_X_TERM,
    EXT_SOURCE_3 * (AMT_CREDIT / NULLIF(AMT_ANNUITY, 0))     AS AF_EXT3_X_TERM,
    -- Flags, social circle and bureau enquiries
    {_DOCS}                                                  AS AF_N_DOCUMENTS,
    {_CONTACTS}                                              AS AF_N_CONTACTS,
    {_MISMATCH}                                              AS AF_REGION_MISMATCH,
    DEF_30_CNT_SOCIAL_CIRCLE / NULLIF(OBS_30_CNT_SOCIAL_CIRCLE, 0) AS AF_DEF30_RATIO,
    DEF_60_CNT_SOCIAL_CIRCLE / NULLIF(OBS_60_CNT_SOCIAL_CIRCLE, 0) AS AF_DEF60_RATIO,
    REGION_RATING_CLIENT + REGION_RATING_CLIENT_W_CITY       AS AF_REGION_RATING_SUM,
    CASE WHEN AMT_REQ_CREDIT_BUREAU_YEAR IS NULL THEN NULL ELSE
        COALESCE(AMT_REQ_CREDIT_BUREAU_HOUR, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_DAY, 0)
        + COALESCE(AMT_REQ_CREDIT_BUREAU_WEEK, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_MON, 0)
        + COALESCE(AMT_REQ_CREDIT_BUREAU_QRT, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_YEAR, 0)
    END                                                      AS AF_BUREAU_REQ_SUM,
    CASE WHEN AMT_REQ_CREDIT_BUREAU_YEAR IS NULL THEN NULL ELSE
        COALESCE(AMT_REQ_CREDIT_BUREAU_HOUR > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_DAY > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_WEEK > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_MON > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_QRT > 0, false)::INT
        + (AMT_REQ_CREDIT_BUREAU_YEAR > 0)::INT
    END                                                      AS AF_BUREAU_REQ_NONZERO,
    (COALESCE(AMT_REQ_CREDIT_BUREAU_HOUR, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_DAY, 0)
     + COALESCE(AMT_REQ_CREDIT_BUREAU_WEEK, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_MON, 0))
    / NULLIF(
        COALESCE(AMT_REQ_CREDIT_BUREAU_HOUR, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_DAY, 0)
        + COALESCE(AMT_REQ_CREDIT_BUREAU_WEEK, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_MON, 0)
        + COALESCE(AMT_REQ_CREDIT_BUREAU_QRT, 0) + COALESCE(AMT_REQ_CREDIT_BUREAU_YEAR, 0), 0
    )                                                        AS AF_BUREAU_REQ_RECENT_SHARE
FROM a
"""

BUREAU_FULL_SQL = f"""
WITH bb AS (
    SELECT SK_ID_BUREAU,
           count(*)                                                       AS bb_months,
           min(MONTHS_BALANCE)                                            AS bb_min_m,
           max(MONTHS_BALANCE)                                            AS bb_max_m,
           avg((STATUS = '0')::INT)                                       AS bb_share_0,
           avg((STATUS = 'C')::INT)                                       AS bb_share_c,
           avg((STATUS = 'X')::INT)                                       AS bb_share_x,
           avg(({_LATE})::INT)                                            AS bb_dpd_share,
           avg(({_SEVERE})::INT)                                          AS bb_dpd_severe,
           max(TRY_CAST(STATUS AS INTEGER))                               AS bb_worst_status,
           -max(MONTHS_BALANCE) FILTER (WHERE {_LATE})                    AS bb_m_since_dpd,
           avg(({_LATE})::INT) FILTER (WHERE MONTHS_BALANCE >= -12)       AS bb_dpd_l12,
           max(TRY_CAST(STATUS AS INTEGER)) FILTER (WHERE MONTHS_BALANCE >= -12) AS bb_worst_l12,
           avg(({_LATE})::INT) FILTER (WHERE MONTHS_BALANCE >= -24)       AS bb_dpd_l24
    FROM bureau_balance
    GROUP BY SK_ID_BUREAU
),
b AS (
    SELECT b.*,
           bb.bb_months, bb.bb_share_0, bb.bb_share_c, bb.bb_share_x,
           bb.bb_dpd_share, bb.bb_dpd_severe, bb.bb_worst_status,
           bb.bb_m_since_dpd, bb.bb_dpd_l12, bb.bb_worst_l12, bb.bb_dpd_l24,
           b.AMT_CREDIT_SUM_DEBT / NULLIF(b.AMT_CREDIT_SUM, 0)            AS debt_to_credit,
           b.AMT_CREDIT_SUM - b.AMT_CREDIT_SUM_DEBT                       AS headroom,
           b.AMT_CREDIT_SUM_OVERDUE / NULLIF(b.AMT_CREDIT_SUM_DEBT, 0)    AS overdue_to_debt,
           b.AMT_CREDIT_MAX_OVERDUE / NULLIF(b.AMT_CREDIT_SUM, 0)         AS max_ovd_to_credit,
           b.AMT_CREDIT_SUM_DEBT / NULLIF(b.AMT_CREDIT_SUM_LIMIT, 0)      AS limit_util,
           b.DAYS_CREDIT_ENDDATE - b.DAYS_CREDIT                          AS planned_dur,
           b.DAYS_ENDDATE_FACT - b.DAYS_CREDIT_ENDDATE                    AS early_payoff,
           b.AMT_CREDIT_SUM / NULLIF(greatest(b.DAYS_CREDIT_ENDDATE - b.DAYS_CREDIT, 1), 0)
                                                                          AS credit_per_day,
           (b.CREDIT_ACTIVE = 'Active')                                   AS is_act,
           (b.CREDIT_ACTIVE = 'Closed')                                   AS is_cls
    FROM bureau b
    LEFT JOIN bb USING (SK_ID_BUREAU)
)
SELECT
    SK_ID_CURR,
    count(*)                                                              AS BF_N_CREDITS,
    count(*) FILTER (WHERE is_act)                                        AS BF_N_ACTIVE,
    count(*) FILTER (WHERE is_cls)                                        AS BF_N_CLOSED,
    count(*) FILTER (WHERE CREDIT_ACTIVE IN ('Bad debt', 'Sold'))         AS BF_N_BAD_DEBT,
    avg(is_act::INT)                                                      AS BF_ACTIVE_SHARE,
    avg(is_cls::INT)                                                      AS BF_CLOSED_SHARE,
    count(DISTINCT CREDIT_TYPE)                                           AS BF_N_TYPES,
    count(*) FILTER (WHERE CREDIT_TYPE = 'Microloan')                     AS BF_N_MICROLOAN,
    avg((CREDIT_TYPE = 'Microloan')::INT)                                 AS BF_SHARE_MICROLOAN,
    count(*) FILTER (WHERE CREDIT_TYPE = 'Credit card')                   AS BF_N_CREDIT_CARD,
    avg((CREDIT_TYPE = 'Credit card')::INT)                               AS BF_SHARE_CREDIT_CARD,
    count(*) FILTER (WHERE CREDIT_TYPE = 'Consumer credit')               AS BF_N_CONSUMER,
    count(*) FILTER (WHERE CREDIT_TYPE = 'Mortgage')                      AS BF_N_MORTGAGE,
    count(*) FILTER (WHERE CREDIT_TYPE = 'Car loan')                      AS BF_N_CAR_LOAN,
    count(*) FILTER (WHERE CNT_CREDIT_PROLONG > 0)                        AS BF_N_PROLONG,
    sum(CNT_CREDIT_PROLONG)                                               AS BF_PROLONG_SUM,
    -- Time spans
    max(DAYS_CREDIT)                                                      AS BF_DAYS_CREDIT_MAX,
    min(DAYS_CREDIT)                                                      AS BF_DAYS_CREDIT_MIN,
    avg(DAYS_CREDIT)                                                      AS BF_DAYS_CREDIT_MEAN,
    stddev_samp(DAYS_CREDIT)                                              AS BF_DAYS_CREDIT_STD,
    (max(DAYS_CREDIT) - min(DAYS_CREDIT)) / NULLIF(count(*) - 1, 0)       AS BF_DAYS_CREDIT_GAP,
    max(DAYS_CREDIT_ENDDATE)                                              AS BF_ENDDATE_MAX,
    min(DAYS_CREDIT_ENDDATE)                                              AS BF_ENDDATE_MIN,
    avg(DAYS_CREDIT_ENDDATE)                                              AS BF_ENDDATE_MEAN,
    sum(DAYS_CREDIT_ENDDATE) FILTER (WHERE DAYS_CREDIT_ENDDATE > 0)       AS BF_FUTURE_END_SUM,
    max(DAYS_ENDDATE_FACT)                                                AS BF_ENDFACT_MAX,
    avg(DAYS_ENDDATE_FACT)                                                AS BF_ENDFACT_MEAN,
    avg(planned_dur)                                                      AS BF_DURATION_MEAN,
    max(planned_dur)                                                      AS BF_DURATION_MAX,
    min(planned_dur)                                                      AS BF_DURATION_MIN,
    max(DAYS_CREDIT_UPDATE)                                               AS BF_UPDATE_MAX,
    avg(DAYS_CREDIT_UPDATE)                                               AS BF_UPDATE_MEAN,
    -- Amounts and per-loan ratios
    sum(AMT_CREDIT_SUM)                                                   AS BF_CREDIT_SUM,
    avg(AMT_CREDIT_SUM)                                                   AS BF_CREDIT_MEAN,
    max(AMT_CREDIT_SUM)                                                   AS BF_CREDIT_MAX,
    min(AMT_CREDIT_SUM)                                                   AS BF_CREDIT_MIN,
    stddev_samp(AMT_CREDIT_SUM)                                           AS BF_CREDIT_STD,
    sum(AMT_CREDIT_SUM_DEBT)                                              AS BF_DEBT_SUM,
    avg(AMT_CREDIT_SUM_DEBT)                                              AS BF_DEBT_MEAN,
    max(AMT_CREDIT_SUM_DEBT)                                              AS BF_DEBT_MAX,
    min(AMT_CREDIT_SUM_DEBT)                                              AS BF_DEBT_MIN,
    sum(AMT_CREDIT_SUM_LIMIT)                                             AS BF_LIMIT_SUM,
    avg(AMT_CREDIT_SUM_LIMIT)                                             AS BF_LIMIT_MEAN,
    max(AMT_CREDIT_SUM_LIMIT)                                             AS BF_LIMIT_MAX,
    sum(AMT_CREDIT_SUM_OVERDUE)                                           AS BF_OVERDUE_SUM,
    max(AMT_CREDIT_SUM_OVERDUE)                                           AS BF_OVERDUE_MAX,
    avg(AMT_CREDIT_SUM_OVERDUE)                                           AS BF_OVERDUE_MEAN,
    count(*) FILTER (WHERE AMT_CREDIT_SUM_OVERDUE > 0)                    AS BF_N_OVERDUE_AMT,
    max(AMT_CREDIT_MAX_OVERDUE)                                           AS BF_MAX_OVERDUE_MAX,
    avg(AMT_CREDIT_MAX_OVERDUE)                                           AS BF_MAX_OVERDUE_MEAN,
    sum(AMT_CREDIT_MAX_OVERDUE)                                           AS BF_MAX_OVERDUE_SUM,
    count(*) FILTER (WHERE AMT_CREDIT_MAX_OVERDUE > 0)                    AS BF_N_MAX_OVERDUE,
    max(CREDIT_DAY_OVERDUE)                                               AS BF_DAY_OVERDUE_MAX,
    avg(CREDIT_DAY_OVERDUE)                                               AS BF_DAY_OVERDUE_MEAN,
    count(*) FILTER (WHERE CREDIT_DAY_OVERDUE > 0)                        AS BF_N_OVERDUE_DAYS,
    sum(AMT_ANNUITY)                                                      AS BF_ANNUITY_SUM,
    avg(AMT_ANNUITY)                                                      AS BF_ANNUITY_MEAN,
    max(AMT_ANNUITY)                                                      AS BF_ANNUITY_MAX,
    sum(AMT_CREDIT_SUM_DEBT) / NULLIF(sum(AMT_CREDIT_SUM), 0)             AS BF_DEBT_TO_CREDIT_TOT,
    avg(debt_to_credit)                                                   AS BF_DEBT_TO_CREDIT_MEAN,
    max(debt_to_credit)                                                   AS BF_DEBT_TO_CREDIT_MAX,
    min(debt_to_credit)                                                   AS BF_DEBT_TO_CREDIT_MIN,
    stddev_samp(debt_to_credit)                                           AS BF_DEBT_TO_CREDIT_STD,
    sum(headroom)                                                         AS BF_HEADROOM_SUM,
    avg(headroom)                                                         AS BF_HEADROOM_MEAN,
    min(headroom)                                                         AS BF_HEADROOM_MIN,
    max(overdue_to_debt)                                                  AS BF_OVD_TO_DEBT_MAX,
    max(max_ovd_to_credit)                                                AS BF_MAX_OVD_TO_CRED_MAX,
    avg(max_ovd_to_credit)                                               AS BF_MAX_OVD_TO_CRED_MEAN,
    avg(limit_util)                                                       AS BF_LIMIT_UTIL_MEAN,
    max(limit_util)                                                       AS BF_LIMIT_UTIL_MAX,
    avg(credit_per_day)                                                   AS BF_CREDIT_PER_DAY_MEAN,
    max(credit_per_day)                                                   AS BF_CREDIT_PER_DAY_MAX,
    -- Active credits
    sum(AMT_CREDIT_SUM) FILTER (WHERE is_act)                             AS BF_ACT_CREDIT_SUM,
    avg(AMT_CREDIT_SUM) FILTER (WHERE is_act)                             AS BF_ACT_CREDIT_MEAN,
    max(AMT_CREDIT_SUM) FILTER (WHERE is_act)                             AS BF_ACT_CREDIT_MAX,
    sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE is_act)                        AS BF_ACT_DEBT_SUM,
    avg(AMT_CREDIT_SUM_DEBT) FILTER (WHERE is_act)                        AS BF_ACT_DEBT_MEAN,
    max(AMT_CREDIT_SUM_DEBT) FILTER (WHERE is_act)                        AS BF_ACT_DEBT_MAX,
    sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE is_act)
        / NULLIF(sum(AMT_CREDIT_SUM) FILTER (WHERE is_act), 0)           AS BF_ACT_DEBT_TO_CRED_TOT,
    avg(debt_to_credit) FILTER (WHERE is_act)                           AS BF_ACT_DEBT_TO_CRED_MEAN,
    max(debt_to_credit) FILTER (WHERE is_act)                            AS BF_ACT_DEBT_TO_CRED_MAX,
    sum(AMT_CREDIT_SUM_OVERDUE) FILTER (WHERE is_act)                     AS BF_ACT_OVERDUE_SUM,
    max(AMT_CREDIT_MAX_OVERDUE) FILTER (WHERE is_act)                     AS BF_ACT_MAX_OVERDUE_MAX,
    max(CREDIT_DAY_OVERDUE) FILTER (WHERE is_act)                         AS BF_ACT_DAY_OVERDUE_MAX,
    max(DAYS_CREDIT) FILTER (WHERE is_act)                                AS BF_ACT_DAYS_CREDIT_MAX,
    avg(DAYS_CREDIT) FILTER (WHERE is_act)                               AS BF_ACT_DAYS_CREDIT_MEAN,
    max(DAYS_CREDIT_ENDDATE) FILTER (WHERE is_act)                        AS BF_ACT_ENDDATE_MAX,
    min(DAYS_CREDIT_ENDDATE) FILTER (WHERE is_act)                        AS BF_ACT_ENDDATE_MIN,
    avg(DAYS_CREDIT_ENDDATE) FILTER (WHERE is_act)                        AS BF_ACT_ENDDATE_MEAN,
    sum(AMT_ANNUITY) FILTER (WHERE is_act)                                AS BF_ACT_ANNUITY_SUM,
    sum(AMT_CREDIT_SUM_LIMIT) FILTER (WHERE is_act)                       AS BF_ACT_LIMIT_SUM,
    count(*) FILTER (WHERE is_act AND DAYS_CREDIT_ENDDATE < 0)            AS BF_ACT_N_PAST_ENDDATE,
    -- Closed credits
    sum(AMT_CREDIT_SUM) FILTER (WHERE is_cls)                             AS BF_CLS_CREDIT_SUM,
    avg(AMT_CREDIT_SUM) FILTER (WHERE is_cls)                             AS BF_CLS_CREDIT_MEAN,
    max(AMT_CREDIT_SUM) FILTER (WHERE is_cls)                             AS BF_CLS_CREDIT_MAX,
    max(AMT_CREDIT_MAX_OVERDUE) FILTER (WHERE is_cls)                     AS BF_CLS_MAX_OVERDUE_MAX,
    avg(AMT_CREDIT_MAX_OVERDUE) FILTER (WHERE is_cls)                    AS BF_CLS_MAX_OVERDUE_MEAN,
    max(DAYS_CREDIT) FILTER (WHERE is_cls)                                AS BF_CLS_DAYS_CREDIT_MAX,
    max(DAYS_ENDDATE_FACT) FILTER (WHERE is_cls)                          AS BF_CLS_ENDFACT_MAX,
    avg(early_payoff) FILTER (WHERE is_cls)                             AS BF_CLS_EARLY_PAYOFF_MEAN,
    max(early_payoff) FILTER (WHERE is_cls)                              AS BF_CLS_EARLY_PAYOFF_MAX,
    min(early_payoff) FILTER (WHERE is_cls)                              AS BF_CLS_EARLY_PAYOFF_MIN,
    avg(planned_dur) FILTER (WHERE is_cls)                                AS BF_CLS_DURATION_MEAN,
    -- Recent windows: last 12 and 24 months
    count(*) FILTER (WHERE DAYS_CREDIT >= -365)                           AS BF_L12_N,
    count(*) FILTER (WHERE DAYS_CREDIT >= -365 AND is_act)                AS BF_L12_N_ACTIVE,
    sum(AMT_CREDIT_SUM) FILTER (WHERE DAYS_CREDIT >= -365)                AS BF_L12_CREDIT_SUM,
    avg(AMT_CREDIT_SUM) FILTER (WHERE DAYS_CREDIT >= -365)                AS BF_L12_CREDIT_MEAN,
    sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE DAYS_CREDIT >= -365)           AS BF_L12_DEBT_SUM,
    avg(debt_to_credit) FILTER (WHERE DAYS_CREDIT >= -365)                AS BF_L12_DEBT_TO_CRED,
    max(AMT_CREDIT_MAX_OVERDUE) FILTER (WHERE DAYS_CREDIT >= -365)        AS BF_L12_OVERDUE_MAX,
    count(*) FILTER (WHERE DAYS_CREDIT >= -365)::DOUBLE / count(*)        AS BF_L12_SHARE,
    count(*) FILTER (WHERE DAYS_CREDIT >= -730)                           AS BF_L24_N,
    count(*) FILTER (WHERE DAYS_CREDIT >= -730 AND is_act)                AS BF_L24_N_ACTIVE,
    sum(AMT_CREDIT_SUM) FILTER (WHERE DAYS_CREDIT >= -730)                AS BF_L24_CREDIT_SUM,
    sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE DAYS_CREDIT >= -730)           AS BF_L24_DEBT_SUM,
    avg(debt_to_credit) FILTER (WHERE DAYS_CREDIT >= -730)                AS BF_L24_DEBT_TO_CRED,
    max(AMT_CREDIT_MAX_OVERDUE) FILTER (WHERE DAYS_CREDIT >= -730)        AS BF_L24_OVERDUE_MAX,
    count(*) FILTER (WHERE DAYS_CREDIT >= -730)::DOUBLE / count(*)        AS BF_L24_SHARE,
    -- Microloan and external credit-card risk
    sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE CREDIT_TYPE = 'Microloan')     AS BF_MICRO_DEBT_SUM,
    max(AMT_CREDIT_MAX_OVERDUE) FILTER (WHERE CREDIT_TYPE = 'Microloan')  AS BF_MICRO_OVERDUE_MAX,
    sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE CREDIT_TYPE = 'Credit card')   AS BF_CC_DEBT_SUM,
    avg(debt_to_credit) FILTER (WHERE CREDIT_TYPE = 'Credit card')        AS BF_CC_DEBT_TO_CRED,
    -- Bureau balance summaries
    count(bb_months)                                                      AS BF_BB_N_LOANS,
    avg(bb_months)                                                        AS BF_BB_MONTHS_MEAN,
    max(bb_months)                                                        AS BF_BB_MONTHS_MAX,
    sum(bb_months)                                                        AS BF_BB_MONTHS_SUM,
    avg(bb_dpd_share)                                                     AS BF_BB_DPD_SHARE_MEAN,
    max(bb_dpd_share)                                                     AS BF_BB_DPD_SHARE_MAX,
    max(bb_dpd_severe)                                                    AS BF_BB_DPD_SEVERE_MAX,
    avg(bb_worst_status)                                                  AS BF_BB_WORST_MEAN,
    max(bb_worst_status)                                                  AS BF_BB_WORST_MAX,
    min(bb_m_since_dpd)                                                   AS BF_BB_M_SINCE_DPD_MIN,
    avg(bb_m_since_dpd)                                                   AS BF_BB_M_SINCE_DPD_MEAN,
    avg(bb_dpd_l12)                                                       AS BF_BB_DPD_L12_MEAN,
    max(bb_dpd_l12)                                                       AS BF_BB_DPD_L12_MAX,
    max(bb_worst_l12)                                                     AS BF_BB_WORST_L12_MAX,
    avg(bb_dpd_l24)                                                       AS BF_BB_DPD_L24_MEAN,
    avg(bb_share_0)                                                       AS BF_BB_SHARE_0_MEAN,
    avg(bb_share_c)                                                       AS BF_BB_SHARE_C_MEAN,
    avg(bb_share_x)                                                       AS BF_BB_SHARE_X_MEAN,
    avg(bb_dpd_share) FILTER (WHERE is_act)                               AS BF_BB_ACT_DPD_MEAN,
    max(bb_worst_status) FILTER (WHERE is_act)                            AS BF_BB_ACT_WORST_MAX
FROM b
GROUP BY SK_ID_CURR
"""

PREVIOUS_FULL_SQL = f"""
WITH p AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        NAME_CONTRACT_TYPE,
        NAME_CONTRACT_STATUS,
        CODE_REJECT_REASON,
        NAME_PRODUCT_TYPE,
        NAME_YIELD_GROUP,
        AMT_APPLICATION,
        AMT_CREDIT,
        AMT_ANNUITY,
        AMT_DOWN_PAYMENT,
        AMT_GOODS_PRICE,
        RATE_DOWN_PAYMENT,
        CNT_PAYMENT,
        DAYS_DECISION,
        HOUR_APPR_PROCESS_START,
        SELLERPLACE_AREA,
        NFLAG_INSURED_ON_APPROVAL,
        NULLIF(DAYS_FIRST_DRAWING, {DAYS_SENTINEL})        AS d_first_draw,
        NULLIF(DAYS_FIRST_DUE, {DAYS_SENTINEL})            AS d_first_due,
        NULLIF(DAYS_LAST_DUE_1ST_VERSION, {DAYS_SENTINEL}) AS d_last_due_1st,
        NULLIF(DAYS_LAST_DUE, {DAYS_SENTINEL})             AS d_last_due,
        NULLIF(DAYS_TERMINATION, {DAYS_SENTINEL})          AS d_term,
        (NAME_CONTRACT_STATUS = 'Approved')                AS is_app,
        (NAME_CONTRACT_STATUS = 'Refused')                 AS is_ref,
        (NAME_CONTRACT_STATUS = 'Canceled')                AS is_can,
        AMT_CREDIT / NULLIF(AMT_APPLICATION, 0)            AS cred_to_app,
        AMT_CREDIT - AMT_APPLICATION                       AS cred_minus_app,
        AMT_CREDIT / NULLIF(AMT_GOODS_PRICE, 0)            AS cred_to_goods,
        AMT_CREDIT / NULLIF(AMT_ANNUITY, 0)                AS loan_term,
        CASE WHEN CNT_PAYMENT > 0 AND AMT_CREDIT > 0 AND AMT_ANNUITY > 0
             THEN AMT_ANNUITY * CNT_PAYMENT / AMT_CREDIT - 1 END AS simple_rate,
        CASE WHEN CNT_PAYMENT > 0 AND AMT_CREDIT > 0 AND AMT_ANNUITY > 0
             THEN (AMT_ANNUITY * CNT_PAYMENT / AMT_CREDIT - 1) / CNT_PAYMENT END AS monthly_rate,
        CASE NAME_YIELD_GROUP
             WHEN 'low_action' THEN 1.0
             WHEN 'low_normal' THEN 2.0
             WHEN 'middle' THEN 3.0
             WHEN 'high' THEN 4.0
             ELSE NULL END                                 AS yield_num
    FROM previous
)
SELECT
    SK_ID_CURR,
    count(*)                                                              AS PF_N_APPS,
    count(*) FILTER (WHERE is_app)                                        AS PF_N_APPROVED,
    count(*) FILTER (WHERE is_ref)                                        AS PF_N_REFUSED,
    count(*) FILTER (WHERE is_can)                                        AS PF_N_CANCELED,
    count(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Unused offer')         AS PF_N_UNUSED,
    avg(is_app::INT)                                                      AS PF_APPROVED_SHARE,
    avg(is_ref::INT)                                                      AS PF_REFUSED_SHARE,
    avg(is_can::INT)                                                      AS PF_CANCELED_SHARE,
    -- Contract, product, yield and reject breakdowns
    count(*) FILTER (WHERE NAME_CONTRACT_TYPE = 'Cash loans')             AS PF_N_CASH,
    count(*) FILTER (WHERE NAME_CONTRACT_TYPE = 'Consumer loans')         AS PF_N_CONSUMER,
    count(*) FILTER (WHERE NAME_CONTRACT_TYPE = 'Revolving loans')        AS PF_N_REVOLVING,
    avg((NAME_CONTRACT_TYPE = 'Cash loans')::INT)                         AS PF_SHARE_CASH,
    avg((NAME_CONTRACT_TYPE = 'Revolving loans')::INT)                    AS PF_SHARE_REVOLVING,
    avg((NAME_PRODUCT_TYPE = 'x-sell')::INT)                              AS PF_SHARE_XSELL,
    avg((NAME_PRODUCT_TYPE = 'walk-in')::INT)                             AS PF_SHARE_WALKIN,
    avg(yield_num)                                                        AS PF_YIELD_MEAN,
    max(yield_num)                                                        AS PF_YIELD_MAX,
    avg((NAME_YIELD_GROUP = 'high')::INT)                                 AS PF_SHARE_YIELD_HIGH,
    avg((NAME_YIELD_GROUP IN ('low_normal', 'low_action'))::INT)          AS PF_SHARE_YIELD_LOW,
    count(*) FILTER (WHERE CODE_REJECT_REASON = 'HC')                     AS PF_N_REJ_HC,
    count(*) FILTER (WHERE CODE_REJECT_REASON = 'LIMIT')                  AS PF_N_REJ_LIMIT,
    count(*) FILTER (WHERE CODE_REJECT_REASON = 'SCO')                    AS PF_N_REJ_SCO,
    count(*) FILTER (WHERE CODE_REJECT_REASON = 'SCOFR')                  AS PF_N_REJ_SCOFR,
    avg((CODE_REJECT_REASON = 'HC')::INT)                                 AS PF_SHARE_REJ_HC,
    avg((CODE_REJECT_REASON = 'LIMIT')::INT)                              AS PF_SHARE_REJ_LIMIT,
    avg((CODE_REJECT_REASON = 'SCO')::INT)                                AS PF_SHARE_REJ_SCO,
    avg(NFLAG_INSURED_ON_APPROVAL)                                        AS PF_INSURED_SHARE,
    -- All applications numeric aggregates
    avg(AMT_APPLICATION)                                                  AS PF_ASKED_MEAN,
    max(AMT_APPLICATION)                                                  AS PF_ASKED_MAX,
    min(AMT_APPLICATION)                                                  AS PF_ASKED_MIN,
    sum(AMT_APPLICATION)                                                  AS PF_ASKED_SUM,
    avg(AMT_CREDIT)                                                       AS PF_CREDIT_MEAN,
    max(AMT_CREDIT)                                                       AS PF_CREDIT_MAX,
    min(AMT_CREDIT)                                                       AS PF_CREDIT_MIN,
    sum(AMT_CREDIT)                                                       AS PF_CREDIT_SUM,
    avg(AMT_ANNUITY)                                                      AS PF_ANNUITY_MEAN,
    max(AMT_ANNUITY)                                                      AS PF_ANNUITY_MAX,
    min(AMT_ANNUITY)                                                      AS PF_ANNUITY_MIN,
    sum(AMT_ANNUITY)                                                      AS PF_ANNUITY_SUM,
    avg(AMT_DOWN_PAYMENT)                                                 AS PF_DOWN_MEAN,
    max(AMT_DOWN_PAYMENT)                                                 AS PF_DOWN_MAX,
    avg(RATE_DOWN_PAYMENT)                                                AS PF_DOWN_RATE_MEAN,
    max(RATE_DOWN_PAYMENT)                                                AS PF_DOWN_RATE_MAX,
    avg(CNT_PAYMENT)                                                      AS PF_CNT_PAY_MEAN,
    max(CNT_PAYMENT)                                                      AS PF_CNT_PAY_MAX,
    min(CNT_PAYMENT)                                                      AS PF_CNT_PAY_MIN,
    sum(CNT_PAYMENT)                                                      AS PF_CNT_PAY_SUM,
    max(DAYS_DECISION)                                                    AS PF_DAYS_DEC_MAX,
    min(DAYS_DECISION)                                                    AS PF_DAYS_DEC_MIN,
    avg(DAYS_DECISION)                                                    AS PF_DAYS_DEC_MEAN,
    stddev_samp(DAYS_DECISION)                                            AS PF_DAYS_DEC_STD,
    avg(cred_to_app)                                                      AS PF_CRED_TO_APP_MEAN,
    max(cred_to_app)                                                      AS PF_CRED_TO_APP_MAX,
    min(cred_to_app)                                                      AS PF_CRED_TO_APP_MIN,
    stddev_samp(cred_to_app)                                              AS PF_CRED_TO_APP_STD,
    avg(cred_minus_app)                                                   AS PF_CRED_MINUS_APP_MEAN,
    min(cred_minus_app)                                                   AS PF_CRED_MINUS_APP_MIN,
    max(cred_minus_app)                                                   AS PF_CRED_MINUS_APP_MAX,
    avg(cred_to_goods)                                                    AS PF_CRED_TO_GOODS_MEAN,
    max(cred_to_goods)                                                    AS PF_CRED_TO_GOODS_MAX,
    avg(simple_rate)                                                      AS PF_RATE_MEAN,
    max(simple_rate)                                                      AS PF_RATE_MAX,
    min(simple_rate)                                                      AS PF_RATE_MIN,
    stddev_samp(simple_rate)                                              AS PF_RATE_STD,
    avg(monthly_rate)                                                     AS PF_MRATE_MEAN,
    max(monthly_rate)                                                     AS PF_MRATE_MAX,
    avg(HOUR_APPR_PROCESS_START)                                          AS PF_HOUR_MEAN,
    avg(SELLERPLACE_AREA)                                                 AS PF_SELLER_AREA_MEAN,
    -- Approved-only aggregates
    avg(AMT_CREDIT) FILTER (WHERE is_app)                                 AS PF_APP_CREDIT_MEAN,
    max(AMT_CREDIT) FILTER (WHERE is_app)                                 AS PF_APP_CREDIT_MAX,
    min(AMT_CREDIT) FILTER (WHERE is_app)                                 AS PF_APP_CREDIT_MIN,
    sum(AMT_CREDIT) FILTER (WHERE is_app)                                 AS PF_APP_CREDIT_SUM,
    avg(AMT_ANNUITY) FILTER (WHERE is_app)                                AS PF_APP_ANNUITY_MEAN,
    max(AMT_ANNUITY) FILTER (WHERE is_app)                                AS PF_APP_ANNUITY_MAX,
    sum(AMT_ANNUITY) FILTER (WHERE is_app)                                AS PF_APP_ANNUITY_SUM,
    avg(cred_to_app) FILTER (WHERE is_app)                               AS PF_APP_CRED_TO_APP_MEAN,
    min(cred_to_app) FILTER (WHERE is_app)                                AS PF_APP_CRED_TO_APP_MIN,
    max(cred_to_app) FILTER (WHERE is_app)                                AS PF_APP_CRED_TO_APP_MAX,
    avg(cred_to_goods) FILTER (WHERE is_app)                              AS PF_APP_CRED_TO_GOODS,
    avg(RATE_DOWN_PAYMENT) FILTER (WHERE is_app)                          AS PF_APP_DOWN_RATE_MEAN,
    avg(CNT_PAYMENT) FILTER (WHERE is_app)                                AS PF_APP_CNT_PAY_MEAN,
    max(CNT_PAYMENT) FILTER (WHERE is_app)                                AS PF_APP_CNT_PAY_MAX,
    sum(CNT_PAYMENT) FILTER (WHERE is_app)                                AS PF_APP_CNT_PAY_SUM,
    avg(simple_rate) FILTER (WHERE is_app)                                AS PF_APP_RATE_MEAN,
    max(simple_rate) FILTER (WHERE is_app)                                AS PF_APP_RATE_MAX,
    min(simple_rate) FILTER (WHERE is_app)                                AS PF_APP_RATE_MIN,
    avg(monthly_rate) FILTER (WHERE is_app)                               AS PF_APP_MRATE_MEAN,
    max(DAYS_DECISION) FILTER (WHERE is_app)                              AS PF_APP_DAYS_DEC_MAX,
    min(DAYS_DECISION) FILTER (WHERE is_app)                              AS PF_APP_DAYS_DEC_MIN,
    avg(DAYS_DECISION) FILTER (WHERE is_app)                              AS PF_APP_DAYS_DEC_MEAN,
    avg(d_last_due - d_last_due_1st) FILTER (WHERE is_app)                AS PF_APP_DUE_DIFF_MEAN,
    min(d_last_due - d_last_due_1st) FILTER (WHERE is_app)                AS PF_APP_DUE_DIFF_MIN,
    max(d_last_due - d_last_due_1st) FILTER (WHERE is_app)                AS PF_APP_DUE_DIFF_MAX,
    max(d_last_due) FILTER (WHERE is_app)                                 AS PF_APP_LAST_DUE_MAX,
    max(d_term) FILTER (WHERE is_app)                                     AS PF_APP_TERM_MAX,
    count(*) FILTER (WHERE is_app AND d_term IS NULL AND d_first_due IS NOT NULL)
                                                                          AS PF_APP_N_STILL_OPEN,
    avg(yield_num) FILTER (WHERE is_app)                                  AS PF_APP_YIELD_MEAN,
    avg((NAME_YIELD_GROUP = 'high')::INT) FILTER (WHERE is_app)          AS PF_APP_SHARE_YIELD_HIGH,
    -- Refused-only aggregates
    avg(AMT_APPLICATION) FILTER (WHERE is_ref)                            AS PF_REF_ASKED_MEAN,
    max(AMT_APPLICATION) FILTER (WHERE is_ref)                            AS PF_REF_ASKED_MAX,
    avg(AMT_CREDIT) FILTER (WHERE is_ref)                                 AS PF_REF_CREDIT_MEAN,
    avg(cred_to_app) FILTER (WHERE is_ref)                               AS PF_REF_CRED_TO_APP_MEAN,
    avg(CNT_PAYMENT) FILTER (WHERE is_ref)                                AS PF_REF_CNT_PAY_MEAN,
    max(DAYS_DECISION) FILTER (WHERE is_ref)                              AS PF_REF_DAYS_DEC_MAX,
    min(DAYS_DECISION) FILTER (WHERE is_ref)                              AS PF_REF_DAYS_DEC_MIN,
    avg(DAYS_DECISION) FILTER (WHERE is_ref)                              AS PF_REF_DAYS_DEC_MEAN,
    avg(simple_rate) FILTER (WHERE is_ref)                                AS PF_REF_RATE_MEAN,
    avg((NAME_CONTRACT_TYPE = 'Cash loans')::INT) FILTER (WHERE is_ref)   AS PF_REF_SHARE_CASH,
    avg((NAME_PRODUCT_TYPE = 'walk-in')::INT) FILTER (WHERE is_ref)       AS PF_REF_SHARE_WALKIN,
    max(DAYS_DECISION) FILTER (WHERE is_app)
        - max(DAYS_DECISION) FILTER (WHERE is_ref)                        AS PF_APP_MINUS_REF_DAYS,
    -- Recent windows: last 12 and 24 months
    count(*) FILTER (WHERE DAYS_DECISION >= -365)                         AS PF_L12_N,
    count(*) FILTER (WHERE is_app AND DAYS_DECISION >= -365)              AS PF_L12_N_APPROVED,
    count(*) FILTER (WHERE is_ref AND DAYS_DECISION >= -365)              AS PF_L12_N_REFUSED,
    count(*) FILTER (WHERE is_ref AND DAYS_DECISION >= -365)::DOUBLE
        / NULLIF(count(*) FILTER (WHERE DAYS_DECISION >= -365), 0)        AS PF_L12_REFUSED_SHARE,
    avg(AMT_CREDIT) FILTER (WHERE DAYS_DECISION >= -365)                  AS PF_L12_CREDIT_MEAN,
    sum(AMT_CREDIT) FILTER (WHERE is_app AND DAYS_DECISION >= -365)       AS PF_L12_APP_CREDIT_SUM,
    avg(AMT_ANNUITY) FILTER (WHERE is_app AND DAYS_DECISION >= -365)      AS PF_L12_APP_ANNUITY,
    avg(simple_rate) FILTER (WHERE is_app AND DAYS_DECISION >= -365)      AS PF_L12_APP_RATE_MEAN,
    avg(CNT_PAYMENT) FILTER (WHERE is_app AND DAYS_DECISION >= -365)      AS PF_L12_APP_CNT_PAY,
    avg(cred_to_app) FILTER (WHERE is_app AND DAYS_DECISION >= -365)      AS PF_L12_APP_CRED_TO_APP,
    count(*) FILTER (WHERE DAYS_DECISION >= -730)                         AS PF_L24_N,
    count(*) FILTER (WHERE is_app AND DAYS_DECISION >= -730)              AS PF_L24_N_APPROVED,
    count(*) FILTER (WHERE is_ref AND DAYS_DECISION >= -730)              AS PF_L24_N_REFUSED,
    count(*) FILTER (WHERE is_ref AND DAYS_DECISION >= -730)::DOUBLE
        / NULLIF(count(*) FILTER (WHERE DAYS_DECISION >= -730), 0)        AS PF_L24_REFUSED_SHARE,
    avg(AMT_CREDIT) FILTER (WHERE DAYS_DECISION >= -730)                  AS PF_L24_CREDIT_MEAN,
    avg(simple_rate) FILTER (WHERE is_app AND DAYS_DECISION >= -730)      AS PF_L24_APP_RATE_MEAN,
    avg(CNT_PAYMENT) FILTER (WHERE is_app AND DAYS_DECISION >= -730)      AS PF_L24_APP_CNT_PAY,
    -- Latest application and latest approved application
    arg_max(is_ref::INT, DAYS_DECISION)                                   AS PF_LAST_IS_REFUSED,
    arg_max(is_app::INT, DAYS_DECISION)                                   AS PF_LAST_IS_APPROVED,
    arg_max(AMT_CREDIT, DAYS_DECISION)                                    AS PF_LAST_CREDIT,
    arg_max(AMT_ANNUITY, DAYS_DECISION)                                   AS PF_LAST_ANNUITY,
    arg_max(CNT_PAYMENT, DAYS_DECISION)                                   AS PF_LAST_CNT_PAY,
    arg_max(simple_rate, DAYS_DECISION)                                   AS PF_LAST_RATE,
    arg_max(yield_num, DAYS_DECISION)                                     AS PF_LAST_YIELD,
    arg_max(cred_to_app, DAYS_DECISION)                                   AS PF_LAST_CRED_TO_APP,
    arg_max(AMT_CREDIT, DAYS_DECISION) FILTER (WHERE is_app)              AS PF_LAST_APP_CREDIT,
    arg_max(AMT_ANNUITY, DAYS_DECISION) FILTER (WHERE is_app)             AS PF_LAST_APP_ANNUITY,
    arg_max(CNT_PAYMENT, DAYS_DECISION) FILTER (WHERE is_app)             AS PF_LAST_APP_CNT_PAY,
    arg_max(simple_rate, DAYS_DECISION) FILTER (WHERE is_app)             AS PF_LAST_APP_RATE
FROM p
GROUP BY SK_ID_CURR
"""

INSTALLMENTS_FULL_SQL = """
WITH raw AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER,
        DAYS_INSTALMENT,
        DAYS_ENTRY_PAYMENT,
        AMT_INSTALMENT,
        AMT_PAYMENT,
        DAYS_ENTRY_PAYMENT IS NOT NULL                                    AS paid,
        DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT                              AS days_diff,
        greatest(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0)                 AS dpd,
        greatest(DAYS_INSTALMENT - DAYS_ENTRY_PAYMENT, 0)                 AS dbd,
        AMT_PAYMENT / NULLIF(AMT_INSTALMENT, 0)                           AS pay_ratio,
        AMT_INSTALMENT - COALESCE(AMT_PAYMENT, 0)                         AS pay_diff
    FROM installments
),
row_agg AS (
    SELECT
        SK_ID_CURR,
        count(*)                                                          AS IF_N_ROWS,
        count(DISTINCT SK_ID_PREV)                                        AS IF_N_LOANS,
        count(DISTINCT NUM_INSTALMENT_VERSION)                            AS IF_N_VERSIONS,
        max(NUM_INSTALMENT_VERSION)                                       AS IF_MAX_VERSION,
        avg((NUM_INSTALMENT_VERSION = 0)::INT)                            AS IF_SHARE_VER0,
        max(DAYS_INSTALMENT)                                              AS IF_DAYS_INST_MAX,
        min(DAYS_INSTALMENT)                                              AS IF_DAYS_INST_MIN,
        -max(DAYS_INSTALMENT) FILTER (WHERE dpd > 0)                      AS IF_DAYS_SINCE_LATE,
        -- All-time timing and payment behaviour
        avg(dpd) FILTER (WHERE paid)                                      AS IF_DPD_MEAN,
        max(dpd) FILTER (WHERE paid)                                      AS IF_DPD_MAX,
        sum(dpd) FILTER (WHERE paid)                                      AS IF_DPD_SUM,
        stddev_samp(dpd) FILTER (WHERE paid)                              AS IF_DPD_STD,
        avg(dbd) FILTER (WHERE paid)                                      AS IF_DBD_MEAN,
        max(dbd) FILTER (WHERE paid)                                      AS IF_DBD_MAX,
        sum(dbd) FILTER (WHERE paid)                                      AS IF_DBD_SUM,
        avg(days_diff) FILTER (WHERE paid)                                AS IF_DAYS_DIFF_MEAN,
        max(days_diff) FILTER (WHERE paid)                                AS IF_DAYS_DIFF_MAX,
        min(days_diff) FILTER (WHERE paid)                                AS IF_DAYS_DIFF_MIN,
        stddev_samp(days_diff) FILTER (WHERE paid)                        AS IF_DAYS_DIFF_STD,
        avg((dpd > 0)::INT) FILTER (WHERE paid)                           AS IF_SHARE_LATE,
        avg((dpd > 5)::INT) FILTER (WHERE paid)                           AS IF_SHARE_LATE5,
        avg((dpd > 15)::INT) FILTER (WHERE paid)                          AS IF_SHARE_LATE15,
        avg((dpd > 30)::INT) FILTER (WHERE paid)                          AS IF_SHARE_LATE30,
        avg(pay_ratio)                                                    AS IF_PAY_RATIO_MEAN,
        min(pay_ratio)                                                    AS IF_PAY_RATIO_MIN,
        max(pay_ratio)                                                    AS IF_PAY_RATIO_MAX,
        stddev_samp(pay_ratio)                                            AS IF_PAY_RATIO_STD,
        avg(pay_diff)                                                     AS IF_PAY_DIFF_MEAN,
        max(pay_diff)                                                     AS IF_PAY_DIFF_MAX,
        min(pay_diff)                                                     AS IF_PAY_DIFF_MIN,
        sum(pay_diff)                                                     AS IF_PAY_DIFF_SUM,
        avg((pay_diff > 0.01)::INT)                                       AS IF_SHARE_UNDERPAID,
        avg((pay_diff < -0.01)::INT)                                      AS IF_SHARE_OVERPAID,
        sum(AMT_INSTALMENT)                                               AS IF_AMT_INST_SUM,
        avg(AMT_INSTALMENT)                                               AS IF_AMT_INST_MEAN,
        max(AMT_INSTALMENT)                                               AS IF_AMT_INST_MAX,
        min(AMT_INSTALMENT)                                               AS IF_AMT_INST_MIN,
        sum(AMT_PAYMENT)                                                  AS IF_AMT_PAY_SUM,
        avg(AMT_PAYMENT)                                                  AS IF_AMT_PAY_MEAN,
        max(AMT_PAYMENT)                                                  AS IF_AMT_PAY_MAX,
        min(AMT_PAYMENT)                                                  AS IF_AMT_PAY_MIN,
        sum(AMT_PAYMENT) / NULLIF(sum(AMT_INSTALMENT), 0)                 AS IF_TOTAL_PAY_RATIO,
        -- Last 6 months
        count(*) FILTER (WHERE DAYS_INSTALMENT >= -180)                   AS IF_L6_N,
        avg(dpd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -180)          AS IF_L6_DPD_MEAN,
        max(dpd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -180)          AS IF_L6_DPD_MAX,
        avg(days_diff) FILTER (WHERE paid AND DAYS_INSTALMENT >= -180)    AS IF_L6_DAYS_DIFF_MEAN,
        avg((dpd > 0)::INT) FILTER (WHERE paid AND DAYS_INSTALMENT >= -180) AS IF_L6_SHARE_LATE,
        avg((pay_diff > 0.01)::INT) FILTER (WHERE DAYS_INSTALMENT >= -180) AS IF_L6_SHARE_UNDERPAID,
        avg(pay_ratio) FILTER (WHERE DAYS_INSTALMENT >= -180)             AS IF_L6_PAY_RATIO_MEAN,
        -- Last 12 months
        count(*) FILTER (WHERE DAYS_INSTALMENT >= -365)                   AS IF_L12_N,
        avg(dpd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365)          AS IF_L12_DPD_MEAN,
        max(dpd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365)          AS IF_L12_DPD_MAX,
        sum(dpd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365)          AS IF_L12_DPD_SUM,
        avg(dbd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365)          AS IF_L12_DBD_MEAN,
        avg(days_diff) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365)    AS IF_L12_DAYS_DIFF_MEAN,
        max(days_diff) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365)    AS IF_L12_DAYS_DIFF_MAX,
        min(days_diff) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365)    AS IF_L12_DAYS_DIFF_MIN,
        avg((dpd > 0)::INT) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365) AS IF_L12_SHARE_LATE,
        avg((dpd > 5)::INT) FILTER (WHERE paid AND DAYS_INSTALMENT >= -365) AS IF_L12_SHARE_LATE5,
        avg((pay_diff > 0.01)::INT) FILTER (WHERE DAYS_INSTALMENT >= -365)
            AS IF_L12_SHARE_UNDERPAID,
        avg(pay_ratio) FILTER (WHERE DAYS_INSTALMENT >= -365)             AS IF_L12_PAY_RATIO_MEAN,
        min(pay_ratio) FILTER (WHERE DAYS_INSTALMENT >= -365)             AS IF_L12_PAY_RATIO_MIN,
        sum(pay_diff) FILTER (WHERE DAYS_INSTALMENT >= -365)              AS IF_L12_PAY_DIFF_SUM,
        avg(pay_diff) FILTER (WHERE DAYS_INSTALMENT >= -365)              AS IF_L12_PAY_DIFF_MEAN,
        sum(AMT_PAYMENT) FILTER (WHERE DAYS_INSTALMENT >= -365)           AS IF_L12_AMT_PAY_SUM,
        avg(AMT_PAYMENT) FILTER (WHERE DAYS_INSTALMENT >= -365)           AS IF_L12_AMT_PAY_MEAN,
        sum(AMT_PAYMENT) FILTER (WHERE DAYS_INSTALMENT >= -365)
            / NULLIF(sum(AMT_INSTALMENT) FILTER (WHERE DAYS_INSTALMENT >= -365), 0)
                                                                          AS IF_L12_TOTAL_PAY_RATIO,
        -- Last 24 months
        count(*) FILTER (WHERE DAYS_INSTALMENT >= -730)                   AS IF_L24_N,
        avg(dpd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -730)          AS IF_L24_DPD_MEAN,
        max(dpd) FILTER (WHERE paid AND DAYS_INSTALMENT >= -730)          AS IF_L24_DPD_MAX,
        avg(days_diff) FILTER (WHERE paid AND DAYS_INSTALMENT >= -730)    AS IF_L24_DAYS_DIFF_MEAN,
        avg((dpd > 0)::INT) FILTER (WHERE paid AND DAYS_INSTALMENT >= -730) AS IF_L24_SHARE_LATE,
        avg((pay_diff > 0.01)::INT) FILTER (WHERE DAYS_INSTALMENT >= -730)
            AS IF_L24_SHARE_UNDERPAID,
        avg(pay_ratio) FILTER (WHERE DAYS_INSTALMENT >= -730)             AS IF_L24_PAY_RATIO_MEAN,
        sum(pay_diff) FILTER (WHERE DAYS_INSTALMENT >= -730)              AS IF_L24_PAY_DIFF_SUM,
        sum(AMT_PAYMENT) FILTER (WHERE DAYS_INSTALMENT >= -730)
            / NULLIF(sum(AMT_INSTALMENT) FILTER (WHERE DAYS_INSTALMENT >= -730), 0)
                                                                          AS IF_L24_TOTAL_PAY_RATIO
    FROM raw
    GROUP BY SK_ID_CURR
),
true_inst AS (
    -- Collapse split payments per (loan, instalment number) to measure true shortfalls
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        NUM_INSTALMENT_NUMBER,
        min(DAYS_INSTALMENT)                                              AS due_day,
        max(DAYS_ENTRY_PAYMENT)                                           AS last_pay_day,
        max(AMT_INSTALMENT)                                               AS amt_due,
        sum(COALESCE(AMT_PAYMENT, 0))                                     AS amt_paid,
        count(*)                                                          AS n_splits
    FROM installments
    GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER
),
true_agg AS (
    SELECT
        SK_ID_CURR,
        count(*)                                                          AS IF_TRUE_N_INST,
        avg((amt_due - amt_paid > 0.01)::INT)                            AS IF_TRUE_UNDERPAID_SHARE,
        sum(greatest(amt_due - amt_paid, 0))                              AS IF_TRUE_UNDERPAID_SUM,
        avg(amt_paid / NULLIF(amt_due, 0))                                AS IF_TRUE_PAY_RATIO_MEAN,
        min(amt_paid / NULLIF(amt_due, 0))                                AS IF_TRUE_PAY_RATIO_MIN,
        avg((n_splits > 1)::INT)                                          AS IF_TRUE_SPLIT_SHARE,
        avg((last_pay_day > due_day)::INT) FILTER (WHERE last_pay_day IS NOT NULL)
                                                                          AS IF_TRUE_LATE_SHARE,
        avg(greatest(last_pay_day - due_day, 0)) FILTER (WHERE last_pay_day IS NOT NULL)
                                                                          AS IF_TRUE_DPD_MEAN,
        max(greatest(last_pay_day - due_day, 0)) FILTER (WHERE last_pay_day IS NOT NULL)
                                                                          AS IF_TRUE_DPD_MAX,
        avg((amt_due - amt_paid > 0.01)::INT) FILTER (WHERE due_day >= -365)
                                                                          AS IF_TRUE_L12_UNDERPAID,
        avg((last_pay_day > due_day)::INT)
            FILTER (WHERE last_pay_day IS NOT NULL AND due_day >= -365)
                                                                          AS IF_TRUE_L12_LATE
    FROM true_inst
    GROUP BY SK_ID_CURR
),
per_loan AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        max(DAYS_INSTALMENT)                                              AS loan_max_day,
        count(*)                                                          AS loan_n,
        avg(dpd) FILTER (WHERE paid)                                      AS loan_dpd_mean,
        max(dpd) FILTER (WHERE paid)                                      AS loan_dpd_max,
        avg(days_diff) FILTER (WHERE paid)                                AS loan_diff_mean,
        avg((dpd > 0)::INT) FILTER (WHERE paid)                           AS loan_late_share,
        avg((pay_diff > 0.01)::INT)                                       AS loan_under_share,
        sum(AMT_PAYMENT) / NULLIF(sum(AMT_INSTALMENT), 0)                 AS loan_pay_ratio
    FROM raw
    GROUP BY SK_ID_CURR, SK_ID_PREV
),
last_loan AS (
    SELECT
        SK_ID_CURR,
        arg_max(loan_n, loan_max_day)                                     AS IF_LAST_LOAN_N,
        arg_max(loan_dpd_mean, loan_max_day)                              AS IF_LAST_LOAN_DPD_MEAN,
        arg_max(loan_dpd_max, loan_max_day)                               AS IF_LAST_LOAN_DPD_MAX,
        arg_max(loan_diff_mean, loan_max_day)                             AS IF_LAST_LOAN_DIFF_MEAN,
        arg_max(loan_late_share, loan_max_day)                           AS IF_LAST_LOAN_LATE_SHARE,
        arg_max(loan_under_share, loan_max_day)                         AS IF_LAST_LOAN_UNDER_SHARE,
        arg_max(loan_pay_ratio, loan_max_day)                             AS IF_LAST_LOAN_PAY_RATIO
    FROM per_loan
    GROUP BY SK_ID_CURR
)
SELECT
    r.*,
    r.IF_L12_DPD_MEAN - r.IF_DPD_MEAN                                     AS IF_TREND_DPD_L12,
    r.IF_L12_DAYS_DIFF_MEAN - r.IF_DAYS_DIFF_MEAN                         AS IF_TREND_DIFF_L12,
    r.IF_L12_SHARE_LATE - r.IF_SHARE_LATE                                 AS IF_TREND_LATE_L12,
    r.IF_L12_PAY_RATIO_MEAN - r.IF_PAY_RATIO_MEAN                         AS IF_TREND_PAY_RATIO_L12,
    t.* EXCLUDE (SK_ID_CURR),
    l.* EXCLUDE (SK_ID_CURR)
FROM row_agg r
JOIN true_agg t USING (SK_ID_CURR)
JOIN last_loan l USING (SK_ID_CURR)
"""

POS_CASH_FULL_SQL = """
WITH contract AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        count(*)                                                          AS c_months,
        max(MONTHS_BALANCE)                                               AS c_last_m,
        bool_or(NAME_CONTRACT_STATUS = 'Completed')                       AS c_completed,
        arg_max(NAME_CONTRACT_STATUS, MONTHS_BALANCE)                     AS c_last_status,
        arg_max(CNT_INSTALMENT_FUTURE, MONTHS_BALANCE)                    AS c_last_future,
        arg_max(CNT_INSTALMENT, MONTHS_BALANCE)                           AS c_last_inst,
        max(SK_DPD)                                                       AS c_dpd_max,
        min(CNT_INSTALMENT_FUTURE)                                        AS c_min_future
    FROM pos_cash
    GROUP BY SK_ID_CURR, SK_ID_PREV
),
c_agg AS (
    SELECT
        SK_ID_CURR,
        avg(c_completed::INT)                                             AS POSF_COMPLETED_SHARE,
        count(*) FILTER (WHERE c_last_status = 'Active' AND c_last_future > 0)
                                                                         AS POSF_N_ACTIVE_CONTRACTS,
        sum(c_last_future) FILTER (WHERE c_last_status = 'Active' AND c_last_future > 0)
                                                                          AS POSF_ACT_FUTURE_SUM,
        max(c_last_future) FILTER (WHERE c_last_status = 'Active' AND c_last_future > 0)
                                                                          AS POSF_ACT_FUTURE_MAX,
        avg(c_last_future / NULLIF(c_last_inst, 0))
            FILTER (WHERE c_last_status = 'Active' AND c_last_future > 0) AS POSF_ACT_REM_SHARE,
        arg_max(c_last_future, c_last_m)                                  AS POSF_LAST_FUTURE,
        arg_max(c_last_inst, c_last_m)                                    AS POSF_LAST_INST,
        arg_max(c_dpd_max, c_last_m)                                      AS POSF_LAST_DPD_MAX,
        avg(c_months)                                                     AS POSF_CONT_MONTHS_MEAN,
        max(c_months)                                                     AS POSF_CONT_MONTHS_MAX,
        count(*) FILTER (WHERE c_dpd_max > 0)                           AS POSF_N_CONTRACTS_WITH_DPD
    FROM contract
    GROUP BY SK_ID_CURR
),
m_agg AS (
    SELECT
        SK_ID_CURR,
        count(*)                                                          AS POSF_N_MONTHS,
        count(DISTINCT SK_ID_PREV)                                        AS POSF_N_CONTRACTS,
        max(MONTHS_BALANCE)                                               AS POSF_MONTH_MAX,
        min(MONTHS_BALANCE)                                               AS POSF_MONTH_MIN,
        avg(MONTHS_BALANCE)                                               AS POSF_MONTH_MEAN,
        avg(SK_DPD)                                                       AS POSF_DPD_MEAN,
        max(SK_DPD)                                                       AS POSF_DPD_MAX,
        sum(SK_DPD)                                                       AS POSF_DPD_SUM,
        avg((SK_DPD > 0)::INT)                                            AS POSF_DPD_SHARE,
        avg((SK_DPD > 5)::INT)                                            AS POSF_DPD5_SHARE,
        avg(SK_DPD_DEF)                                                   AS POSF_DPD_DEF_MEAN,
        max(SK_DPD_DEF)                                                   AS POSF_DPD_DEF_MAX,
        sum(SK_DPD_DEF)                                                   AS POSF_DPD_DEF_SUM,
        avg((SK_DPD_DEF > 0)::INT)                                        AS POSF_DPD_DEF_SHARE,
        avg(CNT_INSTALMENT)                                               AS POSF_INST_MEAN,
        max(CNT_INSTALMENT)                                               AS POSF_INST_MAX,
        min(CNT_INSTALMENT)                                               AS POSF_INST_MIN,
        avg(CNT_INSTALMENT_FUTURE)                                        AS POSF_FUTURE_MEAN,
        max(CNT_INSTALMENT_FUTURE)                                        AS POSF_FUTURE_MAX,
        min(CNT_INSTALMENT_FUTURE)                                        AS POSF_FUTURE_MIN,
        avg(CNT_INSTALMENT_FUTURE / NULLIF(CNT_INSTALMENT, 0))            AS POSF_REM_SHARE_MEAN,
        min(CNT_INSTALMENT_FUTURE / NULLIF(CNT_INSTALMENT, 0))            AS POSF_REM_SHARE_MIN,
        avg((NAME_CONTRACT_STATUS = 'Active')::INT)                       AS POSF_SHARE_ACTIVE,
        avg((NAME_CONTRACT_STATUS = 'Completed')::INT)                    AS POSF_SHARE_COMPLETED,
        avg((NAME_CONTRACT_STATUS = 'Signed')::INT)                       AS POSF_SHARE_SIGNED,
        count(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Demand')           AS POSF_N_DEMAND,
        -- Last 12 months
        count(*) FILTER (WHERE MONTHS_BALANCE >= -12)                     AS POSF_L12_N,
        avg(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -12)                  AS POSF_L12_DPD_MEAN,
        max(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -12)                  AS POSF_L12_DPD_MAX,
        sum(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -12)                  AS POSF_L12_DPD_SUM,
        avg((SK_DPD > 0)::INT) FILTER (WHERE MONTHS_BALANCE >= -12)       AS POSF_L12_DPD_SHARE,
        avg(SK_DPD_DEF) FILTER (WHERE MONTHS_BALANCE >= -12)              AS POSF_L12_DPD_DEF_MEAN,
        max(SK_DPD_DEF) FILTER (WHERE MONTHS_BALANCE >= -12)              AS POSF_L12_DPD_DEF_MAX,
        avg(CNT_INSTALMENT_FUTURE) FILTER (WHERE MONTHS_BALANCE >= -12)   AS POSF_L12_FUTURE_MEAN,
        -- Last 24 months
        count(*) FILTER (WHERE MONTHS_BALANCE >= -24)                     AS POSF_L24_N,
        avg(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -24)                  AS POSF_L24_DPD_MEAN,
        max(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -24)                  AS POSF_L24_DPD_MAX,
        avg((SK_DPD > 0)::INT) FILTER (WHERE MONTHS_BALANCE >= -24)       AS POSF_L24_DPD_SHARE,
        avg(SK_DPD_DEF) FILTER (WHERE MONTHS_BALANCE >= -24)              AS POSF_L24_DPD_DEF_MEAN
    FROM pos_cash
    GROUP BY SK_ID_CURR
)
SELECT m.*, c.* EXCLUDE (SK_ID_CURR)
FROM m_agg m
JOIN c_agg c USING (SK_ID_CURR)
"""

CREDIT_CARD_FULL_SQL = """
WITH m AS (
    SELECT
        *,
        AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)                  AS util,
        AMT_TOTAL_RECEIVABLE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)         AS recv_util,
        AMT_TOTAL_RECEIVABLE - AMT_RECEIVABLE_PRINCIPAL                   AS fee_gap,
        AMT_PAYMENT_TOTAL_CURRENT / NULLIF(AMT_INST_MIN_REGULARITY, 0)    AS pay_to_min,
        AMT_PAYMENT_TOTAL_CURRENT / NULLIF(AMT_BALANCE, 0)                AS pay_to_bal,
        AMT_PAYMENT_TOTAL_CURRENT - AMT_INST_MIN_REGULARITY               AS pay_minus_min,
        AMT_DRAWINGS_ATM_CURRENT / NULLIF(AMT_DRAWINGS_CURRENT, 0)        AS atm_to_draw,
        AMT_DRAWINGS_ATM_CURRENT / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)     AS atm_to_limit,
        AMT_DRAWINGS_CURRENT / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)         AS draw_to_limit,
        AMT_DRAWINGS_ATM_CURRENT / NULLIF(CNT_DRAWINGS_ATM_CURRENT, 0)    AS atm_per_txn,
        AMT_DRAWINGS_CURRENT / NULLIF(CNT_DRAWINGS_CURRENT, 0)            AS draw_per_txn
    FROM credit_card
),
agg AS (
    SELECT
        SK_ID_CURR,
        count(*)                                                          AS CCF_N_MONTHS,
        count(DISTINCT SK_ID_PREV)                                        AS CCF_N_CARDS,
        min(MONTHS_BALANCE)                                               AS CCF_MONTH_MIN,
        max(MONTHS_BALANCE)                                               AS CCF_MONTH_MAX,
        -- Balances, limits and utilisation
        avg(AMT_BALANCE)                                                  AS CCF_BAL_MEAN,
        max(AMT_BALANCE)                                                  AS CCF_BAL_MAX,
        min(AMT_BALANCE)                                                  AS CCF_BAL_MIN,
        sum(AMT_BALANCE)                                                  AS CCF_BAL_SUM,
        stddev_samp(AMT_BALANCE)                                          AS CCF_BAL_STD,
        avg((AMT_BALANCE > 0)::INT)                                       AS CCF_ACTIVE_BAL_SHARE,
        arg_max(AMT_BALANCE, MONTHS_BALANCE)                              AS CCF_LAST_BAL,
        avg(AMT_CREDIT_LIMIT_ACTUAL)                                      AS CCF_LIMIT_MEAN,
        max(AMT_CREDIT_LIMIT_ACTUAL)                                      AS CCF_LIMIT_MAX,
        min(AMT_CREDIT_LIMIT_ACTUAL)                                      AS CCF_LIMIT_MIN,
        arg_max(AMT_CREDIT_LIMIT_ACTUAL, MONTHS_BALANCE)                  AS CCF_LAST_LIMIT,
        avg(util)                                                         AS CCF_UTIL_MEAN,
        max(util)                                                         AS CCF_UTIL_MAX,
        min(util)                                                         AS CCF_UTIL_MIN,
        stddev_samp(util)                                                 AS CCF_UTIL_STD,
        arg_max(util, MONTHS_BALANCE)                                     AS CCF_LAST_UTIL,
        avg((util >= 0.90)::INT)                                          AS CCF_SHARE_UTIL90,
        avg((util >= 0.99)::INT)                                          AS CCF_SHARE_UTIL99,
        avg(recv_util)                                                    AS CCF_RECV_UTIL_MEAN,
        max(recv_util)                                                    AS CCF_RECV_UTIL_MAX,
        avg(fee_gap)                                                      AS CCF_FEE_GAP_MEAN,
        max(fee_gap)                                                      AS CCF_FEE_GAP_MAX,
        sum(fee_gap)                                                      AS CCF_FEE_GAP_SUM,
        -- Drawings, ATM cash advances and POS spending
        avg(AMT_DRAWINGS_CURRENT)                                         AS CCF_DRAW_MEAN,
        max(AMT_DRAWINGS_CURRENT)                                         AS CCF_DRAW_MAX,
        sum(AMT_DRAWINGS_CURRENT)                                         AS CCF_DRAW_SUM,
        avg(CNT_DRAWINGS_CURRENT)                                         AS CCF_CNT_DRAW_MEAN,
        max(CNT_DRAWINGS_CURRENT)                                         AS CCF_CNT_DRAW_MAX,
        sum(CNT_DRAWINGS_CURRENT)                                         AS CCF_CNT_DRAW_SUM,
        avg(AMT_DRAWINGS_ATM_CURRENT)                                     AS CCF_ATM_MEAN,
        max(AMT_DRAWINGS_ATM_CURRENT)                                     AS CCF_ATM_MAX,
        sum(AMT_DRAWINGS_ATM_CURRENT)                                     AS CCF_ATM_SUM,
        avg(CNT_DRAWINGS_ATM_CURRENT)                                     AS CCF_CNT_ATM_MEAN,
        max(CNT_DRAWINGS_ATM_CURRENT)                                     AS CCF_CNT_ATM_MAX,
        sum(CNT_DRAWINGS_ATM_CURRENT)                                     AS CCF_CNT_ATM_SUM,
        avg(AMT_DRAWINGS_POS_CURRENT)                                     AS CCF_POS_MEAN,
        sum(AMT_DRAWINGS_POS_CURRENT)                                     AS CCF_POS_SUM,
        avg(CNT_DRAWINGS_POS_CURRENT)                                     AS CCF_CNT_POS_MEAN,
        avg(atm_to_draw)                                                  AS CCF_ATM_TO_DRAW_MEAN,
        avg(atm_to_limit)                                                 AS CCF_ATM_TO_LIMIT_MEAN,
        max(atm_to_limit)                                                 AS CCF_ATM_TO_LIMIT_MAX,
        avg(draw_to_limit)                                                AS CCF_DRAW_TO_LIMIT_MEAN,
        max(draw_to_limit)                                                AS CCF_DRAW_TO_LIMIT_MAX,
        avg(atm_per_txn)                                                  AS CCF_ATM_PER_TXN_MEAN,
        avg(draw_per_txn)                                                 AS CCF_DRAW_PER_TXN_MEAN,
        -- Payments, minimums and maturity
        avg(AMT_PAYMENT_TOTAL_CURRENT)                                    AS CCF_PAY_MEAN,
        max(AMT_PAYMENT_TOTAL_CURRENT)                                    AS CCF_PAY_MAX,
        sum(AMT_PAYMENT_TOTAL_CURRENT)                                    AS CCF_PAY_SUM,
        avg(AMT_INST_MIN_REGULARITY)                                      AS CCF_MIN_REG_MEAN,
        max(AMT_INST_MIN_REGULARITY)                                      AS CCF_MIN_REG_MAX,
        avg(pay_to_min)                                                   AS CCF_PAY_TO_MIN_MEAN,
        min(pay_to_min)                                                   AS CCF_PAY_TO_MIN_MIN,
        avg(pay_to_bal)                                                   AS CCF_PAY_TO_BAL_MEAN,
        avg(pay_minus_min)                                                AS CCF_PAY_MINUS_MIN_MEAN,
        min(pay_minus_min)                                                AS CCF_PAY_MINUS_MIN_MIN,
        avg((AMT_PAYMENT_TOTAL_CURRENT < AMT_INST_MIN_REGULARITY - 0.01)::INT)
            FILTER (WHERE AMT_INST_MIN_REGULARITY > 0)                    AS CCF_SHARE_BELOW_MIN,
        max(CNT_INSTALMENT_MATURE_CUM)                                    AS CCF_MATURE_MAX,
        avg(CNT_INSTALMENT_MATURE_CUM)                                    AS CCF_MATURE_MEAN,
        -- Delinquency
        avg(SK_DPD)                                                       AS CCF_DPD_MEAN,
        max(SK_DPD)                                                       AS CCF_DPD_MAX,
        sum(SK_DPD)                                                       AS CCF_DPD_SUM,
        avg((SK_DPD > 0)::INT)                                            AS CCF_DPD_SHARE,
        avg(SK_DPD_DEF)                                                   AS CCF_DPD_DEF_MEAN,
        max(SK_DPD_DEF)                                                   AS CCF_DPD_DEF_MAX,
        avg((SK_DPD_DEF > 0)::INT)                                        AS CCF_DPD_DEF_SHARE,
        -- Last 6 months
        avg(util) FILTER (WHERE MONTHS_BALANCE >= -6)                     AS CCF_L6_UTIL_MEAN,
        max(util) FILTER (WHERE MONTHS_BALANCE >= -6)                     AS CCF_L6_UTIL_MAX,
        avg(AMT_BALANCE) FILTER (WHERE MONTHS_BALANCE >= -6)              AS CCF_L6_BAL_MEAN,
        sum(AMT_DRAWINGS_ATM_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -6) AS CCF_L6_ATM_SUM,
        avg(CNT_DRAWINGS_ATM_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -6) AS CCF_L6_CNT_ATM_MEAN,
        avg(CNT_DRAWINGS_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -6)     AS CCF_L6_CNT_DRAW_MEAN,
        avg(pay_to_min) FILTER (WHERE MONTHS_BALANCE >= -6)               AS CCF_L6_PAY_TO_MIN,
        avg(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -6)                   AS CCF_L6_DPD_MEAN,
        -- Last 12 months
        count(*) FILTER (WHERE MONTHS_BALANCE >= -12)                     AS CCF_L12_N_MONTHS,
        avg(util) FILTER (WHERE MONTHS_BALANCE >= -12)                    AS CCF_L12_UTIL_MEAN,
        max(util) FILTER (WHERE MONTHS_BALANCE >= -12)                    AS CCF_L12_UTIL_MAX,
        avg(AMT_BALANCE) FILTER (WHERE MONTHS_BALANCE >= -12)             AS CCF_L12_BAL_MEAN,
        max(AMT_BALANCE) FILTER (WHERE MONTHS_BALANCE >= -12)             AS CCF_L12_BAL_MAX,
        sum(AMT_DRAWINGS_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -12)    AS CCF_L12_DRAW_SUM,
        sum(AMT_DRAWINGS_ATM_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -12) AS CCF_L12_ATM_SUM,
        avg(CNT_DRAWINGS_ATM_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -12) AS CCF_L12_CNT_ATM_MEAN,
        avg(CNT_DRAWINGS_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -12)    AS CCF_L12_CNT_DRAW_MEAN,
        avg(pay_to_min) FILTER (WHERE MONTHS_BALANCE >= -12)              AS CCF_L12_PAY_TO_MIN,
        avg(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -12)                  AS CCF_L12_DPD_MEAN,
        max(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -12)                  AS CCF_L12_DPD_MAX,
        avg((SK_DPD > 0)::INT) FILTER (WHERE MONTHS_BALANCE >= -12)       AS CCF_L12_DPD_SHARE,
        -- Last 24 months
        avg(util) FILTER (WHERE MONTHS_BALANCE >= -24)                    AS CCF_L24_UTIL_MEAN,
        avg(AMT_BALANCE) FILTER (WHERE MONTHS_BALANCE >= -24)             AS CCF_L24_BAL_MEAN,
        sum(AMT_DRAWINGS_ATM_CURRENT) FILTER (WHERE MONTHS_BALANCE >= -24) AS CCF_L24_ATM_SUM,
        avg(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -24)                  AS CCF_L24_DPD_MEAN,
        avg((SK_DPD > 0)::INT) FILTER (WHERE MONTHS_BALANCE >= -24)       AS CCF_L24_DPD_SHARE
    FROM m
    GROUP BY SK_ID_CURR
)
SELECT
    agg.*,
    CCF_L6_UTIL_MEAN - CCF_UTIL_MEAN                                      AS CCF_TREND_UTIL_L6,
    CCF_L12_UTIL_MEAN - CCF_UTIL_MEAN                                     AS CCF_TREND_UTIL_L12,
    CCF_L6_BAL_MEAN / NULLIF(CCF_BAL_MEAN, 0)                             AS CCF_TREND_BAL_L6,
    CCF_LAST_LIMIT / NULLIF(CCF_LIMIT_MEAN, 0)                            AS CCF_TREND_LIMIT
FROM agg
"""

QUERIES: dict[str, str] = {
    "app_ratios": APP_RATIOS_SQL,
    "bureau_full": BUREAU_FULL_SQL,
    "previous_full": PREVIOUS_FULL_SQL,
    "installments": INSTALLMENTS_FULL_SQL,
    "pos_cash_full": POS_CASH_FULL_SQL,
    "credit_card": CREDIT_CARD_FULL_SQL,
}
SIDE_FAMILIES = tuple(QUERIES)
ALL_FAMILIES = (*SIDE_FAMILIES, "cross_ratios")


def connect(
    data_dir: Path = DATA_DIR,
    views: tuple[str, ...] | None = None,
    temp_dir: Path | None = None,
    memory_limit: str = MEMORY_LIMIT,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection with bounded RAM and views for the requested CSV tables."""
    temp_dir = temp_dir or data_dir.parent / ".duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET enable_progress_bar=false")
    con.execute(f"SET temp_directory='{temp_dir.as_posix()}'")
    selected = views if views is not None else tuple(TABLES)
    for view in selected:
        csv, cols = TABLES[view]
        types = ", ".join(f"'{c}': '{t}'" for c, t in cols.items())
        con.execute(
            f"CREATE VIEW {view} AS SELECT {', '.join(cols)} "
            f"FROM read_csv('{(data_dir / csv).as_posix()}', header=true, types={{{types}}})"
        )
    return con


FAMILY_VIEWS: dict[str, tuple[str, ...]] = {
    "app_ratios": ("application",),
    "bureau_full": ("bureau", "bureau_balance"),
    "previous_full": ("previous",),
    "installments": ("installments",),
    "pos_cash_full": ("pos_cash",),
    "credit_card": ("credit_card",),
}


def run_query(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    """Execute one per-applicant SQL aggregation and return float32 with int32 key."""
    out = con.execute(sql).df().sort_values(ID_COL).reset_index(drop=True)
    keys = out[ID_COL].astype("int32")
    body = out.drop(columns=ID_COL).replace([np.inf, -np.inf], np.nan).astype("float32")
    body.insert(0, ID_COL, keys)
    return body


def cross_ratios(
    app: pd.DataFrame,
    app_r: pd.DataFrame,
    bur: pd.DataFrame,
    prev: pd.DataFrame,
    inst: pd.DataFrame,
    cc: pd.DataFrame,
) -> pd.DataFrame:
    """Per-applicant ratios combining the current application with the side-table summaries."""
    base = app[["SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]].copy()
    base = base.merge(app_r[["SK_ID_CURR", "AF_EXT_MEAN"]], on=ID_COL, how="left")
    base = base.merge(
        bur[["SK_ID_CURR", "BF_ACT_DEBT_SUM", "BF_CREDIT_SUM", "BF_ACT_ANNUITY_SUM"]],
        on=ID_COL,
        how="left",
    )
    base = base.merge(
        prev[
            [
                "SK_ID_CURR",
                "PF_APP_CREDIT_MEAN",
                "PF_LAST_APP_CREDIT",
                "PF_APP_ANNUITY_MEAN",
                "PF_APP_CNT_PAY_MEAN",
                "PF_APP_RATE_MEAN",
            ]
        ],
        on=ID_COL,
        how="left",
    )
    base = base.merge(
        inst[["SK_ID_CURR", "IF_AMT_INST_MEAN", "IF_AMT_PAY_MEAN", "IF_L12_SHARE_LATE"]],
        on=ID_COL,
        how="left",
    )
    base = base.merge(
        cc[["SK_ID_CURR", "CCF_BAL_MEAN", "CCF_LAST_BAL", "CCF_LIMIT_MEAN"]],
        on=ID_COL,
        how="left",
    )

    def div(num: pd.Series, den: pd.Series) -> pd.Series:
        return num / den.where(den.abs() > 1e-9)

    inc = base["AMT_INCOME_TOTAL"].astype("float64")
    cred = base["AMT_CREDIT"].astype("float64")
    ann = base["AMT_ANNUITY"].astype("float64")
    bur_debt = base["BF_ACT_DEBT_SUM"].astype("float64")
    bur_ann = base["BF_ACT_ANNUITY_SUM"].astype("float64")
    cc_bal = base["CCF_LAST_BAL"].astype("float64")
    ext_mean = base["AF_EXT_MEAN"].astype("float64")

    out = pd.DataFrame(
        {
            ID_COL: base[ID_COL].astype("int32"),
            "XF_BUR_ACT_DEBT_TO_INCOME": div(bur_debt, inc),
            "XF_BUR_CREDIT_TO_INCOME": div(base["BF_CREDIT_SUM"].astype("float64"), inc),
            "XF_BUR_ACT_DEBT_TO_CREDIT": div(bur_debt, cred),
            "XF_BUR_ACT_ANNUITY_TO_INCOME": div(bur_ann, inc),
            "XF_TOTAL_DEBT_TO_INCOME": div(cred + bur_debt.fillna(0.0) + cc_bal.fillna(0.0), inc),
            "XF_TOTAL_ANNUITY_TO_INCOME": div(ann + bur_ann.fillna(0.0), inc),
            "XF_CREDIT_TO_PREV_APP_MEAN": div(cred, base["PF_APP_CREDIT_MEAN"].astype("float64")),
            "XF_CREDIT_TO_PREV_LAST": div(cred, base["PF_LAST_APP_CREDIT"].astype("float64")),
            "XF_ANNUITY_TO_PREV_APP_MEAN": div(ann, base["PF_APP_ANNUITY_MEAN"].astype("float64")),
            "XF_ANNUITY_TO_INST_MEAN": div(ann, base["IF_AMT_INST_MEAN"].astype("float64")),
            "XF_TERM_MINUS_PREV_TERM": div(cred, ann)
            - base["PF_APP_CNT_PAY_MEAN"].astype("float64"),
            "XF_CC_BAL_TO_INCOME": div(base["CCF_BAL_MEAN"].astype("float64"), inc),
            "XF_CC_LIMIT_TO_INCOME": div(base["CCF_LIMIT_MEAN"].astype("float64"), inc),
            "XF_CC_BAL_TO_CREDIT": div(base["CCF_BAL_MEAN"].astype("float64"), cred),
            "XF_INST_PAY_TO_INCOME": div(base["IF_AMT_PAY_MEAN"].astype("float64"), inc),
            "XF_EXT_DIV_PREV_RATE": div(ext_mean, base["PF_APP_RATE_MEAN"].astype("float64") + 1.0),
            "XF_EXT_X_ONTIME_L12": ext_mean
            * (1.0 - base["IF_L12_SHARE_LATE"].astype("float64").fillna(0.0)),
        }
    )
    keys = out[ID_COL].astype("int32")
    body = out.drop(columns=ID_COL).replace([np.inf, -np.inf], np.nan).astype("float32")
    body.insert(0, ID_COL, keys)
    return body.sort_values(ID_COL).reset_index(drop=True)


def family_path(name: str, out_dir: Path = FEATURES_DIR) -> Path:
    return out_dir / f"{PREFIX}{name}.parquet"


def read_family(name: str, out_dir: Path = FEATURES_DIR) -> pd.DataFrame:
    return V.read_table(family_path(name, out_dir))


def attach(ids: pd.Series, family: pd.DataFrame) -> pd.DataFrame:
    """Align a family table to `ids`, filling 0 for count columns and NaN elsewhere."""
    keyed = family.set_index(ID_COL)
    out = keyed.reindex(ids.to_numpy()).astype("float32")
    for c in out.columns.intersection(list(COUNT_COLUMNS)):
        out[c] = out[c].fillna(0)
    return out.reset_index(drop=True)


def encode_application_native(
    X_tr: pd.DataFrame,
    others: tuple[pd.DataFrame, ...] = (),
    exclude: tuple[str, ...] = F.NOT_MODEL_INPUTS,
) -> tuple[list[str], list[np.ndarray]]:
    """Tree-native encoding of application columns fitted on `X_tr` only.

    Keeps native NaN on numeric columns (no median imputation), adds row-wise missing
    count, and encodes categoricals with both frequency (fitted on `X_tr`) and one-hot
    indicators. Never reads TARGET or columns in `exclude`.
    """
    num_cols, cat_cols = F.split_columns(X_tr, exclude)
    freq_maps: dict[str, dict[object, float]] = {}
    cat_levels: dict[str, list[object]] = {}
    for c in cat_cols:
        vc = X_tr[c].value_counts(dropna=True, normalize=True)
        freq_maps[c] = vc.to_dict()
        cat_levels[c] = sorted(vc.index.tolist(), key=str)

    names = [f"num__{c}" for c in num_cols]
    names.append("num__APP_RAW_N_MISSING")
    for c in cat_cols:
        names.append(f"freq__{c}")
        for lvl in cat_levels[c]:
            names.append(f"cat__{c}_{lvl}")

    frames = (X_tr, *others)
    matrices: list[np.ndarray] = []
    for df in frames:
        parts: list[np.ndarray] = []
        num_arr = df[num_cols].to_numpy(dtype=np.float32, copy=True)
        num_arr[~np.isfinite(num_arr)] = np.nan
        parts.append(num_arr)
        miss = np.isnan(num_arr).sum(axis=1, keepdims=True).astype(np.float32)
        parts.append(miss)
        for c in cat_cols:
            s = df[c]
            freq = s.map(freq_maps[c]).to_numpy(dtype=np.float32).reshape(-1, 1)
            parts.append(freq)
            oh = np.column_stack([(s == lvl).to_numpy(dtype=np.float32) for lvl in cat_levels[c]])
            parts.append(oh)
        matrices.append(np.hstack(parts).astype(np.float32))
    return names, matrices


def build_all(
    data_dir: Path = DATA_DIR,
    out_dir: Path = FEATURES_DIR,
    families: tuple[str, ...] = ALL_FAMILIES,
    log: Callable[[str], None] = print,
) -> dict[str, list[str]]:
    """Aggregate each family one at a time, cache to parquet, and free memory between steps."""
    columns: dict[str, list[str]] = {}
    for name in families:
        if name == "cross_ratios":
            app_cols = ["SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
            app = pd.read_csv(data_dir / "application_train.csv", usecols=app_cols)
            df = cross_ratios(
                app,
                read_family("app_ratios", out_dir),
                read_family("bureau_full", out_dir),
                read_family("previous_full", out_dir),
                read_family("installments", out_dir),
                read_family("credit_card", out_dir),
            )
            del app
        else:
            con = connect(data_dir, views=FAMILY_VIEWS[name])
            df = run_query(con, QUERIES[name])
            con.close()
        V.write_table(df, family_path(name, out_dir))
        columns[name] = [c for c in df.columns if c != ID_COL]
        log(f"[{name}] {len(df):,} applicants, {len(columns[name])} columns")
        del df
        gc.collect()
    return columns


if __name__ == "__main__":  # pragma: no cover
    build_all()

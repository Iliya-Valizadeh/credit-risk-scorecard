"""Reason codes: the top drivers of a decline, in plain English.

A lender that declines an applicant has to say why. Two sources are used here:

  - LightGBM: the SHAP value of each feature for that applicant (LightGBM's own TreeSHAP,
    `predict(pred_contrib=True)`). A positive value pushed the applicant toward default.
    The three largest positive values are the reasons.
  - Scorecard: the points each characteristic gave, against the most points any bin of
    that characteristic can give. The three largest shortfalls are the reasons.

The text says how the applicant's value compares with the typical train applicant, not
why the outside world differs. It is an adverse-action aid, not legal wording.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

LABELS: dict[str, str] = {
    "EXT_SOURCE_1": "Outside credit score 1",
    "EXT_SOURCE_2": "Outside credit score 2",
    "EXT_SOURCE_3": "Outside credit score 3",
    "DAYS_BIRTH": "Age",
    "DAYS_EMPLOYED": "Time in the current job",
    "DAYS_REGISTRATION": "Time since the registration was changed",
    "DAYS_ID_PUBLISH": "Time since the ID document was issued",
    "DAYS_LAST_PHONE_CHANGE": "Time since the last phone change",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Loan payment size",
    "AMT_GOODS_PRICE": "Price of the goods financed",
    "AMT_INCOME_TOTAL": "Income",
    "CREDIT_INCOME_RATIO": "Loan amount relative to income",
    "ANNUITY_INCOME_RATIO": "Loan payment relative to income",
    "ANNUITY_CREDIT_RATIO": "Loan payment relative to loan amount",
    "REGION_RATING_CLIENT": "Rating of the applicant's region",
    "REGION_RATING_CLIENT_W_CITY": "Rating of the applicant's region and city",
    "REGION_POPULATION_RELATIVE": "Population of the applicant's region",
    "OWN_CAR_AGE": "Age of the applicant's car",
    "CNT_CHILDREN": "Number of children",
    "CNT_FAM_MEMBERS": "Family size",
    "DEF_30_CNT_SOCIAL_CIRCLE": "Late payers among the applicant's contacts (30 days)",
    "DEF_60_CNT_SOCIAL_CIRCLE": "Late payers among the applicant's contacts (60 days)",
    "OBS_30_CNT_SOCIAL_CIRCLE": "Contacts observed (30 days)",
    "OBS_60_CNT_SOCIAL_CIRCLE": "Contacts observed (60 days)",
    "HOUR_APPR_PROCESS_START": "Hour of the day of the application",
    "BUR_N_CREDITS": "Number of credits at other lenders",
    "BUR_N_ACTIVE": "Number of active credits at other lenders",
    "BUR_N_CLOSED": "Number of closed credits at other lenders",
    "BUR_CREDIT_SUM": "Total credit at other lenders",
    "BUR_DEBT_SUM": "Total debt at other lenders",
    "BUR_DEBT_MEAN": "Average debt at other lenders",
    "BUR_DEBT_TO_CREDIT": "Debt as a share of credit at other lenders",
    "BUR_OVERDUE_SUM": "Overdue amount at other lenders",
    "BUR_MAX_DAYS_OVERDUE": "Longest overdue spell at other lenders",
    "BUR_DAYS_SINCE_LATEST": "Time since the latest credit at other lenders",
    "PREV_N_APPS": "Number of earlier applications",
    "PREV_N_APPROVED": "Number of earlier approved applications",
    "PREV_N_REFUSED": "Number of earlier refused applications",
    "PREV_REFUSAL_RATE": "Share of earlier applications refused",
    "PREV_ASKED_MEAN": "Average amount asked for earlier",
    "PREV_GRANTED_MEAN": "Average amount granted earlier",
    "PREV_GRANTED_TO_ASKED": "Amount granted relative to amount asked earlier",
    "PREV_DAYS_SINCE_LATEST": "Time since the latest earlier application",
    "INST_N": "Number of earlier instalments",
    "INST_DAYS_LATE_MEAN": "Average days late on earlier instalments",
    "INST_DAYS_LATE_MAX": "Longest delay on an earlier instalment",
    "INST_SHARE_LATE": "Share of earlier instalments paid late",
    "INST_SHARE_UNDERPAID": "Share of earlier instalments underpaid",
    "INST365_N": "Number of instalments in the last year",
    "INST365_SHARE_LATE": "Share of instalments paid late in the last year",
    "INST365_DAYS_LATE_MEAN": "Average days late in the last year",
    "INST365_SHARE_UNDERPAID": "Share of instalments underpaid in the last year",
    "PREVR_N_APPROVED_2Y": "Approved applications in the last 2 years",
    "PREVR_N_REFUSED_2Y": "Refused applications in the last 2 years",
    "PREVR_REFUSED_SHARE_2Y": "Share of applications refused in the last 2 years",
    "PREVR_RATE_APPROVED_MEAN": "Average interest rate on earlier approved loans",
    "PREVR_RATE_APPROVED_MAX": "Highest interest rate on earlier approved loans",
    "PREVR_DAYS_SINCE_APPROVED": "Time since the latest approved application",
    "PREVR_DAYS_SINCE_REFUSED": "Time since the latest refused application",
    "CC_N_MONTHS": "Months of credit card history",
    "CC_UTIL_MEAN": "Average credit card utilisation",
    "CC_UTIL_MAX": "Highest credit card utilisation",
    "CC_UTIL_MEAN_L6": "Credit card utilisation in the last 6 months",
    "CC_DRAWN_PER_MONTH": "Cash drawn on cards per month",
    "CC_DRAWINGS_PER_MONTH": "Card drawings per month",
    "CC_PAY_TO_MIN_MEAN": "Card payments relative to the minimum due",
    "CC_DPD_MEAN": "Average days past due on cards",
    "CC_DPD_MAX": "Longest days past due on cards",
    "CC_DPD_DEF_MEAN": "Average serious days past due on cards",
    "CC_DPD_DEF_MAX": "Longest serious days past due on cards",
    "CC_DPD_SHARE": "Share of card months past due",
    "AF_CREDIT_TO_INCOME": "Loan amount relative to income",
    "AF_ANNUITY_TO_INCOME": "Loan payment relative to income",
    "AF_ANNUITY_TO_CREDIT": "Loan payment relative to loan amount",
    "AF_LOAN_TERM_MONTHS": "Implied loan term in months",
    "AF_CREDIT_TO_GOODS": "Loan amount relative to goods price",
    "AF_GOODS_TO_CREDIT": "Goods price relative to loan amount",
    "AF_CREDIT_MINUS_GOODS": "Loan amount above goods price",
    "AF_EMPLOYED_TO_BIRTH": "Time in current job relative to age",
    "AF_EXT_MEAN": "Average of the outside credit scores",
    "AF_EXT_MIN": "Lowest of the outside credit scores",
    "AF_EXT_MAX": "Highest of the outside credit scores",
    "AF_EXT_STD": "Spread across the outside credit scores",
    "AF_EXT_WEIGHTED": "Weighted average of the outside credit scores",
    "AF_EXT_PROD_123": "Combined product of all three outside credit scores",
    "AF_EXT_PROD_12": "Combined outside credit scores 1 and 2",
    "AF_EXT_PROD_13": "Combined outside credit scores 1 and 3",
    "AF_EXT_PROD_23": "Combined outside credit scores 2 and 3",
    "AF_EXT_MEAN_X_AGE": "Average outside credit score relative to age",
    "AF_EXT_MEAN_DIV_AGE": "Average outside credit score per year of age",
    "AF_EXT2_X_TERM": "Outside credit score 2 combined with loan term",
    "AF_EXT3_X_TERM": "Outside credit score 3 combined with loan term",
    "BF_ACT_DEBT_TO_CRED_TOT": "Active debt as a share of active credit at other lenders",
    "BF_ACT_DEBT_TO_CRED_MEAN": "Average debt-to-credit ratio on active outside loans",
    "BF_DEBT_TO_CREDIT_MEAN": "Average debt-to-credit ratio at other lenders",
    "BF_DEBT_TO_CREDIT_TOT": "Total debt as a share of credit at other lenders",
    "BF_DAYS_CREDIT_MAX": "Recency of latest credit at other lenders",
    "BF_ACT_DAYS_CREDIT_MAX": "Recency of latest active credit at other lenders",
    "BF_ACT_ENDDATE_MAX": "Remaining time on active credits at other lenders",
    "BF_MAX_OVERDUE_MAX": "Largest historical overdue amount at other lenders",
    "BF_SHARE_MICROLOAN": "Share of microloans at other lenders",
    "BF_L12_N": "Number of outside credits opened in the last year",
    "BF_L24_N": "Number of outside credits opened in the last 2 years",
    "PF_APP_RATE_MEAN": "Average interest rate on earlier approved loans",
    "PF_APP_RATE_MAX": "Highest interest rate on earlier approved loans",
    "PF_APP_MRATE_MEAN": "Average monthly interest rate on earlier approved loans",
    "PF_REFUSED_SHARE": "Share of earlier applications refused",
    "PF_L12_REFUSED_SHARE": "Share of applications refused in the last year",
    "PF_L24_REFUSED_SHARE": "Share of applications refused in the last 2 years",
    "PF_APP_CRED_TO_APP_MEAN": "Amount granted relative to amount asked on approved loans",
    "PF_APP_CNT_PAY_MEAN": "Average term of earlier approved loans",
    "PF_YIELD_MEAN": "Average risk yield tier of earlier applications",
    "IF_DPD_MEAN": "Average days late on earlier instalments",
    "IF_DPD_MAX": "Longest delay on an earlier instalment",
    "IF_DAYS_DIFF_MEAN": "Average payment timing against due date",
    "IF_DBD_MEAN": "Average days paid early on earlier instalments",
    "IF_PAY_RATIO_MEAN": "Average payment-to-instalment ratio",
    "IF_TOTAL_PAY_RATIO": "Total paid relative to total instalments due",
    "IF_SHARE_LATE": "Share of earlier instalments paid late",
    "IF_L12_SHARE_LATE": "Share of instalments paid late in the last year",
    "IF_L12_DPD_MEAN": "Average days late in the last year",
    "IF_L12_PAY_RATIO_MEAN": "Average payment-to-instalment ratio in the last year",
    "IF_TRUE_UNDERPAID_SHARE": "Share of true instalments underpaid",
    "IF_LAST_LOAN_DPD_MEAN": "Average days late on the most recent loan",
    "POSF_ACT_FUTURE_SUM": "Remaining instalments on active point-of-sale loans",
    "POSF_COMPLETED_SHARE": "Share of point-of-sale contracts completed",
    "POSF_DPD_MEAN": "Average days past due on point-of-sale loans",
    "POSF_L12_DPD_MEAN": "Average days past due on point-of-sale loans in the last year",
    "CCF_UTIL_MEAN": "Average credit card utilisation",
    "CCF_UTIL_MAX": "Highest credit card utilisation",
    "CCF_LAST_UTIL": "Most recent credit card utilisation",
    "CCF_L6_UTIL_MEAN": "Credit card utilisation in the last 6 months",
    "CCF_L12_UTIL_MEAN": "Credit card utilisation in the last year",
    "CCF_ATM_MEAN": "Average ATM cash drawings on credit cards",
    "CCF_CNT_ATM_MEAN": "Average monthly ATM drawings on credit cards",
    "CCF_CNT_DRAW_MEAN": "Average monthly drawings on credit cards",
    "CCF_L12_CNT_ATM_MEAN": "Monthly ATM card drawings in the last year",
    "CCF_PAY_TO_MIN_MEAN": "Card payments relative to the minimum due",
    "loan_prev_mean": "Average risk of the applicant's earlier loans with this lender",
    "loan_prev_max": "Risk of the riskiest earlier loan with this lender",
    "loan_prev_min": "Risk of the safest earlier loan with this lender",
    "loan_prev_last3": "Risk of the last three loans with this lender",
    "loan_prev_recent_mean": "Risk of recent loans with this lender",
    "loan_bureau_mean": "Average risk of the applicant's loans at other lenders",
    "loan_bureau_max": "Risk of the riskiest loan at another lender",
    "loan_bureau_last": "Risk of the latest loan at another lender",
    "loan_bureau_last3": "Risk of the last three loans at other lenders",
    "loan_bureau_recent_mean": "Risk of recent loans at other lenders",
    "rate_total_cost": "Total of all payments relative to the loan amount",
    "rate_now": "Estimated interest rate on this loan",
    "rate_now_on_price": "Estimated interest rate based on the price of the goods",
    "guess_ext_source_1": "Outside credit score 1 expected from the application form, age included",
    "gap_ext_source_1": "Outside credit score 1 against what the application form suggests",
    "gap_ext_source_2": "Outside credit score 2 against what the application form suggests",
    "gap_ext_source_3": "Outside credit score 3 against what the application form suggests",
    "AF_EXT1_DIV_AGE": "Outside credit score 1 per year of age",
    "AF_ID_TO_BIRTH": "Time since the ID document was issued relative to age",
    "AF_REG_TO_BIRTH": "Time since the registration was changed relative to age",
    "AF_EXT_SUM": "Sum of the outside credit scores",
    "AF_DEF30_RATIO": "Share of the applicant's contacts who pay 30 days late",
    "AF_DEF60_RATIO": "Share of the applicant's contacts who pay 60 days late",
    "REG_CITY_NOT_LIVE_CITY": "Registered city being different from the home city",
    "FLAG_WORK_PHONE": "Having given a work phone number",
    "BF_L24_CREDIT_SUM": "Total credit opened at other lenders in the last 2 years",
    "BF_L24_OVERDUE_MAX": "Largest overdue amount on credit opened elsewhere in the last 2 years",
    "BF_L12_OVERDUE_MAX": "Largest overdue amount on credit opened elsewhere in the last year",
    "BF_CC_DEBT_SUM": "Total credit card debt at other lenders",
    "BF_CC_DEBT_TO_CRED": "Card debt as a share of card credit at other lenders",
    "BF_ACT_CREDIT_SUM": "Total open credit at other lenders",
    "BF_ACT_MAX_OVERDUE_MAX": "Largest overdue amount ever on open credit at other lenders",
    "BF_OVERDUE_MAX": "Largest amount overdue now at another lender",
    "BF_DEBT_TO_CREDIT_MAX": "Highest debt as a share of credit on one outside loan",
    "BF_CLS_EARLY_PAYOFF_MAX": "Longest time a closed outside loan ran past its planned end",
    "BF_N_ACTIVE": "Number of open credits at other lenders",
    "PF_APP_TERM_MAX": "Latest end date of an earlier approved loan",
    "PF_RATE_MEAN": "Average interest cost on earlier applications",
    "IF_TRUE_UNDERPAID_SUM": "Total amount underpaid on earlier instalments",
    "IF_TRUE_PAY_RATIO_MIN": "Lowest share paid of any earlier instalment",
    "IF_DAYS_SINCE_LATE": "Time since the last late instalment",
    "IF_L12_AMT_PAY_SUM": "Total paid on instalments in the last year",
    "IF_DBD_MAX": "Most days an earlier instalment was paid ahead of time",
    "IF_LAST_LOAN_LATE_SHARE": "Share of instalments paid late on the most recent loan",
    "POSF_L12_FUTURE_MEAN": "Average instalments left on point-of-sale loans in the last year",
    "POSF_ACT_FUTURE_MAX": "Most instalments left on an open point-of-sale loan",
    "POSF_LAST_FUTURE": "Instalments left on the latest point-of-sale loan",
    "POSF_L24_DPD_MEAN": "Average days past due on point-of-sale loans in the last 2 years",
    "POSF_L24_DPD_DEF_MEAN": "Serious days past due on point-of-sale loans in the last 2 years",
    "CCF_L6_ATM_SUM": "Cash taken out on credit cards in the last 6 months",
    "CCF_L6_CNT_ATM_MEAN": "Monthly cash withdrawals on credit cards in the last 6 months",
    "CCF_TREND_BAL_L6": "Card balance in the last 6 months relative to its usual level",
    "CCF_TREND_UTIL_L12": "Card use in the last year relative to its usual level",
    "CCF_PAY_MAX": "Largest monthly card payment",
    "CCF_DRAW_PER_TXN_MEAN": "Average amount per card purchase or withdrawal",
    "AF_EXT_DIFF_13": "Outside credit score 1 minus outside credit score 3",
    "BF_L12_CREDIT_SUM": "Total credit opened at other lenders in the last year",
    "BF_LIMIT_UTIL_MEAN": "Average share of the credit limit used at other lenders",
    "BF_OVERDUE_SUM": "Total amount overdue now at other lenders",
    "IF_DBD_SUM": "Total days that earlier instalments were paid ahead of time",
    "IF_TRUE_L12_UNDERPAID": "Share of instalments underpaid in the last year",
    "XF_TOTAL_DEBT_TO_INCOME": "Total debt relative to income",
    "XF_BUR_ACT_DEBT_TO_INCOME": "Active outside debt relative to income",
    "XF_EXT_DIV_PREV_RATE": "Outside credit score relative to prior loan interest rate",
    "XF_EXT_X_ONTIME_L12": "Outside credit score combined with recent on-time payment rate",
}

CATEGORY_LABELS: dict[str, str] = {
    "NAME_CONTRACT_TYPE": "Loan type",
    "NAME_TYPE_SUITE": "Who accompanied the applicant",
    "NAME_INCOME_TYPE": "Income type",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_FAMILY_STATUS": "Family status",
    "NAME_HOUSING_TYPE": "Housing",
    "OCCUPATION_TYPE": "Occupation",
    "ORGANIZATION_TYPE": "Employer type",
    "WEEKDAY_APPR_PROCESS_START": "Weekday of the application",
    "FONDKAPREMONT_MODE": "Building repair fund",
    "HOUSETYPE_MODE": "House type",
    "WALLSMATERIAL_MODE": "Wall material",
    "EMERGENCYSTATE_MODE": "Emergency state of the building",
    "FLAG_OWN_CAR": "Owns a car",
    "FLAG_OWN_REALTY": "Owns real estate",
}

FIXED_VALUE_TEXT = "counted against this application"
# These columns count days back from the application, so a more negative value means a
# longer time. The text flips the comparison for them.
NEGATIVE_DAYS = frozenset(
    {
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "DAYS_LAST_PHONE_CHANGE",
    }
)


def bare(name: str) -> str:
    """The feature name without the `num__` or `cat__` prefix of the preprocessor."""
    return name.split("__", 1)[-1]


def humanize(name: str) -> str:
    """A readable fallback label: prefix removed, underscores to spaces, lower case."""
    text = bare(name).replace("_", " ").strip().lower()
    return text[:1].upper() + text[1:]


def label_for(name: str) -> str:
    """The plain-English label of a numeric feature."""
    return LABELS.get(bare(name)) or CATEGORY_LABELS.get(bare(name)) or humanize(name)


def has_label(name: str) -> bool:
    """True if a person can read the reason, so it does not fall back to the column's code."""
    code = bare(name)
    known = (*LABELS, *CATEGORY_LABELS)
    return code in known or any(code.startswith(f"{c}_") for c in CATEGORY_LABELS)


def refresh_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Swap every fallback label in a saved table of reasons for its plain one."""
    out = frame.copy()
    pairs = [(c, c.replace("feature_", "reason_")) for c in out if str(c).startswith("feature_")]
    for feature, reason in pairs:
        out[reason] = [
            label_for(f) + text.removeprefix(humanize(f)) if text.startswith(humanize(f)) else text
            for f, text in zip(out[feature], out[reason], strict=True)
        ]
    return out


def split_category(name: str) -> tuple[str, str] | None:
    """(column label, level) for a one-hot column such as cat__NAME_INCOME_TYPE_Working."""
    if not name.startswith("cat__"):
        return None
    rest = bare(name)
    for col in sorted(CATEGORY_LABELS, key=len, reverse=True):
        if rest.startswith(col + "_"):
            return CATEGORY_LABELS[col], rest[len(col) + 1 :]
    return humanize(name), ""


def describe(name: str, value: float, median: float) -> str:
    """One reason line: the label and how this applicant compares with the typical one."""
    cat = split_category(name)
    if cat is not None:
        col, level = cat
        return f"{col}: {level}" if level else col
    label = label_for(name)
    if np.isnan(value):
        return f"{label} is not on file"
    if bare(name) in NEGATIVE_DAYS:
        value, median = -value, -median
    if value > median:
        return f"{label} is higher than for the typical applicant"
    if value < median:
        return f"{label} is lower than for the typical applicant"
    return f"{label} {FIXED_VALUE_TEXT}"


def top_reasons(
    contrib: np.ndarray,
    X: np.ndarray,
    names: Sequence[str],
    medians: np.ndarray,
    k: int = 3,
) -> list[list[tuple[str, str]]]:
    """For each row, up to k (feature name, reason text) pairs, largest push first.

    `contrib` has one SHAP value per feature (no bias column). Only positive values count:
    they are what pushed the row toward decline. A one-hot column that is 0 is skipped,
    because "not in this group" is not a reason a person can read.
    """
    order = np.argsort(-contrib, axis=1)
    out: list[list[tuple[str, str]]] = []
    for r in range(len(contrib)):
        picks: list[tuple[str, str]] = []
        for j in order[r]:
            if contrib[r, j] <= 0 or len(picks) == k:
                break
            name = names[j]
            if name.startswith("cat__") and X[r, j] == 0:
                continue
            picks.append((bare(name), describe(name, float(X[r, j]), float(medians[j]))))
        out.append(picks)
    return out


def reasons_frame(
    ids: np.ndarray, pd_hat: np.ndarray, reasons: list[list[tuple[str, str]]], k: int = 3
) -> pd.DataFrame:
    """One row per declined applicant: id, predicted PD, then reason text and feature code."""
    data: dict[str, object] = {"SK_ID_CURR": ids, "predicted_pd": np.round(pd_hat, 4)}
    for i in range(k):
        data[f"reason_{i + 1}"] = [r[i][1] if len(r) > i else "" for r in reasons]
    for i in range(k):
        data[f"feature_{i + 1}"] = [r[i][0] if len(r) > i else "" for r in reasons]
    return pd.DataFrame(data)


def scorecard_reasons(
    points: np.ndarray,
    best: np.ndarray,
    features: Sequence[str],
    bin_labels: Sequence[Sequence[str]],
    bin_index: np.ndarray,
    k: int = 3,
) -> list[list[tuple[str, str]]]:
    """For each row, the k characteristics where it lost the most points.

    `points` is rows by features (WoEScorecard.feature_points), `best` the most points
    each feature can give, `bin_index` the bin of each row for each feature (-1 for none).
    """
    loss = best[None, :] - points
    order = np.argsort(-loss, axis=1)
    out: list[list[tuple[str, str]]] = []
    for r in range(len(points)):
        picks: list[tuple[str, str]] = []
        for j in order[r][:k]:
            if loss[r, j] <= 1e-9:
                break
            idx = int(bin_index[r, j])
            where = bin_labels[j][idx] if idx >= 0 else "not on file"
            if where.upper() == "MISSING":
                where = "not on file"
            lost = round(float(loss[r, j]), 1)
            picks.append((features[j], f"{label_for(features[j])}: {where} (lost {lost} points)"))
        out.append(picks)
    return out

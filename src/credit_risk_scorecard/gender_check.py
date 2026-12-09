"""What changes when CODE_GENDER is taken out of the model, and what still stands in for it.

Trains the model twice on the same split, once with CODE_GENDER as an input and once
without (the default in credit_risk_scorecard/model.py), and compares the decisions
for women and men at each model's own 20% decline threshold. Then it checks how much
gender information the remaining inputs still carry:
  1. Gender predictability: a logistic regression that predicts gender from the model's
     inputs. ROC-AUC 0.5 would mean no gender signal left; 1.0 would mean full.
  2. Proxies: correlation of each input with gender, next to that input's SHAP
     importance in the model without gender. An input that is both important and
     correlated with gender can carry gender into the decision.

Last, it puts 95% bootstrap intervals on the group results (approval rate, recall and
false-positive rate by gender and by age band, the gaps between groups, and the ROC-AUC
cost of dropping CODE_GENDER). Rows of the test split are resampled with the threshold
held fixed, so the intervals show sampling noise on this split only.

Run:  python -m credit_risk_scorecard.gender_check     (trains two models, about 6 minutes)
Writes reports/gender_check.md and reports/gender_check.json.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import evaluate as E
from . import explain, fairness
from . import model as M
from .config import RANDOM_STATE

GROUP_COLS = ["approval_rate", "tpr", "fpr", "observed_rate", "mean_pd"]
N_BOOT = 1000
YOUNGEST, OLDEST = "20-29", "60+"


def gender_rows(m: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = {r["group"]: r for r in m["fairness"]["gender"]}
    return rows["F"], rows["M"]


def proxy_table(
    art: dict[str, Any], top_shap: int = 20, min_corr: float = 0.10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [n.split("__", 1)[-1] for n in art["pre"].get_feature_names_out()]
    known = art["X_tr"]["CODE_GENDER"].isin(["F", "M"]).to_numpy()
    is_male = (art["X_tr"]["CODE_GENDER"] == "M").to_numpy()[known].astype(float)
    X = art["Xtr"][known]
    Xc = X - X.mean(axis=0)
    yc = is_male - is_male.mean()
    denom = np.sqrt((Xc**2).sum(axis=0) * (yc**2).sum())
    corr = np.divide(Xc.T @ yc, denom, out=np.zeros(X.shape[1]), where=denom > 0)

    _, sv, _ = explain.shap_values_for(art["lgbm"], art["Xte"], sample=2000, seed=RANDOM_STATE)
    imp = np.abs(sv).mean(axis=0)
    rank = np.empty_like(imp, dtype=int)
    rank[np.argsort(-imp)] = np.arange(1, len(imp) + 1)
    df = pd.DataFrame(
        {"feature": names, "corr_with_male": corr, "mean_abs_shap": imp, "shap_rank": rank}
    )
    proxies = df[(df.shap_rank <= top_shap) & (df.corr_with_male.abs() >= min_corr)]
    most_corr = df.reindex(df.corr_with_male.abs().sort_values(ascending=False).index).head(10)
    return proxies.sort_values("shap_rank"), most_corr


def gender_predictability(art: dict[str, Any]) -> float:
    tr = art["X_tr"]["CODE_GENDER"].isin(["F", "M"]).to_numpy()
    te = art["X_te"]["CODE_GENDER"].isin(["F", "M"]).to_numpy()
    y_tr = (art["X_tr"]["CODE_GENDER"] == "M").to_numpy()[tr]
    y_te = (art["X_te"]["CODE_GENDER"] == "M").to_numpy()[te]
    clf = LogisticRegression(max_iter=2000).fit(art["Xtr"][tr], y_tr)
    return float(roc_auc_score(y_te, clf.predict_proba(art["Xte"][te])[:, 1]))


def group_intervals(art: dict[str, Any], n_boot: int = N_BOOT) -> dict[str, Any]:
    """95% intervals on the gender and age-band tables for one fitted run."""
    args = (art["y_te"], art["p_gb"], art["pd_cal"], art["threshold"])
    gender, gender_gap = fairness.group_table_ci(
        art["X_te"]["CODE_GENDER"], *args, gaps=[("M", "F")], n_boot=n_boot
    )
    band, band_gap = fairness.group_table_ci(
        fairness.age_band(art["X_te"]["DAYS_BIRTH"]),
        *args,
        gaps=[(YOUNGEST, OLDEST)],
        n_boot=n_boot,
    )
    return {
        "gender": gender.to_dict(orient="records"),
        "gender_gap_m_minus_f": gender_gap.to_dict(orient="records"),
        "age_band": band.to_dict(orient="records"),
        "age_gap_20_29_minus_60plus": band_gap.to_dict(orient="records"),
    }


def roc_auc_cost_of_dropping_gender(
    with_art: dict[str, Any], without_art: dict[str, Any], n_boot: int = N_BOOT
) -> dict[str, float]:
    """ROC-AUC with CODE_GENDER minus ROC-AUC without it, on the same resampled rows."""
    y = np.asarray(with_art["y_te"])
    if not np.array_equal(y, np.asarray(without_art["y_te"])):
        raise ValueError("the two runs did not score the same test rows")
    scores = {"with": with_art["p_gb"], "without": without_art["p_gb"]}
    ci = E.bootstrap_ci(y, scores, roc_auc_score, n_boot, diff=("with", "without"))["diff"]
    value = roc_auc_score(y, scores["with"]) - roc_auc_score(y, scores["without"])
    return {"value": float(value), "lo": ci["lo"], "hi": ci["hi"]}


def interval_lines(iv: dict[str, Any]) -> list[str]:
    """Markdown for the interval section of the report."""

    def fmt(r: dict[str, Any], key: str) -> str:
        return f"{r[key]:.3f} ({r[key + '_lo']:.3f} to {r[key + '_hi']:.3f})"

    cost = iv["roc_auc_with_minus_without"]
    L = [
        "",
        f"## 95% intervals ({iv['n_boot']:,} bootstrap resamples of the test rows)",
        "",
        "Each threshold is held fixed, so these intervals show sampling noise on this split "
        "only. They do not cover a new split or a new model fit.",
        "",
        f"ROC-AUC with CODE_GENDER minus without: {cost['value']:+.4f} "
        f"({cost['lo']:+.4f} to {cost['hi']:+.4f}).",
        "",
        "### Women and men",
        "",
        "| Model | Group | Approval rate | TPR | FPR |",
        "|---|---|---|---|---|",
    ]
    for label, key in [("With gender", "with_gender"), ("Without gender", "without_gender")]:
        for r in iv[key]["gender"]:
            L.append(
                f"| {label} | {r['group']} | {fmt(r, 'approval_rate')} | {fmt(r, 'tpr')} | "
                f"{fmt(r, 'fpr')} |"
            )
    L += [
        "",
        "Gap, men minus women:",
        "",
        "| Model | Approval rate | TPR | FPR |",
        "|---|---|---|---|",
    ]
    for label, key in [("With gender", "with_gender"), ("Without gender", "without_gender")]:
        g = {r["metric"]: r for r in iv[key]["gender_gap_m_minus_f"]}
        cells = " | ".join(
            f"{g[m]['value']:+.3f} ({g[m]['lo']:+.3f} to {g[m]['hi']:+.3f})"
            for m in ("approval_rate", "tpr", "fpr")
        )
        L.append(f"| {label} | {cells} |")
    L += [
        "",
        "### Age bands (model without gender)",
        "",
        "| Age | Approval rate | TPR | FPR |",
        "|---|---|---|---|",
    ]
    for r in iv["without_gender"]["age_band"]:
        L.append(
            f"| {r['group']} | {fmt(r, 'approval_rate')} | {fmt(r, 'tpr')} | {fmt(r, 'fpr')} |"
        )
    g = {r["metric"]: r for r in iv["without_gender"]["age_gap_20_29_minus_60plus"]}
    cells = " | ".join(
        f"{g[m]['value']:+.3f} ({g[m]['lo']:+.3f} to {g[m]['hi']:+.3f})"
        for m in ("approval_rate", "tpr", "fpr")
    )
    L += [
        "",
        f"Gap, {YOUNGEST} minus {OLDEST}:",
        "",
        "| Approval rate | TPR | FPR |",
        "|---|---|---|",
        f"| {cells} |",
    ]
    return L


def main() -> None:
    df = M.load_frame()
    with_art: dict[str, Any] = {}
    with_g = M.run(df, exclude=(), n_boot=200, figures=False, save=False, artifacts=with_art)
    art: dict[str, Any] = {}
    without_g = M.run(df, artifacts=art, n_boot=200, figures=False, save=False)
    proxies, most_corr = proxy_table(art)
    auc_gender = gender_predictability(art)
    intervals = {
        "n_boot": N_BOOT,
        "with_gender": group_intervals(with_art),
        "without_gender": group_intervals(art),
        "roc_auc_with_minus_without": roc_auc_cost_of_dropping_gender(with_art, art),
    }

    out = {
        "with_gender": {
            "roc_auc": with_g["models"]["lightgbm"]["roc_auc"],
            "threshold": with_g["operating_point"]["threshold"],
            "gender": with_g["fairness"]["gender"],
            "age_band": with_g["fairness"]["age_band"],
        },
        "without_gender": {
            "roc_auc": without_g["models"]["lightgbm"]["roc_auc"],
            "threshold": without_g["operating_point"]["threshold"],
            "gender": without_g["fairness"]["gender"],
            "age_band": without_g["fairness"]["age_band"],
        },
        "gender_predictability_auc": auc_gender,
        "proxies": proxies.to_dict(orient="records"),
        "most_gender_correlated": most_corr.to_dict(orient="records"),
        "intervals": intervals,
    }
    (M.REPORTS_DIR / "gender_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    L = [
        "# Taking CODE_GENDER out of the model",
        "",
        "Generated by `python -m credit_risk_scorecard.gender_check`. Same 60/20/20 split as "
        "`python -m credit_risk_scorecard.model`. "
        "Each model is judged at its own threshold for declining the riskiest 20% "
        "(set on the calibration split). All numbers are on the test split.",
        "",
        "## Decisions for women and men",
        "",
        "| Model | ROC-AUC | Group | Approval rate | TPR | FPR | Observed default rate "
        "| Mean calibrated PD |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, m in [("With gender", with_g), ("Without gender", without_g)]:
        for r in gender_rows(m):
            L.append(
                f"| {label} | {m['models']['lightgbm']['roc_auc']:.3f} | {r['group']} | "
                f"{r['approval_rate']:.3f} | {r['tpr']:.3f} | {r['fpr']:.3f} | "
                f"{r['observed_rate']:.3f} | {r['mean_pd']:.3f} |"
            )
    L += [
        "",
        "Gap (men minus women):",
        "",
        "| Model | Approval rate | TPR | FPR |",
        "|---|---|---|---|",
    ]
    for label, m in [("With gender", with_g), ("Without gender", without_g)]:
        f, mm = gender_rows(m)
        L.append(
            f"| {label} | {mm['approval_rate'] - f['approval_rate']:+.3f} | "
            f"{mm['tpr'] - f['tpr']:+.3f} | {mm['fpr'] - f['fpr']:+.3f} |"
        )
    L += [
        "",
        "TPR: share of applicants who had payment difficulties that the model declines. "
        "FPR: share of applicants who had none that the model declines.",
        "",
        "## How much gender the remaining inputs still carry",
        "",
        f"A logistic regression that predicts gender from the model's inputs (without "
        f"CODE_GENDER) reaches ROC-AUC {auc_gender:.3f} on the test split.",
        "",
        "Inputs in the top 20 by SHAP importance (model without gender) whose correlation "
        "with being male is at least 0.10 in size:",
        "",
        "| Feature | SHAP rank | Mean abs SHAP | Correlation with male |",
        "|---|---|---|---|",
    ]
    for r in proxies.itertuples():
        L.append(
            f"| `{r.feature}` | {r.shap_rank} | {r.mean_abs_shap:.3f} | {r.corr_with_male:+.3f} |"
        )
    L += [
        "",
        "The 10 inputs most correlated with gender, whatever their importance:",
        "",
        "| Feature | Correlation with male | SHAP rank |",
        "|---|---|---|",
    ]
    for r in most_corr.itertuples():
        L.append(f"| `{r.feature}` | {r.corr_with_male:+.3f} | {r.shap_rank} |")
    L += interval_lines(intervals)
    (M.REPORTS_DIR / "gender_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""Do the history tables help? An ablation on the same split as the headline model.

Run:  python -m credit_risk_scorecard.history_check

Five LightGBM models, all with the hyperparameters in model.train_boosted (nothing is
tuned, so there is nothing to overfit to the test part):
  base                      application_train columns only (the headline model)
  base + bureau             plus other lenders' credits
  base + previous           plus earlier Home Credit applications
  base + installments       plus payment behaviour on earlier loans
  all                       all three groups

Every model uses model.split, so the train, calibration and test rows are identical to
the headline run. The test part is scored once per model. ROC-AUC and PR-AUC are on the
raw scores, as in model.py. Brier is on isotonic-calibrated PDs (fitted on the
calibration part), because the raw scores are inflated by class weighting.

Writes reports/history_check.json, reports/history_check.md and two figures.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import evaluate as E
from . import explain
from . import features as F
from . import history as H
from . import model as M
from .calibrate import CALIBRATORS
from .config import FIGURES_DIR, RANDOM_STATE

ARMS: dict[str, tuple[str, ...]] = {
    "base": (),
    "base + bureau": ("bureau",),
    "base + previous": ("previous",),
    "base + installments": ("installments",),
    "all": ("bureau", "previous", "installments"),
}
PREFIXES = {"bureau": "BUR_", "previous": "PREV_", "installments": "INST_"}


def fit_arm(
    df: pd.DataFrame, tables: dict[str, pd.DataFrame], groups: Sequence[str]
) -> dict[str, Any]:
    """Train one arm and score the test and calibration parts."""
    frame = H.add_history(df, [tables[g] for g in groups])
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = M.split(frame)
    pre = F.build_preprocessor(X_tr)
    Xtr = pre.fit_transform(X_tr).astype(np.float32)
    Xcal = pre.transform(X_cal).astype(np.float32)
    Xte = pre.transform(X_te).astype(np.float32)
    model = M.train_boosted(Xtr, y_tr)
    return {
        "pre": pre,
        "model": model,
        "Xte": Xte,
        "y_te": y_te,
        "y_cal": y_cal,
        "test_index": X_te.index,
        "n_features": int(Xtr.shape[1]),
        "p_te": model.predict_proba(Xte)[:, 1],
        "p_cal": model.predict_proba(Xcal)[:, 1],
    }


def paired_bootstrap(
    y: np.ndarray,
    raw: dict[str, np.ndarray],
    pds: dict[str, np.ndarray],
    n_boot: int,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, dict[str, float]]]:
    """95% intervals on the same resampled test rows for every arm.

    Returns {metric: {name: {lo, hi}}} for each arm, plus "<arm> minus base" entries
    for every arm other than base. Brier is on the calibrated PDs in `pds`.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    names = list(raw)
    draws: dict[str, dict[str, list[float]]] = {m: {} for m in ("roc_auc", "pr_auc", "brier")}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yi = y[i]
        if yi.min() == yi.max():
            continue
        vals = {
            "roc_auc": {k: roc_auc_score(yi, raw[k][i]) for k in names},
            "pr_auc": {k: average_precision_score(yi, raw[k][i]) for k in names},
            "brier": {k: E.brier(yi, pds[k][i]) for k in names},
        }
        for m, per in vals.items():
            for k, v in per.items():
                draws[m].setdefault(k, []).append(v)
                if k != "base":
                    draws[m].setdefault(f"{k} minus base", []).append(v - per["base"])
    return {
        m: {
            k: dict(zip(("lo", "hi"), map(float, np.percentile(d, [2.5, 97.5])), strict=True))
            for k, d in per.items()
        }
        for m, per in draws.items()
    }


def group_shares(sv: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    """Share of total mean |SHAP| that falls on each feature group."""
    imp = np.abs(sv).mean(axis=0)
    clean = [n.split("__", 1)[-1] for n in names]
    out = dict.fromkeys(("application", *PREFIXES), 0.0)
    for name, v in zip(clean, imp, strict=True):
        group = next((g for g, p in PREFIXES.items() if name.startswith(p)), "application")
        out[group] += float(v)
    total = sum(out.values())
    return {g: v / total for g, v in out.items()}


def run(
    df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    n_boot: int = 1000,
    figures: bool = True,
) -> dict[str, Any]:
    fits = {arm: fit_arm(df, tables, groups) for arm, groups in ARMS.items()}
    base = fits["base"]
    for arm, f in fits.items():
        if not f["test_index"].equals(base["test_index"]):
            raise RuntimeError(f"{arm} has a different test part from base")
    y_te = base["y_te"].to_numpy()

    pds: dict[str, np.ndarray] = {}
    for arm, f in fits.items():
        iso = CALIBRATORS["isotonic"]().fit(f["p_cal"], f["y_cal"])
        pds[arm] = iso.predict(f["p_te"])
    raw = {arm: f["p_te"] for arm, f in fits.items()}
    ci = paired_bootstrap(y_te, raw, pds, n_boot)

    arms: dict[str, Any] = {}
    for arm, f in fits.items():
        h = E.headline(y_te, f["p_te"])
        arms[arm] = {
            "groups": list(ARMS[arm]),
            "n_features_encoded": f["n_features"],
            "roc_auc": h["roc_auc"],
            "roc_auc_ci": ci["roc_auc"][arm],
            "pr_auc": h["pr_auc"],
            "pr_auc_ci": ci["pr_auc"][arm],
            "brier_isotonic": E.brier(y_te, pds[arm]),
            "brier_isotonic_ci": ci["brier"][arm],
        }
        if arm != "base":
            key = f"{arm} minus base"
            arms[arm]["gap_vs_base"] = {
                "roc_auc": arms[arm]["roc_auc"] - arms["base"]["roc_auc"],
                "roc_auc_ci": ci["roc_auc"][key],
                "pr_auc": arms[arm]["pr_auc"] - arms["base"]["pr_auc"],
                "pr_auc_ci": ci["pr_auc"][key],
                "brier_isotonic": arms[arm]["brier_isotonic"] - arms["base"]["brier_isotonic"],
                "brier_isotonic_ci": ci["brier"][key],
            }

    # Calibration and SHAP for the model with all three groups.
    full = fits["all"]
    cal = {"raw": raw["all"]}
    for name, cls in CALIBRATORS.items():
        cal[name] = cls().fit(full["p_cal"], full["y_cal"]).predict(raw["all"])
    calibration: dict[str, Any] = {
        name: {
            "brier": E.brier(y_te, p),
            "ece": E.ece(y_te, p),
            "mean_pd": float(np.mean(p)),
            "roc_auc": E.headline(y_te, p)["roc_auc"],
        }
        for name, p in cal.items()
    }
    calibration["observed_default_rate_test"] = float(y_te.mean())
    names = list(full["pre"].get_feature_names_out())
    _, sv, Xs = explain.shap_values_for(full["model"], full["Xte"], sample=2000, seed=RANDOM_STATE)
    if figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        E.plot_calibration(
            y_te,
            {"LightGBM raw": cal["raw"], "Platt": cal["platt"], "isotonic": cal["isotonic"]},
            path=FIGURES_DIR / "history_calibration.png",
        )
        explain.save_summary(sv, Xs, names, FIGURES_DIR / "history_shap_summary.png")

    return {
        "n_boot": n_boot,
        "test_rows": int(len(y_te)),
        "arms": arms,
        "calibration_all": calibration,
        "shap_top10_all": explain.top_features(sv, names, 10),
        "shap_group_share_all": group_shares(sv, names),
        "history_coverage": {
            g: float(df[H.ID_COL].isin(t[H.ID_COL]).mean()) for g, t in tables.items()
        },
    }


def markdown(r: dict[str, Any]) -> str:
    def rng(c: dict[str, float], d: int = 3) -> str:
        return f"{c['lo']:.{d}f} to {c['hi']:.{d}f}"

    L = [
        "# History features: ablation",
        "",
        "Generated by `python -m credit_risk_scorecard.history_check`. Do not edit by hand.",
        "",
        f"Test rows: {r['test_rows']:,}. {r['n_boot']:,} paired bootstrap resamples. Same split,"
        " seed and LightGBM settings for every row. Brier uses isotonic-calibrated PDs.",
        "",
        "| Model | ROC-AUC | 95% CI | PR-AUC | 95% CI | Brier | 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, a in r["arms"].items():
        L.append(
            f"| {arm} | {a['roc_auc']:.4f} | {rng(a['roc_auc_ci'])} | {a['pr_auc']:.4f} | "
            f"{rng(a['pr_auc_ci'])} | {a['brier_isotonic']:.4f} | "
            f"{rng(a['brier_isotonic_ci'], 4)} |"
        )
    L += [
        "",
        "## Gap to base (paired bootstrap)",
        "",
        "| Model | ROC-AUC gap | 95% CI | PR-AUC gap | 95% CI | Brier gap | 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, a in r["arms"].items():
        g = a.get("gap_vs_base")
        if g:
            L.append(
                f"| {arm} | {g['roc_auc']:+.4f} | {rng(g['roc_auc_ci'], 4)} | "
                f"{g['pr_auc']:+.4f} | {rng(g['pr_auc_ci'], 4)} | "
                f"{g['brier_isotonic']:+.4f} | {rng(g['brier_isotonic_ci'], 4)} |"
            )
    L += [
        "",
        "## Calibration (all groups, test part)",
        "",
        "| PDs | Mean PD | Brier | ECE | ROC-AUC |",
        "|---|---|---|---|---|",
    ]
    for name in ("raw", "platt", "isotonic"):
        c = r["calibration_all"][name]
        L.append(
            f"| {name} | {c['mean_pd']:.3f} | {c['brier']:.4f} | {c['ece']:.4f} | "
            f"{c['roc_auc']:.3f} |"
        )
    L += ["", "## Top 10 features by mean |SHAP| (all groups, 2,000 test rows)", ""]
    L += [f"{i}. `{f}` ({v:.3f})" for i, (f, v) in enumerate(r["shap_top10_all"], 1)]
    L += ["", "## Share of mean |SHAP| by feature group (all groups)", ""]
    L += [f"- {g}: {v:.1%}" for g, v in r["shap_group_share_all"].items()]
    L += ["", "## Share of applicants with any rows in each table", ""]
    L += [f"- {g}: {v:.1%}" for g, v in r["history_coverage"].items()]
    return "\n".join(L) + "\n"


def main(n_boot: int = 1000) -> None:
    df = M.load_frame()
    tables = {g: H.history_table(g) for g in H.GROUPS}
    r = run(df, tables, n_boot=n_boot)
    M.REPORTS_DIR.mkdir(exist_ok=True)
    (M.REPORTS_DIR / "history_check.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    md = markdown(r)
    (M.REPORTS_DIR / "history_check.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

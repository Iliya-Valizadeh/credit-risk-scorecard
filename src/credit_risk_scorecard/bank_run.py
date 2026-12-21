"""Run the bank-style report on the saved champion scores and the WoE scorecard.

Run:  python -m credit_risk_scorecard.bank_run          (after lean_v2 score)

It refits the scorecard on the train part (fast, no randomness), reads the saved lean
champion scores, and writes under reports/:

  bank_report.json            scorecard metrics, gap to the champion, stability, fairness
  cutoff_table_champion.csv   decline rate 5% to 40%, champion
  cutoff_table_scorecard.csv  the same for the scorecard
  score_bands_scorecard.csv   scorecard points in bands, default rate per band
  fairness_cutoff.csv         approval and default rates by gender and age band, both models
  reason_codes_scorecard.csv  top 3 reasons for each declined applicant, from points lost

The test part is not refitted or rescored by any model here. The scorecard has no tuning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import bank_report as B
from . import evaluate as E
from . import features_v2 as V
from . import model as M
from . import reason_codes as RC
from . import stability as ST
from .config import DATA_DIR
from .woe_scorecard import BASE_ODDS, BASE_SCORE, PDO, WoEScorecard

ID_COL = "SK_ID_CURR"
Risk = tuple[np.ndarray, np.ndarray, np.ndarray]  # risk on test, risk on calibration, PD on test


def build_tables(
    y: np.ndarray,
    ead: np.ndarray,
    gender: np.ndarray,
    days_birth: np.ndarray,
    models: dict[str, Risk],
    rate: float = M.FLAG_RATE,
) -> dict[str, Any]:
    """Cutoff tables and group fairness at the `rate` decline cutoff, for each model."""
    cutoff: dict[str, pd.DataFrame] = {}
    fair: dict[str, dict[str, pd.DataFrame]] = {}
    for name, (risk_te, risk_cal, pd_te) in models.items():
        cutoff[name] = B.cutoff_table(y, ead, risk_te, risk_cal, pd_te)
        declined = risk_te >= float(np.quantile(risk_cal, 1 - rate))
        fair[name] = B.fairness_at_cutoff(gender, days_birth, y, declined)
    return {"cutoff": cutoff, "fairness": fair}


def fairness_long(fair: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """One table: model, dimension (gender or age band), then the adverse_impact columns."""
    frames = []
    for model, dims in fair.items():
        for dim, table in dims.items():
            frames.append(table.assign(model=model, dimension=dim))
    cols = [
        "model",
        "dimension",
        *[c for c in frames[0].columns if c not in ("model", "dimension")],
    ]
    return pd.concat(frames)[cols].reset_index(drop=True)


def records(table: pd.DataFrame, decimals: int = 4) -> list[dict[str, Any]]:
    """A table as a list of rows for json, numbers rounded and numpy types made plain."""
    out = json.loads(table.round(decimals).to_json(orient="records"))
    return list(out)


def scorecard_reason_frame(
    sc: WoEScorecard,
    X: pd.DataFrame,
    ids: np.ndarray,
    pd_hat: np.ndarray,
    declined: np.ndarray,
    k: int = 3,
) -> pd.DataFrame:
    """Top k reasons (points lost against the best bin) for each declined applicant."""
    rows = np.flatnonzero(declined)
    Xd = X.iloc[rows]
    idx = np.column_stack([sc.bins[c].bin_index(Xd[c]) for c in sc.selected])
    labels = [sc.bins[c].labels for c in sc.selected]
    reasons = RC.scorecard_reasons(
        sc.feature_points(Xd), sc.best_points(), sc.selected, labels, idx, k
    )
    return RC.reasons_frame(ids[rows], pd_hat[rows], reasons, k)


def scorecard_summary(
    y_te: np.ndarray,
    champion_pd: np.ndarray,
    blend: np.ndarray,
    p_sc: np.ndarray,
    n_boot: int,
) -> dict[str, Any]:
    """Scorecard ROC-AUC with interval, and the paired gap to the champion and the blend."""
    boot = E.bootstrap_ci(
        y_te, {"champion": champion_pd, "scorecard": p_sc, "blend": blend}, roc_auc_score, n_boot
    )
    gap = E.bootstrap_ci(
        y_te, {"champion": champion_pd, "scorecard": p_sc}, roc_auc_score, n_boot,
        diff=("champion", "scorecard"),
    )["diff"]  # fmt: skip
    auc = {k: float(roc_auc_score(y_te, s)) for k, s in
           (("champion", champion_pd), ("scorecard", p_sc), ("blend", blend))}  # fmt: skip
    return {
        "roc_auc": auc,
        "ci": {k: boot[k] for k in auc},
        "gap_champion_minus_scorecard": {"diff": auc["champion"] - auc["scorecard"], **gap},
        "gap_blend_minus_scorecard": auc["blend"] - auc["scorecard"],
        "n_boot": n_boot,
        "scorecard_brier": E.brier(y_te, p_sc),
        "scorecard_ece": E.ece(y_te, p_sc),
        "scaling": {"pdo": PDO, "base_points": BASE_SCORE, "base_odds_good_to_bad": BASE_ODDS},
    }


def main(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    n_boot: int = 1000,
) -> dict[str, Any]:
    df = pd.read_csv(data_dir / "application_train.csv")
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = M.split(df)
    sc = WoEScorecard().fit(X_tr, y_tr)
    te = V.read_table(out_dir / "lean_scores_test.parquet")
    cal = V.read_table(out_dir / "lean_scores_cal.parquet")
    if not (
        np.array_equal(te[ID_COL], X_te[ID_COL]) and np.array_equal(cal[ID_COL], X_cal[ID_COL])
    ):
        raise RuntimeError("saved champion scores are not in the split order")
    yt, ead = y_te.to_numpy(), X_te["AMT_CREDIT"].to_numpy(dtype=float)
    p_sc, p_sc_cal = sc.predict_pd(X_te), sc.predict_pd(X_cal)
    pts_tr, pts_te = sc.score(X_tr), sc.score(X_te)

    lean_te, lean_cal = te["lean_pd"].to_numpy(), cal["lean_pd"].to_numpy()
    summary = scorecard_summary(yt, lean_te, te["v2_blend"].to_numpy(), p_sc, n_boot)
    bands = B.score_bands(pts_tr, y_tr.to_numpy(), pts_te, yt)
    models = {"champion": (lean_te, lean_cal, lean_te), "scorecard": (p_sc, p_sc_cal, p_sc)}
    gender, days = te["CODE_GENDER"].to_numpy(), te["DAYS_BIRTH"].to_numpy()
    tables = build_tables(yt, ead, gender, days, models)
    declined = p_sc >= float(np.quantile(p_sc_cal, 1 - M.FLAG_RATE))
    scorecard_reason_frame(sc, X_te, X_te[ID_COL].to_numpy(), p_sc, declined).to_csv(
        reports / "reason_codes_scorecard.csv", index=False
    )
    bands.round(4).to_csv(reports / "score_bands_scorecard.csv", index=False)
    for name, t in tables["cutoff"].items():
        t.round(6).to_csv(reports / f"cutoff_table_{name}.csv", index=False)
    fairness_long(tables["fairness"]).round(4).to_csv(reports / "fairness_cutoff.csv", index=False)

    out = {
        **summary,
        "n_features_scorecard": len(sc.selected),
        "score_bands": records(bands, 4),
        "scorecard_stability": {
            "score_psi_train_vs_test": ST.score_psi(pts_tr, pts_te),
            "note": "split-to-split check, not an out-of-time test",
        },
        "cutoff": {name: records(t, 4) for name, t in tables["cutoff"].items()},
        "fairness": {
            model: {dim: records(t, 4) for dim, t in dims.items()}
            for model, dims in tables["fairness"].items()
        },
        "declined_with_reasons_scorecard": int(declined.sum()),
    }
    (reports / "bank_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)[:1500])
    return out


if __name__ == "__main__":  # pragma: no cover
    main()

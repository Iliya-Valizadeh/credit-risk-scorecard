"""The lean champion: one pruned LightGBM with calibrated probabilities.

Run:  python -m credit_risk_scorecard.lean_v2 choose   # train part only, writes the protocol
      python -m credit_risk_scorecard.lean_v2 score    # scores the test part once

Why: the version 2 blend ranks best but needs two libraries, its rank average is not a
probability, and three of its five new feature families moved CV ROC-AUC by 0.0005 or
less. This module asks whether a single, smaller, calibrated model gives up much.

choose (reads only the train part, never calibration or test rows):
  1. Drop the three feature families the ablation showed add nothing (application
     ratios, other lenders' monthly status, point-of-sale and cash). Keep the rest.
  2. Cross-validate 3 candidates with the version 2 LightGBM settings, 5 folds, seed 42:
     unconstrained, monotone on the three outside credit scores, and monotone with
     colsample_bytree 0.2.
  3. Pick the best CV ROC-AUC, unless a monotone candidate is within 0.0005 of it, in
     which case the monotone one wins (a constraint a validator can read).
  4. Pick the calibrator (Platt or isotonic) by Brier score across the 5 folds of
     out-of-fold predictions: fit on 4 folds of them, judge on the 5th.
  5. Write reports/lean_protocol.json. It names the choice before any test row is scored.

score (refuses to run unless the protocol is intact and lean_final.json does not exist):
  refits on the full train part, calibrates with the out-of-fold map, scores the
  calibration and test parts once, and writes reports/lean_final.json, the scores and
  the reason codes.
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import ablation_v2 as A
from . import evaluate as E
from . import features_v2 as V
from . import final_v2 as FV
from . import model as M
from . import reason_codes as RC
from . import stability as ST
from . import tune_v2 as T
from .calibrate import CALIBRATORS
from .config import DATA_DIR, RANDOM_STATE, TARGET
from .expected_loss import expected_loss_table

PROTOCOL_NAME = "lean_protocol.json"
FINAL_NAME = "lean_final.json"
OOF_NAME = "oof_lean.parquet"
NOT_SCORED = "test set not yet scored"
LEAN_FAMILIES = ("credit_card", "recent_history")
DROPPED_FAMILIES = ("app_domain", "bureau_balance", "pos_cash")
MONOTONE_FEATURES = ("num__EXT_SOURCE_1", "num__EXT_SOURCE_2", "num__EXT_SOURCE_3")
TOLERANCE = 0.0005
SEED = RANDOM_STATE
N_BOOT = 1000
TOP_FEATURES = 10
CANDIDATES: dict[str, dict[str, Any]] = {
    "lean": {"monotone": False, "colsample_bytree": None},
    "lean monotone": {"monotone": True, "colsample_bytree": None},
    "lean monotone colsample 0.2": {"monotone": True, "colsample_bytree": 0.2},
}


class LeanProtocolError(RuntimeError):
    """The lean protocol is missing or changed, or the test part was already scored."""


def monotone_vector(names: list[str], features: tuple[str, ...] = MONOTONE_FEATURES) -> list[int]:
    """-1 (risk falls as the value rises) for the listed features, 0 for the rest."""
    return [-1 if n in features else 0 for n in names]


def candidate_params(
    base_cfg: dict[str, Any],
    cand: dict[str, Any],
    names: list[str],
    y: np.ndarray,
    seed: int = SEED,
) -> dict[str, Any]:
    """lgb.train parameters for one candidate, from the locked version 2 settings."""
    cfg = dict(base_cfg)
    if cand["colsample_bytree"] is not None:
        cfg["colsample_bytree"] = cand["colsample_bytree"]
    params = T.lgb_params(cfg, y, seed)
    if cand["monotone"]:
        params["monotone_constraints"] = monotone_vector(names)
    return params


def select_candidate(
    cv: dict[str, float], monotone: dict[str, bool], tolerance: float = TOLERANCE
) -> str:
    """Highest CV ROC-AUC, except that a monotone candidate within `tolerance` of it wins."""
    best = max(cv, key=lambda k: cv[k])
    near = [k for k in cv if monotone[k] and cv[k] >= cv[best] - tolerance]
    return max(near, key=lambda k: cv[k]) if near else best


def choose_calibrator(oof: np.ndarray, y: np.ndarray, fold: np.ndarray) -> dict[str, Any]:
    """The calibrator with the lowest mean Brier score on held-out folds of the OOF scores."""
    brier: dict[str, list[float]] = {k: [] for k in CALIBRATORS}
    for k in np.unique(fold):
        fit, hold = fold != k, fold == k
        for name, cls in CALIBRATORS.items():
            p = cls().fit(oof[fit], y[fit]).predict(oof[hold])
            brier[name].append(E.brier(y[hold], p))
    mean = {k: float(np.mean(v)) for k, v in brier.items()}
    return {"chosen": min(mean, key=lambda k: mean[k]), "mean_brier_by_calibrator": mean}


def choose(
    X: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    names: list[str],
    base_cfg: dict[str, Any],
    out_dir: Path,
    candidates: dict[str, dict[str, Any]] | None = None,
    n_splits: int = 5,
    max_trees: int = T.MAX_TREES,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """CV of every candidate, the choice, the calibrator. Writes the out-of-fold file."""
    cands = candidates or CANDIDATES
    results: dict[str, dict[str, Any]] = {}
    for name, cand in cands.items():
        r = A.cv_arm(X, y, candidate_params(base_cfg, cand, names, y), n_splits, SEED, max_trees)
        results[name] = r
        log(f"[{name}] cv roc-auc {r['cv_roc_auc_mean']:.4f} in {r['fit_seconds']:.0f}s")
        gc.collect()
    cv = {k: r["cv_roc_auc_mean"] for k, r in results.items()}
    chosen = select_candidate(cv, {k: bool(c["monotone"]) for k, c in cands.items()})
    r = results[chosen]
    cal = choose_calibrator(r["oof"], y, r["fold"])
    A._save_oof(ids, y, r["oof"], r["fold"], out_dir / OOF_NAME)
    gain = r["gain"]
    return {
        "candidates": {
            k: {
                "monotone": bool(cands[k]["monotone"]),
                "colsample_bytree": cands[k]["colsample_bytree"] or base_cfg["colsample_bytree"],
                "cv_roc_auc_mean": v["cv_roc_auc_mean"],
                "cv_roc_auc_sd": v["cv_roc_auc_sd"],
                "fold_roc_auc": v["fold_roc_auc"],
                "best_iteration": v["best_iteration"],
            }
            for k, v in results.items()
        },
        "chosen": chosen,
        "chosen_cv": {
            "cv_roc_auc_mean": r["cv_roc_auc_mean"],
            "fold_roc_auc": r["fold_roc_auc"],
            "roc_auc_oof": r["roc_auc_oof"],
        },
        "n_estimators_for_refit": int(np.median(r["best_iteration"])),
        "calibrator": cal,
        "n_features_with_gain": int((gain > 0).sum()),
        "oof_sha256": T.file_hash(out_dir / OOF_NAME),
        "oof": r["oof"],
        "fold": r["fold"],
    }


def build_protocol(
    chosen: dict[str, Any],
    base_cfg: dict[str, Any],
    names: list[str],
    v2_protocol: dict[str, Any],
    n_rows: int,
) -> dict[str, Any]:
    """The protocol json content: the choice, the rule that made it, and the CV evidence."""
    cands = chosen["candidates"]
    pick = cands[chosen["chosen"]]
    v2 = v2_protocol["cv_results"]
    blend_folds = v2["blend"]["fold_roc_auc"]
    paired = T.paired_diff(chosen["chosen_cv"]["fold_roc_auc"], blend_folds)
    return {
        "status": NOT_SCORED,
        "written_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": T.code_version(),
        "selection_data": f"5-fold CV on the train part only ({n_rows:,} rows), folds from seed 42",
        "note": "Second look at the test part: the v2 blend and v2 LightGBM were already "
        "scored on it once (reports/v2_final.json). This model is chosen without reading it.",
        "features": {
            "n_features": len(names),
            "sha256_of_ordered_names": T.feature_hash(names),
            "kept_new_families": list(LEAN_FAMILIES),
            "dropped_families": list(DROPPED_FAMILIES),
            "drop_rule": "dropping each family alone changed v2 CV ROC-AUC by 0.0005 or "
            "less (reports/v2_feature_ablation.json#leave_one_family_out)",
        },
        "lightgbm": {
            "config": {
                **base_cfg,
                "colsample_bytree": pick["colsample_bytree"],
            },
            "seed": SEED,
            "monotone_features": list(MONOTONE_FEATURES) if pick["monotone"] else [],
            "monotone_direction": "-1: risk does not rise as the outside credit score rises",
            "n_estimators_for_refit": chosen["n_estimators_for_refit"],
            "n_estimators_rule": "median best iteration over the 5 folds",
            "class_weighting": "scale_pos_weight as in the rest of the repo; the "
            "calibrator removes its effect on the probabilities",
        },
        "selection": {
            "candidates": cands,
            "rule": f"highest CV ROC-AUC, except a monotone candidate within {TOLERANCE} of "
            "the best wins",
            "chosen": chosen["chosen"],
        },
        "calibration": {
            "fitted_on": "out-of-fold predictions on the train part",
            "chosen": chosen["calibrator"]["chosen"],
            "rule": "lowest mean Brier score on held-out folds of the out-of-fold predictions",
            "mean_brier_by_calibrator": chosen["calibrator"]["mean_brier_by_calibrator"],
        },
        "oof_file_sha256": chosen["oof_sha256"],
        "cv_vs_v2_blend": {
            "lean_cv_roc_auc_mean": chosen["chosen_cv"]["cv_roc_auc_mean"],
            "v2_blend_cv_roc_auc_mean": v2["blend"]["cv_roc_auc_mean"],
            "paired_fold_differences_lean_minus_blend": paired,
        },
        "decision_rule": "Recommend the lean model for production if its test ROC-AUC is "
        "within 0.002 of the blend (simpler, one library, calibrated); otherwise say the "
        "blend ranks better and name the cost.",
    }


def load_lean_protocol(reports: Path, out_dir: Path) -> dict[str, Any]:
    """Read the lean protocol and refuse to go on if the lock is not intact."""
    path = reports / PROTOCOL_NAME
    if not path.exists():
        raise LeanProtocolError(f"{path} is missing: run the choose step first")
    if (reports / FINAL_NAME).exists():
        raise LeanProtocolError(f"{reports / FINAL_NAME} exists: the test part is scored once")
    p: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if p["status"] != NOT_SCORED:
        raise LeanProtocolError(f"protocol status is {p['status']!r}")
    if T.file_hash(out_dir / OOF_NAME) != p["oof_file_sha256"]:
        raise LeanProtocolError(f"{OOF_NAME} changed since the protocol was written")
    return p


def fit_lean(
    X: np.ndarray, y: np.ndarray, names: list[str], protocol: dict[str, Any]
) -> lgb.Booster:
    """The locked LightGBM, fitted once on the full train part."""
    lg = protocol["lightgbm"]
    cand = {"monotone": bool(lg["monotone_features"]), "colsample_bytree": None}
    params = candidate_params(lg["config"], cand, names, y, int(lg["seed"]))
    return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=lg["n_estimators_for_refit"])


def calibrated_scores(
    oof: np.ndarray, y_oof: np.ndarray, protocol: dict[str, Any], *raw: np.ndarray
) -> list[np.ndarray]:
    """Fit the locked calibrator on the out-of-fold scores and map each array in `raw`."""
    cal = CALIBRATORS[protocol["calibration"]["chosen"]]().fit(oof, y_oof)
    return [cal.predict(r) for r in raw]


def decline_cutoff(pd_cal: np.ndarray, rate: float = M.FLAG_RATE) -> float:
    """The PD at or above which an applicant is declined: calibration-part quantile."""
    return float(np.quantile(pd_cal, 1 - rate))


def evaluate(
    y_te: np.ndarray,
    ead: np.ndarray,
    pd_te: np.ndarray,
    pd_cal: np.ndarray,
    raw_te: np.ndarray,
    blend_te: np.ndarray,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Test ROC-AUC with interval, paired difference vs the blend, calibration, decision."""
    boot = FV.paired_auc_bootstrap(
        y_te, {"lean": pd_te, "v2 blend": blend_te}, (("lean", "v2 blend"),), n_boot
    )
    thr = decline_cutoff(pd_cal)
    return {
        "test_rows": int(len(y_te)),
        "roc_auc": boot["arms"]["lean"],
        "pr_auc": float(average_precision_score(y_te, pd_te)),
        "v2_blend_roc_auc": boot["arms"]["v2 blend"],
        "difference_lean_minus_blend": boot["differences"]["lean minus v2 blend"],
        "n_boot": n_boot,
        "calibration": {
            "brier": E.brier(y_te, pd_te),
            "ece": E.ece(y_te, pd_te),
            "mean_pd": float(np.mean(pd_te)),
            "observed_default_rate": float(np.mean(y_te)),
            "raw_ece_before_calibration": E.ece(y_te, raw_te),
        },
        "decision": {
            "operating_point": f"decline the riskiest {M.FLAG_RATE:.0%}; cutoff from the "
            "calibration part",
            **FV.decision_metrics(y_te, pd_te, thr),
        },
        "expected_loss": expected_loss_table(y_te, ead, pd_te, pd_te, thr),
    }


def importance_summary(
    names: list[str], gain: np.ndarray, families: list[str], k: int = TOP_FEATURES
) -> dict[str, Any]:
    """Family shares of gain and the top-k features (same shape as final_v2)."""
    out: dict[str, Any] = FV.gain_by_family(names, gain, families)
    out["top10"] = out["top10"][:k]
    return out


def reason_codes_for(
    booster: lgb.Booster,
    X: np.ndarray,
    ids: np.ndarray,
    pd_hat: np.ndarray,
    declined: np.ndarray,
    names: list[str],
    medians: np.ndarray,
) -> pd.DataFrame:
    """Top 3 reasons for each declined applicant, from LightGBM's TreeSHAP values."""
    rows = np.flatnonzero(declined)
    contrib = np.asarray(booster.predict(X[rows], pred_contrib=True))[:, :-1]
    reasons = RC.top_reasons(contrib, X[rows], names, medians)
    return RC.reasons_frame(ids[rows], pd_hat[rows], reasons)


def stability_summary(
    oof_pd: np.ndarray,
    insample_pd: np.ndarray,
    pd_te: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    names: list[str],
    gain: np.ndarray,
) -> dict[str, Any]:
    """PSI of the score (out-of-fold and in-sample train against test) and CSI of the top inputs."""
    top = [int(j) for j in np.argsort(-gain)[:TOP_FEATURES]]
    psi_oof = ST.score_psi(oof_pd, pd_te)
    psi_in = ST.score_psi(insample_pd, pd_te)
    return {
        "kind": "split-to-split check on random parts of one table, not an out-of-time test",
        "score_psi_train_oof_vs_test": psi_oof,
        "score_psi_train_insample_vs_test": psi_in,
        "score_status": ST.status(max(psi_oof, psi_in)),
        "csi_top10_by_gain": ST.csi_table(X_tr, X_te, [RC.bare(n) for n in names], top),
    }


def main_choose(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
) -> dict[str, Any]:
    """Build the train matrix and write the protocol. Reads no calibration or test row."""
    t0 = time.time()
    v2_protocol = json.loads((reports / T.PROTOCOL_NAME).read_text(encoding="utf-8"))
    if (reports / PROTOCOL_NAME).exists():
        raise LeanProtocolError(f"{reports / PROTOCOL_NAME} exists: the choice is made once")
    print(f"[start] free RAM {A.free_ram_mb()} MB", flush=True)
    X_tr, y_ser = A.load_train_part(data_dir)
    fams = {f: V.read_family(f, out_dir) for f in LEAN_FAMILIES}
    blocks = A.make_blocks(X_tr, A.history_cache(data_dir, out_dir), fams)
    names, X = A.assemble(blocks, [A.CURRENT, *LEAN_FAMILIES])
    y = y_ser.to_numpy()
    ids = X_tr[A.ID_COL].to_numpy()
    del blocks, X_tr
    gc.collect()
    chosen = choose(X, y, ids, names, v2_protocol["lightgbm"]["config"], out_dir)
    protocol = build_protocol(chosen, v2_protocol["lightgbm"]["config"], names, v2_protocol, len(y))
    protocol["runtime_seconds"] = round(time.time() - t0, 1)
    (reports / PROTOCOL_NAME).write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"[saved] {reports / PROTOCOL_NAME}", flush=True)
    return protocol


def main_score(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Score the calibration and test parts once with the locked choice."""
    t0 = time.time()
    protocol = load_lean_protocol(reports, out_dir)
    print(f"[start] free RAM {A.free_ram_mb()} MB", flush=True)
    df = pd.read_csv(data_dir / "application_train.csv")
    parts = M.split(df)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = parts
    mats, cur_names = FV.history_matrices(parts, A.history_cache(data_dir, out_dir))
    blocks = [[m] for m in mats]
    fam_cols: dict[str, list[str]] = {}
    for fam in LEAN_FAMILIES:
        table = V.read_family(fam, out_dir)
        for j, part in enumerate((X_tr, X_cal, X_te)):
            att = V.attach(part[A.ID_COL], table)
            fam_cols[fam] = [str(c) for c in att.columns]
            blocks[j].append(att.to_numpy(dtype=np.float32))
    names = cur_names + [c for f in LEAN_FAMILIES for c in fam_cols[f]]
    if T.feature_hash(names) != protocol["features"]["sha256_of_ordered_names"]:
        raise LeanProtocolError("the feature list differs from the one in the protocol")
    Xtr, Xcal, Xte = (np.hstack(b) for b in blocks)
    del blocks, mats
    gc.collect()
    y = y_tr.to_numpy()

    booster = fit_lean(Xtr, y, names, protocol)
    raw_cal, raw_te = (np.asarray(booster.predict(x)) for x in (Xcal, Xte))
    insample = np.asarray(booster.predict(Xtr))
    oof = V.read_table(out_dir / OOF_NAME)
    oof_raw, y_oof = oof["oof"].to_numpy(), oof[TARGET].to_numpy()
    pd_cal, pd_te, pd_in, pd_oof = calibrated_scores(
        oof_raw, y_oof, protocol, raw_cal, raw_te, insample, oof_raw
    )
    print("[lean] scored", flush=True)

    blend = V.read_table(out_dir / "v2_scores_test.parquet")
    yt, ead = y_te.to_numpy(), X_te["AMT_CREDIT"].to_numpy(dtype=np.float64)
    if not (np.array_equal(blend[TARGET].to_numpy(), yt) and np.allclose(blend["AMT_CREDIT"], ead)):
        raise LeanProtocolError("the saved blend scores are not on the same test rows")
    result = evaluate(yt, ead, pd_te, pd_cal, raw_te, blend["v2 blend"].to_numpy(), n_boot)

    gain = booster.feature_importance("gain")
    families = FV.assign_families(names, fam_cols)
    thr = decline_cutoff(pd_cal)
    declined = pd_te >= thr
    medians = np.nanmedian(Xtr, axis=0)
    reasons = reason_codes_for(
        booster, Xte, X_te[A.ID_COL].to_numpy(), pd_te, declined, names, medians
    )
    reasons.to_csv(reports / "reason_codes_lightgbm.csv", index=False)
    result["stability"] = stability_summary(pd_oof, pd_in, pd_te, Xtr, Xte, names, gain)
    result["importance"] = importance_summary(names, gain, families)
    result["n_features"] = len(names)
    result["n_estimators"] = int(booster.num_trees())
    result["protocol_sha256"] = T.file_hash(reports / PROTOCOL_NAME)
    result["scored_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    result["declined_with_reasons"] = int(len(reasons))

    for split, ids_, y_, raw, p in (
        ("cal", X_cal[A.ID_COL], y_cal.to_numpy(), raw_cal, pd_cal),
        ("test", X_te[A.ID_COL], yt, raw_te, pd_te),
    ):
        frame = pd.DataFrame(
            {A.ID_COL: ids_.to_numpy("int32"), TARGET: y_.astype("int8"),
             "lean_raw": raw.astype("float32"), "lean_pd": p.astype("float32")}
        )  # fmt: skip
        if split == "test":
            frame["AMT_CREDIT"] = ead.astype("float32")
            frame["v2_blend"] = blend["v2 blend"].to_numpy().astype("float32")
            frame["CODE_GENDER"] = X_te["CODE_GENDER"].to_numpy()
            frame["DAYS_BIRTH"] = X_te["DAYS_BIRTH"].to_numpy(dtype="float32")
        V.write_table(frame, out_dir / f"lean_scores_{split}.parquet")
    result["runtime_seconds"] = round(time.time() - t0, 1)
    (reports / FINAL_NAME).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {reports / FINAL_NAME}", flush=True)
    return result


def main_reasons(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
) -> pd.DataFrame:
    """Rewrite the reason codes from the locked model without scoring anything new.

    Refits the locked LightGBM, checks that it gives the saved test scores (so it is the
    same model), and writes reports/reason_codes_lightgbm.csv for the declined applicants.
    """
    protocol = json.loads((reports / PROTOCOL_NAME).read_text(encoding="utf-8"))
    saved = V.read_table(out_dir / "lean_scores_test.parquet")
    df = pd.read_csv(data_dir / "application_train.csv")
    parts = M.split(df)
    (X_tr, y_tr), (X_cal, _), (X_te, _) = parts
    mats, cur_names = FV.history_matrices(parts, A.history_cache(data_dir, out_dir))
    blocks = [[m] for m in mats]
    for fam in LEAN_FAMILIES:
        table = V.read_family(fam, out_dir)
        for j, part in enumerate((X_tr, X_cal, X_te)):
            blocks[j].append(V.attach(part[A.ID_COL], table).to_numpy(dtype=np.float32))
    names = cur_names + [c for f in LEAN_FAMILIES for c in V.read_family(f, out_dir).columns[1:]]
    if T.feature_hash(names) != protocol["features"]["sha256_of_ordered_names"]:
        raise LeanProtocolError("the feature list differs from the one in the protocol")
    Xtr, _, Xte = (np.hstack(b) for b in blocks)
    booster = fit_lean(Xtr, y_tr.to_numpy(), names, protocol)
    raw = np.asarray(booster.predict(Xte))
    if not np.allclose(raw, saved["lean_raw"].to_numpy(), atol=1e-6):
        raise LeanProtocolError("the refit does not reproduce the saved test scores")
    pd_te = saved["lean_pd"].to_numpy()
    cal = V.read_table(out_dir / "lean_scores_cal.parquet")
    declined = pd_te >= decline_cutoff(cal["lean_pd"].to_numpy())
    reasons = reason_codes_for(
        booster, Xte, X_te[A.ID_COL].to_numpy(), pd_te, declined, names, np.nanmedian(Xtr, axis=0)
    )
    reasons.to_csv(reports / "reason_codes_lightgbm.csv", index=False)
    return reasons


if __name__ == "__main__":  # pragma: no cover
    import sys

    {"choose": main_choose, "score": main_score, "reasons": main_reasons}[sys.argv[1]]()

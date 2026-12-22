"""Full-history modelling pipeline: ablation, CV tuning, blending and single-shot test scoring.

Commands:
  python -m credit_risk_scorecard.full_history ablation  # train split only
  python -m credit_risk_scorecard.full_history tune      # train split only, writes protocol
  python -m credit_risk_scorecard.full_history score     # scores test split once

Every modelling choice uses 5-fold stratified CV on the exact same train split (184,506
rows, seed 42) as model.py, tune_v2.py and lean_v2.py. The calibration split (61,502
rows) sets only the 20% decline cutoff. The test split (61,503 rows) is scored once,
after reports/full_protocol.json is written and committed.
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
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from . import ablation_v2 as A
from . import bank_report as BR
from . import bank_run as BRUN
from . import evaluate as E
from . import features as F
from . import features_full as FF
from . import features_v2 as V
from . import final_v2 as FV
from . import lean_v2 as L
from . import model as M
from . import stability as ST
from . import tune_v2 as T
from .calibrate import CALIBRATORS
from .config import DATA_DIR, RANDOM_STATE, TARGET
from .expected_loss import expected_loss_table
from .woe_scorecard import WoEScorecard

THREADS = 4
MAX_TREES = 5000
EARLY_STOPPING = 100
SEEDS = (42, 43, 44)
N_BOOT = 1000
WEIGHT_STEP = 0.05
TOP_FEATURES = 10

ABLATION_NAME = "full_ablation.json"
TUNING_NAME = "full_tuning.json"
PROTOCOL_NAME = "full_protocol.json"
FINAL_NAME = "full_final.json"
BANK_NAME = "full_bank_report.json"
NOT_SCORED = "test set not yet scored"

OOF_FILES: dict[str, str] = {
    "lgbm": "oof_full_lgbm.parquet",
    "lgbm_et": "oof_full_lgbm_et.parquet",
    "xgboost": "oof_full_xgboost.parquet",
    "catboost": "oof_full_catboost.parquet",
}

BASE_LGB_CFG: dict[str, Any] = {
    "learning_rate": 0.02,
    "num_leaves": 31,
    "min_child_samples": 100,
    "colsample_bytree": 0.15,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
}

LGB_SEARCH_CONFIGS: list[dict[str, Any]] = [
    {
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 100,
        "colsample_bytree": 0.10,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "min_split_gain": 0.02,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 200,
        "colsample_bytree": 0.10,
        "subsample": 0.85,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 20.0,
        "min_split_gain": 0.0,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 15,
        "min_child_samples": 200,
        "colsample_bytree": 0.12,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "min_split_gain": 0.0,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 24,
        "min_child_samples": 150,
        "colsample_bytree": 0.08,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 3.0,
        "reg_lambda": 15.0,
        "min_split_gain": 0.02,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 47,
        "min_child_samples": 300,
        "colsample_bytree": 0.10,
        "subsample": 0.85,
        "subsample_freq": 1,
        "reg_alpha": 2.0,
        "reg_lambda": 25.0,
        "min_split_gain": 0.02,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 100,
        "colsample_bytree": 0.20,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "min_split_gain": 0.02,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 20,
        "min_child_samples": 100,
        "colsample_bytree": 0.07,
        "subsample": 0.75,
        "subsample_freq": 1,
        "reg_alpha": 5.0,
        "reg_lambda": 20.0,
        "min_split_gain": 0.01,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 400,
        "colsample_bytree": 0.15,
        "subsample": 0.85,
        "subsample_freq": 1,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "min_split_gain": 0.0,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 150,
        "colsample_bytree": 0.10,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 50.0,
        "min_split_gain": 0.0,
    },
    {
        "learning_rate": 0.02,
        "num_leaves": 15,
        "min_child_samples": 100,
        "colsample_bytree": 0.08,
        "subsample": 0.85,
        "subsample_freq": 1,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "min_split_gain": 0.02,
    },
]

LGB_ET_CFG: dict[str, Any] = {
    "learning_rate": 0.02,
    "num_leaves": 31,
    "min_child_samples": 100,
    "colsample_bytree": 0.15,
    "subsample": 0.80,
    "subsample_freq": 1,
    "reg_alpha": 1.0,
    "reg_lambda": 10.0,
    "extra_trees": True,
}

XGB_SEARCH_CONFIGS: list[dict[str, Any]] = [
    {
        "learning_rate": 0.02,
        "max_depth": 4,
        "min_child_weight": 80,
        "colsample_bytree": 0.12,
        "subsample": 0.80,
        "reg_alpha": 2.0,
        "reg_lambda": 15.0,
    },
    {
        "learning_rate": 0.02,
        "max_depth": 5,
        "min_child_weight": 100,
        "colsample_bytree": 0.10,
        "subsample": 0.80,
        "reg_alpha": 3.0,
        "reg_lambda": 20.0,
    },
    {
        "learning_rate": 0.02,
        "max_depth": 6,
        "min_child_weight": 150,
        "colsample_bytree": 0.10,
        "subsample": 0.80,
        "reg_alpha": 5.0,
        "reg_lambda": 30.0,
    },
]

CATBOOST_CFG: dict[str, Any] = {
    "depth": 6,
    "learning_rate": 0.04,
    "l2_leaf_reg": 12.0,
    "rsm": 0.20,
    "iterations": 4000,
    "od_wait": 100,
}


class FullProtocolError(RuntimeError):
    """The full-history protocol is missing, modified or already scored."""


def gini(y_true: np.ndarray, score: np.ndarray) -> float:
    """Gini coefficient: 2 * ROC-AUC - 1."""
    return float(2.0 * roc_auc_score(y_true, score) - 1.0)


def ks_stat(y_true: np.ndarray, score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: maximum separation between TPR and FPR."""
    fpr, tpr, _ = roc_curve(y_true, score)
    return float(np.max(tpr - fpr))


def lgb_train_params(
    cfg: dict[str, Any], y: np.ndarray, weighted: bool, seed: int = RANDOM_STATE
) -> dict[str, Any]:
    """Build lgb.train parameter dict."""
    spw = float((y == 0).sum() / (y == 1).sum()) if weighted else 1.0
    return {
        **cfg,
        "objective": "binary",
        "metric": "auc",
        "scale_pos_weight": spw,
        "seed": seed,
        "num_threads": THREADS,
        "verbose": -1,
    }


def make_full_blocks(
    X_tr: pd.DataFrame,
    families: dict[str, pd.DataFrame],
) -> tuple[dict[str, tuple[list[str], np.ndarray]], dict[str, list[str]]]:
    """Build float32 train matrices for the base application block and each full family."""
    app_names, [app_mat] = FF.encode_application_native(X_tr)
    blocks: dict[str, tuple[list[str], np.ndarray]] = {"app_native": (app_names, app_mat)}
    fam_cols: dict[str, list[str]] = {}
    for fam, table in families.items():
        att = FF.attach(X_tr[FF.ID_COL], table)
        cols = [str(c) for c in att.columns]
        blocks[fam] = (cols, att.to_numpy(dtype=np.float32))
        fam_cols[fam] = cols
    return blocks, fam_cols


def run_ablation(
    X_tr: pd.DataFrame,
    y: np.ndarray,
    families: dict[str, pd.DataFrame],
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING,
    log: Callable[[str], None] = print,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Validate preprocessing, weighting, family additions, LOFO and feature pruning on CV."""
    done: dict[str, Any] = {}
    if checkpoint is not None and checkpoint.exists():
        done = json.loads(checkpoint.read_text(encoding="utf-8"))

    # 1. Check native NaN encoding vs median-imputed preprocessor, and unweighted vs weighted.
    pre = F.build_preprocessor(X_tr)
    X_med = pre.fit_transform(X_tr).astype(np.float32)
    del pre
    blocks, _ = make_full_blocks(X_tr, families)
    app_names, X_nat = blocks["app_native"]

    def run_check(label: str, X_arr: np.ndarray, weighted: bool) -> dict[str, Any]:
        if label in done:
            log(f"[{label}] from checkpoint: {done[label]['cv_roc_auc_mean']:.4f}")
            return dict(done[label])
        params = lgb_train_params(BASE_LGB_CFG, y, weighted=weighted)
        r = A.cv_arm(X_arr, y, params, n_splits, RANDOM_STATE, max_trees, stopping_rounds)
        out = {
            "arm": label,
            "n_features": int(X_arr.shape[1]),
            "cv_roc_auc_mean": r["cv_roc_auc_mean"],
            "cv_roc_auc_sd": r["cv_roc_auc_sd"],
            "fold_roc_auc": r["fold_roc_auc"],
            "best_iteration": r["best_iteration"],
            "fit_seconds": r["fit_seconds"],
        }
        log(f"[{label}] {out['n_features']} cols, cv auc {out['cv_roc_auc_mean']:.5f}")
        if checkpoint is not None:
            done[label] = dict(out)
            checkpoint.write_text(json.dumps(done, indent=2), encoding="utf-8")
        gc.collect()
        return out

    base_checks = {
        "app_median_weighted": run_check("app_median_weighted", X_med, weighted=True),
        "app_native_weighted": run_check("app_native_weighted", X_nat, weighted=True),
        "app_native_unweighted": run_check("app_native_unweighted", X_nat, weighted=False),
    }
    del X_med
    gc.collect()

    use_weighted = (
        base_checks["app_native_weighted"]["cv_roc_auc_mean"]
        > base_checks["app_native_unweighted"]["cv_roc_auc_mean"]
    )
    log(f"[ablation] selected weighting: weighted={use_weighted}")

    # 2. Cumulative family addition.
    fam_order = [f for f in FF.ALL_FAMILIES if f in blocks]
    cum_arms: list[dict[str, Any]] = []
    cur_list = ["app_native"]
    cum_arms.append(base_checks["app_native_weighted" if use_weighted else "app_native_unweighted"])
    for fam in fam_order:
        cur_list = [*cur_list, fam]
        _, X_c = A.assemble(blocks, cur_list)
        cum_arms.append(run_check(f"+ {fam}", X_c, weighted=use_weighted))
        del X_c
        gc.collect()

    # 3. Leave-one-family-out from the full set.
    full_auc = cum_arms[-1]["cv_roc_auc_mean"]
    all_blocks = ["app_native", *fam_order]
    lofo: list[dict[str, Any]] = []
    for fam in fam_order:
        rest = [b for b in all_blocks if b != fam]
        _, X_r = A.assemble(blocks, rest)
        r = run_check(f"full minus {fam}", X_r, weighted=use_weighted)
        del X_r
        gc.collect()
        lofo.append(
            {
                "dropped": fam,
                **r,
                "change_vs_full": float(r["cv_roc_auc_mean"] - full_auc),
            }
        )

    # Keep only families whose removal hurts or does not improve CV ROC-AUC.
    dropped_fams = [row["dropped"] for row in lofo if row["change_vs_full"] > 0.0002]
    kept_fams = [f for f in fam_order if f not in dropped_fams]
    kept_blocks = ["app_native", *kept_fams]
    kept_names, X_kept = A.assemble(blocks, kept_blocks)

    # 4. Gain-based pruning check on the kept set.
    params = lgb_train_params(BASE_LGB_CFG, y, weighted=use_weighted)
    r_kept = A.cv_arm(X_kept, y, params, n_splits, RANDOM_STATE, max_trees, stopping_rounds)
    kept_auc = r_kept["cv_roc_auc_mean"]
    gain = r_kept["gain"]
    nonzero_mask = gain > 0
    zero_features = [n for n, k in zip(kept_names, nonzero_mask, strict=True) if not k]
    pruned_auc = kept_auc
    keep_pruning = False
    # If no tree split at all there is nothing left to keep, so pruning is skipped.
    if zero_features and nonzero_mask.any():
        X_nz = X_kept[:, nonzero_mask]
        r_nz = A.cv_arm(X_nz, y, params, n_splits, RANDOM_STATE, max_trees, stopping_rounds)
        pruned_auc = r_nz["cv_roc_auc_mean"]
        keep_pruning = pruned_auc >= kept_auc
        del X_nz
        gc.collect()
    final_features = (
        [n for n, k in zip(kept_names, nonzero_mask, strict=True) if k]
        if keep_pruning
        else kept_names
    )
    log(
        f"[ablation] kept families={kept_fams}, dropped={dropped_fams}, "
        f"zero_gain={len(zero_features)}, keep_pruning={keep_pruning} "
        f"(kept={kept_auc:.5f}, pruned={pruned_auc:.5f}), final={len(final_features)} cols"
    )
    return {
        "n_rows": int(len(y)),
        "n_splits": n_splits,
        "seed": RANDOM_STATE,
        "base_checks": base_checks,
        "weighted": use_weighted,
        "cumulative_arms": cum_arms,
        "leave_one_family_out": lofo,
        "kept_families": kept_fams,
        "dropped_families": dropped_fams,
        "pruning": {
            "n_before": len(kept_names),
            "n_zero_gain": len(zero_features),
            "cv_roc_auc_before": kept_auc,
            "cv_roc_auc_after": pruned_auc,
            "kept": keep_pruning,
        },
        "selected_features": final_features,
        "n_selected_features": len(final_features),
        "selected_cv_roc_auc_mean": pruned_auc if keep_pruning else kept_auc,
        "feature_hash": T.feature_hash(final_features),
    }


def xgb_cv(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
    weighted: bool = False,
    seed: int = RANDOM_STATE,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """5-fold CV of XGBoost hist on the exact same stratified folds."""
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    spw = float((y == 0).sum() / (y == 1).sum()) if weighted else 1.0
    params = {
        **cfg,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "scale_pos_weight": spw,
        "nthread": THREADS,
        "seed": seed,
        "verbosity": 0,
    }
    oof = np.zeros(len(y), dtype=np.float32)
    fold_of = np.zeros(len(y), dtype=np.int8)
    aucs, iters, seconds = [], [], []
    for k, (tr, va) in enumerate(folds.split(X, y)):
        t0 = time.time()
        dtr = xgb.DMatrix(X[tr], label=y[tr])
        dva = xgb.DMatrix(X[va], label=y[va])
        booster = xgb.train(
            params,
            dtr,
            num_boost_round=max_trees,
            evals=[(dva, "val")],
            early_stopping_rounds=stopping_rounds,
            verbose_eval=False,
        )
        best_it = int(booster.best_iteration) + 1
        p = np.asarray(booster.predict(dva, iteration_range=(0, best_it)))
        oof[va] = p
        fold_of[va] = k
        aucs.append(float(roc_auc_score(y[va], p)))
        iters.append(best_it)
        seconds.append(round(time.time() - t0, 1))
        log(f"[xgb fold {k}] auc {aucs[-1]:.5f} trees {best_it} in {seconds[-1]:.0f}s")
        del dtr, dva, booster
        gc.collect()
    return {
        "config": cfg,
        "oof": oof,
        "fold": fold_of,
        "fold_roc_auc": aucs,
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "roc_auc_oof": float(roc_auc_score(y, oof)),
        "best_iteration": iters,
        "n_estimators": int(np.median(iters)),
        "fold_seconds": seconds,
    }


def catboost_cv_full(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any] = CATBOOST_CFG,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """5-fold CV of CatBoost with rsm column subsampling on the exact same folds."""
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=np.float32)
    fold_of = np.zeros(len(y), dtype=np.int8)
    aucs, iters, seconds = [], [], []
    for k, (tr, va) in enumerate(folds.split(X, y)):
        t0 = time.time()
        clf = CatBoostClassifier(
            depth=int(cfg["depth"]),
            learning_rate=float(cfg["learning_rate"]),
            l2_leaf_reg=float(cfg["l2_leaf_reg"]),
            rsm=float(cfg["rsm"]),
            iterations=int(cfg["iterations"]),
            eval_metric="AUC",
            od_type="Iter",
            od_wait=int(cfg["od_wait"]),
            auto_class_weights=None,
            thread_count=THREADS,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
        clf.fit(Pool(X[tr], y[tr]), eval_set=Pool(X[va], y[va]), use_best_model=True)
        p = np.asarray(clf.predict_proba(X[va])[:, 1])
        oof[va] = p
        fold_of[va] = k
        aucs.append(float(roc_auc_score(y[va], p)))
        iters.append(int(clf.get_best_iteration()))
        seconds.append(round(time.time() - t0, 1))
        log(f"[catboost fold {k}] auc {aucs[-1]:.5f} trees {iters[-1]} in {seconds[-1]:.0f}s")
        del clf
        gc.collect()
    return {
        "config": cfg,
        "oof": oof,
        "fold": fold_of,
        "fold_roc_auc": aucs,
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "roc_auc_oof": float(roc_auc_score(y, oof)),
        "best_iteration": iters,
        "n_estimators": int(np.median(iters)),
        "fold_seconds": seconds,
    }


def blend_rank_multi(oofs: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Rank-average blend across any dict of model arrays with weights summing to 1."""
    out = np.zeros(len(next(iter(oofs.values()))), dtype=np.float64)
    for k, w in weights.items():
        if w > 0:
            out += w * T.rank01(oofs[k])
    return out


def blend_ecdf_multi(
    scores: dict[str, np.ndarray],
    refs: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Apply rank-average blend on new scores using train OOF ECDFs as reference."""
    out = np.zeros(len(next(iter(scores.values()))), dtype=np.float64)
    for k, w in weights.items():
        if w > 0:
            out += w * FV.ecdf(refs[k])(scores[k])
    return out


def search_blend_weights(
    y: np.ndarray,
    oofs: dict[str, np.ndarray],
    fold: np.ndarray,
    step: float = WEIGHT_STEP,
) -> dict[str, Any]:
    """Grid search simplex weights (step `step`) to maximise pooled OOF ROC-AUC."""
    names = list(oofs)
    ranks = {k: T.rank01(v) for k, v in oofs.items()}
    steps = int(round(1.0 / step))

    def gen_simplex(k: int, rem: int) -> list[tuple[int, ...]]:
        if k == 1:
            return [(rem,)]
        out: list[tuple[int, ...]] = []
        for x in range(rem + 1):
            for tail in gen_simplex(k - 1, rem - x):
                out.append((x, *tail))
        return out

    best_auc = -1.0
    best_w: dict[str, float] = {}
    for ints in gen_simplex(len(names), steps):
        w = {n: round(i * step, 4) for n, i in zip(names, ints, strict=True)}
        s = np.zeros(len(y), dtype=np.float64)
        for n, wt in w.items():
            if wt > 0:
                s += wt * ranks[n]
        auc = float(roc_auc_score(y, s))
        if auc > best_auc:
            best_auc = auc
            best_w = w
    best_score = blend_rank_multi(oofs, best_w)
    aucs = T.fold_aucs(y, best_score, fold)
    return {
        "weights": best_w,
        "roc_auc_oof": best_auc,
        "fold_roc_auc": aucs,
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "oof": best_score.astype(np.float32),
    }


def tune_models(
    X: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    names: list[str],
    weighted: bool,
    out_dir: Path,
    lgb_configs: list[dict[str, Any]] | None = None,
    xgb_configs: list[dict[str, Any]] | None = None,
    cb_cfg: dict[str, Any] | None = None,
    seeds: tuple[int, ...] = SEEDS,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Tune LightGBM, LightGBM extra_trees, XGBoost, CatBoost and the rank-average blend."""
    t0 = time.time()
    ckpt_path = out_dir / "full_tune_checkpoint.json"
    ckpt: dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    )

    def save_ckpt() -> None:
        ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")

    # 1. LightGBM search
    cfgs = lgb_configs or LGB_SEARCH_CONFIGS
    search_rows: list[dict[str, Any]] = ckpt.get("lgb_search", [])
    for i, cfg in enumerate(cfgs):
        if i < len(search_rows):
            log(f"[lgb search {i + 1}/{len(cfgs)}] from checkpoint")
            continue
        params = lgb_train_params(cfg, y, weighted=weighted, seed=RANDOM_STATE)
        r = A.cv_arm(X, y, params, n_splits, RANDOM_STATE, max_trees, stopping_rounds)
        row = {
            "config": cfg,
            "cv_roc_auc_mean": r["cv_roc_auc_mean"],
            "cv_roc_auc_sd": r["cv_roc_auc_sd"],
            "fold_roc_auc": r["fold_roc_auc"],
            "best_iteration": r["best_iteration"],
            "fit_seconds": r["fit_seconds"],
        }
        search_rows.append(row)
        ckpt["lgb_search"] = search_rows
        save_ckpt()
        log(f"[lgb search {i + 1}/{len(cfgs)}] cv auc {row['cv_roc_auc_mean']:.5f} {cfg}")
        gc.collect()
    best_lgb_row = max(search_rows, key=lambda r: r["cv_roc_auc_mean"])
    best_lgb_cfg = best_lgb_row["config"]
    log(f"[lgb best] cv auc {best_lgb_row['cv_roc_auc_mean']:.5f} {best_lgb_cfg}")

    # 2. Best LightGBM multi-seed OOF
    lgb_oof_path = out_dir / OOF_FILES["lgbm"]
    if "lgbm" in ckpt and lgb_oof_path.exists():
        lg_meta = ckpt["lgbm"]
        lg_df = V.read_table(lgb_oof_path)
        lg_oof = lg_df["oof"].to_numpy()
        fold = lg_df["fold"].to_numpy()
        log(f"[lgbm seeds] from checkpoint: {lg_meta['cv_roc_auc_mean']:.5f}")
    else:
        oofs_s, iters_s, per_seed = [], [], []
        fold = np.zeros(len(y), dtype=np.int8)
        for s in seeds:
            params = lgb_train_params(best_lgb_cfg, y, weighted=weighted, seed=s)
            r = A.cv_arm(X, y, params, n_splits, RANDOM_STATE, max_trees, stopping_rounds)
            oofs_s.append(r["oof"])
            iters_s.append(r["best_iteration"])
            fold = r["fold"]
            per_seed.append({"seed": s, "cv_roc_auc_mean": r["cv_roc_auc_mean"]})
            log(f"[lgbm seed {s}] cv auc {r['cv_roc_auc_mean']:.5f}")
            gc.collect()
        lg_oof = np.mean(oofs_s, axis=0).astype(np.float32)
        aucs = T.fold_aucs(y, lg_oof, fold)
        lg_meta = {
            "config": best_lgb_cfg,
            "seeds": list(seeds),
            "per_seed": per_seed,
            "fold_roc_auc": aucs,
            "cv_roc_auc_mean": float(np.mean(aucs)),
            "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
            "roc_auc_oof": float(roc_auc_score(y, lg_oof)),
            "best_iteration_by_seed": iters_s,
            "n_estimators": int(np.median(np.concatenate(iters_s))),
        }
        T.save_oof(ids, y, fold, lg_oof, lgb_oof_path)
        ckpt["lgbm"] = lg_meta
        save_ckpt()

    # 3. LightGBM extra_trees
    et_oof_path = out_dir / OOF_FILES["lgbm_et"]
    if "lgbm_et" in ckpt and et_oof_path.exists():
        et_meta = ckpt["lgbm_et"]
        et_oof = V.read_table(et_oof_path)["oof"].to_numpy()
        log(f"[lgbm_et] from checkpoint: {et_meta['cv_roc_auc_mean']:.5f}")
    else:
        r_et = A.cv_arm(
            X,
            y,
            lgb_train_params(LGB_ET_CFG, y, weighted=weighted, seed=RANDOM_STATE),
            n_splits,
            RANDOM_STATE,
            max_trees,
            stopping_rounds,
        )
        et_oof = r_et["oof"]
        et_meta = {
            "config": LGB_ET_CFG,
            "seed": RANDOM_STATE,
            "fold_roc_auc": r_et["fold_roc_auc"],
            "cv_roc_auc_mean": r_et["cv_roc_auc_mean"],
            "cv_roc_auc_sd": r_et["cv_roc_auc_sd"],
            "roc_auc_oof": r_et["roc_auc_oof"],
            "best_iteration": r_et["best_iteration"],
            "n_estimators": int(np.median(r_et["best_iteration"])),
        }
        T.save_oof(ids, y, fold, et_oof, et_oof_path)
        ckpt["lgbm_et"] = et_meta
        save_ckpt()
        log(f"[lgbm_et] cv auc {et_meta['cv_roc_auc_mean']:.5f}")
        gc.collect()

    # 4. XGBoost search + best OOF
    xgb_oof_path = out_dir / OOF_FILES["xgboost"]
    if "xgboost" in ckpt and xgb_oof_path.exists():
        xgb_meta = ckpt["xgboost"]
        xgb_search = ckpt["xgb_search"]
        xgb_oof = V.read_table(xgb_oof_path)["oof"].to_numpy()
        log(f"[xgboost] from checkpoint: {xgb_meta['cv_roc_auc_mean']:.5f}")
    else:
        xcfgs = xgb_configs or XGB_SEARCH_CONFIGS
        xgb_search = []
        best_x: dict[str, Any] | None = None
        for i, xcfg in enumerate(xcfgs):
            rx = xgb_cv(
                X, y, xcfg, weighted=weighted, seed=RANDOM_STATE, n_splits=n_splits,
                max_trees=max_trees, stopping_rounds=stopping_rounds, log=log,
            )  # fmt: skip
            xgb_search.append(T.summarise(rx))
            log(f"[xgb search {i + 1}/{len(xcfgs)}] cv auc {rx['cv_roc_auc_mean']:.5f}")
            if best_x is None or rx["cv_roc_auc_mean"] > best_x["cv_roc_auc_mean"]:
                best_x = rx
            gc.collect()
        assert best_x is not None
        xgb_oof = best_x["oof"]
        xgb_meta = {**T.summarise(best_x), "seed": RANDOM_STATE}
        T.save_oof(ids, y, fold, xgb_oof, xgb_oof_path)
        ckpt["xgb_search"] = xgb_search
        ckpt["xgboost"] = xgb_meta
        save_ckpt()

    # 5. CatBoost CV
    cb_oof_path = out_dir / OOF_FILES["catboost"]
    if "catboost" in ckpt and cb_oof_path.exists():
        cb_meta = ckpt["catboost"]
        cb_oof = V.read_table(cb_oof_path)["oof"].to_numpy()
        log(f"[catboost] from checkpoint: {cb_meta['cv_roc_auc_mean']:.5f}")
    else:
        rc = catboost_cv_full(
            X, y, cfg=cb_cfg or CATBOOST_CFG, n_splits=n_splits, seed=RANDOM_STATE, log=log
        )
        cb_oof = rc["oof"]
        cb_meta = {**T.summarise(rc), "seed": RANDOM_STATE}
        T.save_oof(ids, y, fold, cb_oof, cb_oof_path)
        ckpt["catboost"] = cb_meta
        save_ckpt()
        log(f"[catboost] cv auc {cb_meta['cv_roc_auc_mean']:.5f}")
        gc.collect()

    # 6. Rank-average blend weight search on OOF + calibrator selection on OOF
    oofs = {"lgbm": lg_oof, "lgbm_et": et_oof, "xgboost": xgb_oof, "catboost": cb_oof}
    bl = search_blend_weights(y, oofs, fold)
    cal = L.choose_calibrator(bl["oof"], y, fold)
    log(
        f"[blend] weights={bl['weights']} cv auc={bl['cv_roc_auc_mean']:.5f} "
        f"oof auc={bl['roc_auc_oof']:.5f} calibrator={cal['chosen']}"
    )

    cv_summary = {
        "lgbm": lg_meta,
        "lgbm_et": et_meta,
        "xgboost": xgb_meta,
        "catboost": cb_meta,
        "blend": {k: v for k, v in bl.items() if k != "oof"},
    }
    paired = {
        "blend_minus_lgbm": T.paired_diff(bl["fold_roc_auc"], lg_meta["fold_roc_auc"]),
        "blend_minus_xgboost": T.paired_diff(bl["fold_roc_auc"], xgb_meta["fold_roc_auc"]),
        "blend_minus_catboost": T.paired_diff(bl["fold_roc_auc"], cb_meta["fold_roc_auc"]),
    }
    return {
        "n_rows": int(len(y)),
        "n_features": len(names),
        "n_splits": n_splits,
        "weighted": weighted,
        "lgb_search": search_rows,
        "xgb_search": xgb_search,
        "cv": cv_summary,
        "paired": paired,
        "weights": bl["weights"],
        "calibrator": cal,
        "feature_hash": T.feature_hash(names),
        "runtime_seconds": round(time.time() - t0, 1),
    }


def build_protocol(
    ablation: dict[str, Any],
    tuning: dict[str, Any],
    out_dir: Path,
    v2_protocol: dict[str, Any] | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Assemble reports/full_protocol.json before any test row is scored."""
    cv = tuning["cv"]
    proto: dict[str, Any] = {
        "status": NOT_SCORED,
        "written_at_utc": timestamp or datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": T.code_version(),
        "selection_data": (
            f"5-fold CV on the train part only ({tuning['n_rows']:,} rows), folds from seed 42"
        ),
        "weighted": tuning["weighted"],
        "features": {
            "kept_families": ablation["kept_families"],
            "dropped_families": ablation["dropped_families"],
            "pruning_kept": ablation["pruning"]["kept"],
            "n_features": ablation["n_selected_features"],
            "selected_features": ablation["selected_features"],
            "sha256_of_ordered_names": ablation["feature_hash"],
        },
        "models": {
            "lgbm": {
                "config": cv["lgbm"]["config"],
                "seeds": cv["lgbm"]["seeds"],
                "n_estimators_for_refit": cv["lgbm"]["n_estimators"],
            },
            "lgbm_et": {
                "config": cv["lgbm_et"]["config"],
                "seed": cv["lgbm_et"]["seed"],
                "n_estimators_for_refit": cv["lgbm_et"]["n_estimators"],
            },
            "xgboost": {
                "config": cv["xgboost"]["config"],
                "seed": cv["xgboost"]["seed"],
                "n_estimators_for_refit": cv["xgboost"]["n_estimators"],
            },
            "catboost": {
                "config": cv["catboost"]["config"],
                "seed": cv["catboost"]["seed"],
                "n_estimators_for_refit": cv["catboost"]["n_estimators"],
            },
        },
        "blend": {
            "method": "rank average with train-OOF ECDF reference",
            "weights": tuning["weights"],
        },
        "calibration": {
            "fitted_on": "out-of-fold blend scores on the train part",
            **tuning["calibrator"],
        },
        "oof_files_sha256": {k: T.file_hash(out_dir / v) for k, v in OOF_FILES.items()},
        "cv_results": cv,
        "paired_fold_differences": tuning["paired"],
        "note": "The test part and the calibration part were not read to make this choice.",
    }
    if v2_protocol is not None:
        v2_folds = v2_protocol["cv_results"]["blend"]["fold_roc_auc"]
        proto["cv_vs_v2_blend"] = {
            "full_blend_cv_roc_auc_mean": cv["blend"]["cv_roc_auc_mean"],
            "v2_blend_cv_roc_auc_mean": v2_protocol["cv_results"]["blend"]["cv_roc_auc_mean"],
            "paired_fold_differences_full_minus_v2": T.paired_diff(
                cv["blend"]["fold_roc_auc"], v2_folds
            ),
        }
    return proto


def load_protocol(reports: Path, out_dir: Path) -> dict[str, Any]:
    """Read reports/full_protocol.json and verify lock integrity before test scoring."""
    path = reports / PROTOCOL_NAME
    if not path.exists():
        raise FullProtocolError(f"{path} is missing: run tune first")
    if (reports / FINAL_NAME).exists():
        raise FullProtocolError(f"{reports / FINAL_NAME} exists: the test part is scored once")
    p: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if p["status"] != NOT_SCORED:
        raise FullProtocolError(f"protocol status is {p['status']!r}")
    for key, fname in OOF_FILES.items():
        if T.file_hash(out_dir / fname) != p["oof_files_sha256"][key]:
            raise FullProtocolError(f"{fname} changed since the protocol was written")
    return p


def paired_full_bootstrap(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    pairs: tuple[tuple[str, str], ...],
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Bootstrap 95% CIs for ROC-AUC, Gini, KS, PR-AUC and paired ROC-AUC differences."""
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs: dict[str, list[float]] = {k: [] for k in scores}
    ginis: dict[str, list[float]] = {k: [] for k in scores}
    kss: dict[str, list[float]] = {k: [] for k in scores}
    diffs: dict[str, list[float]] = {f"{a} minus {b}": [] for a, b in pairs}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yi = y[i]
        if yi.min() == yi.max():
            continue
        va = {k: float(roc_auc_score(yi, s[i])) for k, s in scores.items()}
        for k, v in va.items():
            aucs[k].append(v)
            ginis[k].append(2.0 * v - 1.0)
            kss[k].append(ks_stat(yi, scores[k][i]))
        for a, b in pairs:
            diffs[f"{a} minus {b}"].append(va[a] - va[b])

    def ci(vals: list[float]) -> dict[str, float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"lo": float(lo), "hi": float(hi)}

    arms: dict[str, Any] = {}
    point_auc: dict[str, float] = {}
    for k, s in scores.items():
        auc = float(roc_auc_score(y, s))
        point_auc[k] = auc
        arms[k] = {
            "roc_auc": auc,
            "roc_auc_ci": ci(aucs[k]),
            "gini": 2.0 * auc - 1.0,
            "gini_ci": ci(ginis[k]),
            "ks": ks_stat(y, s),
            "ks_ci": ci(kss[k]),
            "pr_auc": float(average_precision_score(y, s)),
        }
    diff_out = {
        name: {
            "diff": point_auc[name.split(" minus ")[0]] - point_auc[name.split(" minus ")[1]],
            "ci": ci(d),
            "share_of_resamples_above_zero": float(np.mean(np.asarray(d) > 0)),
        }
        for name, d in diffs.items()
    }
    return {"arms": arms, "differences": diff_out}


def assign_full_families(names: list[str], family_columns: dict[str, list[str]]) -> list[str]:
    """Map each feature name to its source family."""
    owner = {c: fam for fam, cols in family_columns.items() for c in cols}
    return [owner.get(n, "application") for n in names]


def build_split_matrices(
    parts: tuple[Any, Any, Any],
    kept_families: list[str],
    selected_features: list[str],
    out_dir: Path,
) -> tuple[list[str], list[np.ndarray], dict[str, list[str]]]:
    """Construct aligned train/cal/test float32 matrices matching `selected_features`."""
    (X_tr, _), (X_cal, _), (X_te, _) = parts
    app_names, app_mats = FF.encode_application_native(X_tr, (X_cal, X_te))
    all_names = list(app_names)
    blocks: list[list[np.ndarray]] = [[m] for m in app_mats]
    fam_cols: dict[str, list[str]] = {}
    for fam in kept_families:
        table = FF.read_family(fam, out_dir)
        cols: list[str] = []
        for j, part in enumerate((X_tr, X_cal, X_te)):
            att = FF.attach(part[FF.ID_COL], table)
            cols = [str(c) for c in att.columns]
            blocks[j].append(att.to_numpy(dtype=np.float32))
        fam_cols[fam] = cols
        all_names.extend(cols)
        del table
        gc.collect()
    idx_map = {n: i for i, n in enumerate(all_names)}
    sel_idx = [idx_map[n] for n in selected_features]
    mats = [np.hstack(b)[:, sel_idx].astype(np.float32) for b in blocks]
    del blocks
    gc.collect()
    return selected_features, mats, fam_cols


def refit_and_score_models(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xcal: np.ndarray,
    Xte: np.ndarray,
    protocol: dict[str, Any],
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Refit locked models with positive blend weight on Xtr; return scores, gain and booster."""
    weights: dict[str, float] = protocol["blend"]["weights"]
    weighted = bool(protocol["weighted"])
    models_cfg = protocol["models"]
    cal_scores: dict[str, np.ndarray] = {}
    te_scores: dict[str, np.ndarray] = {}
    tr_scores: dict[str, np.ndarray] = {}
    gain = np.zeros(Xtr.shape[1], dtype=np.float64)
    primary_booster: lgb.Booster | None = None

    # Always refit lgbm (primary model for blend and TreeSHAP reason codes)
    lg_cfg = models_cfg["lgbm"]
    seeds = lg_cfg["seeds"]
    n_trees = int(lg_cfg["n_estimators_for_refit"])
    p_tr = np.zeros(len(Xtr), dtype=np.float64)
    p_cal = np.zeros(len(Xcal), dtype=np.float64)
    p_te = np.zeros(len(Xte), dtype=np.float64)
    for idx, s in enumerate(seeds):
        b = lgb.train(
            lgb_train_params(lg_cfg["config"], ytr, weighted=weighted, seed=int(s)),
            lgb.Dataset(Xtr, label=ytr),
            num_boost_round=n_trees,
        )
        p_tr += np.asarray(b.predict(Xtr)) / len(seeds)
        p_cal += np.asarray(b.predict(Xcal)) / len(seeds)
        p_te += np.asarray(b.predict(Xte)) / len(seeds)
        gain += b.feature_importance("gain") / len(seeds)
        if idx == 0:
            primary_booster = b
        else:
            del b
        gc.collect()
    tr_scores["lgbm"], cal_scores["lgbm"], te_scores["lgbm"] = p_tr, p_cal, p_te
    log("[refit] lgbm done")

    if weights.get("lgbm_et", 0.0) > 0:
        et_cfg = models_cfg["lgbm_et"]
        b_et = lgb.train(
            lgb_train_params(et_cfg["config"], ytr, weighted=weighted, seed=int(et_cfg["seed"])),
            lgb.Dataset(Xtr, label=ytr),
            num_boost_round=int(et_cfg["n_estimators_for_refit"]),
        )
        tr_scores["lgbm_et"] = np.asarray(b_et.predict(Xtr))
        cal_scores["lgbm_et"] = np.asarray(b_et.predict(Xcal))
        te_scores["lgbm_et"] = np.asarray(b_et.predict(Xte))
        del b_et
        gc.collect()
        log("[refit] lgbm_et done")

    if weights.get("xgboost", 0.0) > 0:
        xcfg = models_cfg["xgboost"]
        spw = float((ytr == 0).sum() / (ytr == 1).sum()) if weighted else 1.0
        xparams = {
            **xcfg["config"],
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "scale_pos_weight": spw,
            "nthread": THREADS,
            "seed": int(xcfg["seed"]),
            "verbosity": 0,
        }
        dtr = xgb.DMatrix(Xtr, label=ytr)
        bx = xgb.train(xparams, dtr, num_boost_round=int(xcfg["n_estimators_for_refit"]))
        tr_scores["xgboost"] = np.asarray(bx.predict(dtr))
        cal_scores["xgboost"] = np.asarray(bx.predict(xgb.DMatrix(Xcal)))
        te_scores["xgboost"] = np.asarray(bx.predict(xgb.DMatrix(Xte)))
        del dtr, bx
        gc.collect()
        log("[refit] xgboost done")

    if weights.get("catboost", 0.0) > 0:
        ccfg = models_cfg["catboost"]
        c = ccfg["config"]
        cb = CatBoostClassifier(
            depth=int(c["depth"]),
            learning_rate=float(c["learning_rate"]),
            l2_leaf_reg=float(c["l2_leaf_reg"]),
            rsm=float(c["rsm"]),
            iterations=int(ccfg["n_estimators_for_refit"]),
            auto_class_weights=None,
            thread_count=THREADS,
            random_seed=int(ccfg["seed"]),
            verbose=0,
            allow_writing_files=False,
        )
        cb.fit(Pool(Xtr, ytr))
        tr_scores["catboost"] = np.asarray(cb.predict_proba(Xtr)[:, 1])
        cal_scores["catboost"] = np.asarray(cb.predict_proba(Xcal)[:, 1])
        te_scores["catboost"] = np.asarray(cb.predict_proba(Xte)[:, 1])
        del cb
        gc.collect()
        log("[refit] catboost done")

    return {
        "train": tr_scores,
        "cal": cal_scores,
        "test": te_scores,
        "gain": gain,
        "primary_booster": primary_booster,
    }


def main_ablation(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = FF.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"[start ablation] free RAM {A.free_ram_mb()} MB", flush=True)
    X_tr, y_ser = A.load_train_part(data_dir)
    fams = {f: FF.read_family(f, out_dir) for f in FF.ALL_FAMILIES}
    res = run_ablation(
        X_tr,
        y_ser.to_numpy(),
        fams,
        log=lambda s: print(s, flush=True),
        checkpoint=out_dir / "full_ablation_checkpoint.json",
    )
    res["runtime_seconds"] = round(time.time() - t0, 1)
    reports.mkdir(exist_ok=True)
    (reports / ABLATION_NAME).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[saved] {reports / ABLATION_NAME}", flush=True)
    return res


def main_tune(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = FF.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
) -> dict[str, Any]:
    ablation = json.loads((reports / ABLATION_NAME).read_text(encoding="utf-8"))
    v2_proto_path = reports / T.PROTOCOL_NAME
    v2_proto = (
        json.loads(v2_proto_path.read_text(encoding="utf-8")) if v2_proto_path.exists() else None
    )
    print(f"[start tune] free RAM {A.free_ram_mb()} MB", flush=True)
    X_tr, y_ser = A.load_train_part(data_dir)
    kept = ablation["kept_families"]
    sel = ablation["selected_features"]
    fams = {f: FF.read_family(f, out_dir) for f in kept}
    blocks, _ = make_full_blocks(X_tr, fams)
    all_names, X_all = A.assemble(blocks, ["app_native", *kept])
    idx_map = {n: i for i, n in enumerate(all_names)}
    X = X_all[:, [idx_map[n] for n in sel]].astype(np.float32)
    ids = X_tr[FF.ID_COL].to_numpy()
    y = y_ser.to_numpy()
    del X_tr, fams, blocks, X_all
    gc.collect()

    res = tune_models(
        X, y, ids, sel, bool(ablation["weighted"]), out_dir,
        log=lambda s: print(s, flush=True),
    )  # fmt: skip
    reports.mkdir(exist_ok=True)
    (reports / TUNING_NAME).write_text(json.dumps(res, indent=2), encoding="utf-8")
    proto = build_protocol(ablation, res, out_dir, v2_protocol=v2_proto)
    (reports / PROTOCOL_NAME).write_text(json.dumps(proto, indent=2), encoding="utf-8")
    print(f"[saved] {reports / TUNING_NAME} and {reports / PROTOCOL_NAME}", flush=True)
    return proto


def main_score(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = FF.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    t0 = time.time()
    protocol = load_protocol(reports, out_dir)
    print(f"[start score] free RAM {A.free_ram_mb()} MB", flush=True)
    df = pd.read_csv(data_dir / "application_train.csv")
    parts = M.split(df)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = parts
    del df
    gc.collect()

    kept_fams = protocol["features"]["kept_families"]
    sel = protocol["features"]["selected_features"]
    names, [Xtr, Xcal, Xte], fam_cols = build_split_matrices(parts, kept_fams, sel, out_dir)
    if T.feature_hash(names) != protocol["features"]["sha256_of_ordered_names"]:
        raise FullProtocolError("feature list differs from protocol")

    ytr_arr = y_tr.to_numpy()
    yt = y_te.to_numpy()
    ead = X_te["AMT_CREDIT"].to_numpy(dtype=np.float64)

    v2_te = V.read_table(out_dir / "v2_scores_test.parquet")
    v2_cal = V.read_table(out_dir / "v2_scores_cal.parquet")
    if not (np.array_equal(v2_te[TARGET].to_numpy(), yt) and np.allclose(v2_te["AMT_CREDIT"], ead)):
        raise FullProtocolError("saved v2 blend scores are not on the same test split")
    v2_blend_te = v2_te["v2 blend"].to_numpy(dtype=np.float64)
    v2_blend_cal = v2_cal["v2 blend"].to_numpy(dtype=np.float64)

    fit = refit_and_score_models(
        Xtr, ytr_arr, Xcal, Xte, protocol, log=lambda s: print(s, flush=True)
    )
    oof_refs = {k: V.read_table(out_dir / f)["oof"].to_numpy() for k, f in OOF_FILES.items()}
    y_oof = V.read_table(out_dir / OOF_FILES["lgbm"])[TARGET].to_numpy()
    weights: dict[str, float] = protocol["blend"]["weights"]

    blend_oof = blend_ecdf_multi(oof_refs, oof_refs, weights)
    blend_tr = blend_ecdf_multi(fit["train"], oof_refs, weights)
    blend_cal = blend_ecdf_multi(fit["cal"], oof_refs, weights)
    blend_te = blend_ecdf_multi(fit["test"], oof_refs, weights)

    cal_name = protocol["calibration"]["chosen"]
    calibrator = CALIBRATORS[cal_name]().fit(blend_oof, y_oof)
    pd_oof = calibrator.predict(blend_oof)
    pd_tr = calibrator.predict(blend_tr)
    pd_cal = calibrator.predict(blend_cal)
    pd_te = calibrator.predict(blend_te)

    # Fit WoE scorecard on the exact same train split for benchmark comparison
    sc = WoEScorecard().fit(X_tr, y_tr)
    p_sc_te, p_sc_cal = sc.predict_pd(X_te), sc.predict_pd(X_cal)
    pts_tr, pts_te = sc.score(X_tr), sc.score(X_te)

    # Bootstrap evaluation on the test set
    score_map: dict[str, np.ndarray] = {
        "full_blend": blend_te,
        "full_blend_calibrated": pd_te,
        "v2_blend": v2_blend_te,
        "woe_scorecard": p_sc_te,
    }
    for mname, arr in fit["test"].items():
        score_map[f"full_{mname}"] = arr
    pairs: list[tuple[str, str]] = [
        ("full_blend", "v2_blend"),
        ("full_blend", "woe_scorecard"),
        ("full_blend", "full_lgbm"),
        ("full_lgbm", "v2_blend"),
    ]
    boot = paired_full_bootstrap(yt, score_map, tuple(pairs), n_boot=n_boot)

    # Operating point (20% decline cutoff from calibration split)
    thr_full = L.decline_cutoff(pd_cal)
    thr_v2 = float(np.quantile(v2_blend_cal, 1 - M.FLAG_RATE))
    dec_full = FV.decision_metrics(yt, pd_te, thr_full)
    dec_v2 = FV.decision_metrics(yt, v2_blend_te, thr_v2)
    dec_diff = FV.decision_bootstrap(
        yt, ead, (v2_blend_te, thr_v2), (pd_te, thr_full), n_boot=n_boot
    )
    el_full = expected_loss_table(yt, ead, pd_te, pd_te, thr_full)

    # Reason codes (TreeSHAP from primary LightGBM) for every declined test applicant
    declined = pd_te >= thr_full
    medians = np.nanmedian(Xtr, axis=0)
    reasons = L.reason_codes_for(
        fit["primary_booster"], Xte, X_te[FF.ID_COL].to_numpy(), pd_te, declined, names, medians
    )
    reasons.to_csv(reports / "reason_codes_full.csv", index=False)

    # Stability (PSI and CSI)
    gain = fit["gain"]
    stability = L.stability_summary(pd_oof, pd_tr, pd_te, Xtr, Xte, names, gain)
    families_assigned = assign_full_families(names, fam_cols)
    importance = FV.gain_by_family(names, gain, families_assigned)

    # Bank tables: cutoff table (5%..40%) and fairness / age adverse impact check
    gender = X_te["CODE_GENDER"].to_numpy()
    days_birth = X_te["DAYS_BIRTH"].to_numpy()
    models_bank = {
        "full_champion": (pd_te, pd_cal, pd_te),
        "scorecard": (p_sc_te, p_sc_cal, p_sc_te),
    }
    tables = BRUN.build_tables(yt, ead, gender, days_birth, models_bank)
    tables["cutoff"]["full_champion"].round(6).to_csv(
        reports / "cutoff_table_full.csv", index=False
    )
    BRUN.fairness_long(tables["fairness"]).round(4).to_csv(
        reports / "fairness_cutoff_full.csv", index=False
    )
    bands = BR.score_bands(pts_tr, ytr_arr, pts_te, yt)

    # Save cal and test scores for downstream checks without rescoring
    for split_name, ids_, y_, raw_b, p_ in (
        ("cal", X_cal[FF.ID_COL], y_cal.to_numpy(), blend_cal, pd_cal),
        ("test", X_te[FF.ID_COL], yt, blend_te, pd_te),
    ):
        frame = pd.DataFrame(
            {
                FF.ID_COL: ids_.to_numpy("int32"),
                TARGET: y_.astype("int8"),
                "full_blend_raw": raw_b.astype("float32"),
                "full_pd": p_.astype("float32"),
            }
        )
        if split_name == "test":
            frame["AMT_CREDIT"] = ead.astype("float32")
            frame["v2_blend"] = v2_blend_te.astype("float32")
            frame["CODE_GENDER"] = gender
            frame["DAYS_BIRTH"] = days_birth.astype("float32")
        V.write_table(frame, out_dir / f"full_scores_{split_name}.parquet")

    final = {
        "scored_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol_sha256": T.file_hash(reports / PROTOCOL_NAME),
        "test_rows": int(len(yt)),
        "default_rate_test": float(yt.mean()),
        "n_boot": n_boot,
        "bootstrap_seed": RANDOM_STATE,
        "n_features": len(names),
        "weights": weights,
        "arms": boot["arms"],
        "differences": boot["differences"],
        "calibration": {
            "method": cal_name,
            "brier": E.brier(yt, pd_te),
            "ece": E.ece(yt, pd_te),
            "mean_pd": float(np.mean(pd_te)),
            "observed_default_rate": float(yt.mean()),
        },
        "decision": {
            "operating_point": (
                f"decline the riskiest {M.FLAG_RATE:.0%}; cutoff from the calibration part"
            ),
            "full_champion": dec_full,
            "v2_blend": dec_v2,
            "full_minus_v2_paired_ci": dec_diff,
        },
        "expected_loss": el_full,
        "stability": stability,
        "importance": importance,
        "declined_with_reasons": int(len(reasons)),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (reports / FINAL_NAME).write_text(json.dumps(final, indent=2), encoding="utf-8")

    bank_out = {
        "roc_auc": {
            "full_champion": boot["arms"]["full_blend"]["roc_auc"],
            "v2_blend": boot["arms"]["v2_blend"]["roc_auc"],
            "scorecard": boot["arms"]["woe_scorecard"]["roc_auc"],
        },
        "gap_full_minus_scorecard": boot["differences"]["full_blend minus woe_scorecard"],
        "gap_full_minus_v2": boot["differences"]["full_blend minus v2_blend"],
        "scorecard_brier": E.brier(yt, p_sc_te),
        "scorecard_ece": E.ece(yt, p_sc_te),
        "scorecard_psi_train_vs_test": ST.score_psi(pts_tr, pts_te),
        "score_bands": BRUN.records(bands, 4),
        "cutoff": {k: BRUN.records(t, 4) for k, t in tables["cutoff"].items()},
        "fairness": {
            model: {dim: BRUN.records(t, 4) for dim, t in dims.items()}
            for model, dims in tables["fairness"].items()
        },
    }
    (reports / BANK_NAME).write_text(json.dumps(bank_out, indent=2), encoding="utf-8")
    print(f"[saved] {reports / FINAL_NAME} and {reports / BANK_NAME}", flush=True)
    return final


if __name__ == "__main__":  # pragma: no cover
    import sys

    {"ablation": main_ablation, "tune": main_tune, "score": main_score}[sys.argv[1]]()

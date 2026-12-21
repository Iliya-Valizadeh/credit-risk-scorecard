"""How much does the version 2 model add beyond the outside credit scores?

A post-hoc analysis. It does not change the chosen model and is not model selection.

Run:  python -m credit_risk_scorecard.beyond_outside_scores

Arms, all on the same 5 CV folds as the version 2 tuning (folds from seed 42), one
LightGBM seed (42) to save time:

  a  outside scores only: EXT_SOURCE_1/2/3 and the six APP_EXT_* features built from them.
     Run with colsample_bytree 1.0, because the tuned 0.1 would give each tree one of the
     nine columns. The tuned setting is also run and reported as "a, tuned settings".
  b  version 2 LightGBM without any EXT_SOURCE column and without the APP_EXT_* features.
  c  full version 2 LightGBM, recomputed here with the same code and seed.
  d  logistic regression on the mean of the available outside scores and a missing flag.

Then each arm is fitted on the full train part and the test part is scored once. The full
version 2 LightGBM test scores are the ones already in data/features/v2_scores_test.parquet
(three seeds averaged), so the paired bootstrap compares that model with the others.
"""

from __future__ import annotations

import gc
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ablation_v2 as A
from . import features_v2 as V
from . import final_v2 as FV
from . import model as M
from . import tune_v2 as T
from .config import DATA_DIR, RANDOM_STATE, TARGET
from .history_tuning import EARLY_STOPPING_ROUNDS

REPORT_NAME = "beyond_outside_scores.json"
EXT_RAW = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
FULL = "full v2 lightgbm"
ARMS = ("a", "a, tuned settings", "b", "d")
PAIRS = tuple((FULL, k) for k in ARMS)


def is_outside_score_feature(name: str) -> bool:
    """True for an EXT_SOURCE column or a feature built from the outside scores."""
    bare = name.split("__", 1)[-1]
    return bare.startswith("EXT_SOURCE") or bare.startswith("APP_EXT_")


def column_groups(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Column positions of the outside-score features and of everything else."""
    mask = np.array([is_outside_score_feature(n) for n in names])
    return np.flatnonzero(mask), np.flatnonzero(~mask)


def mean_and_flag(ext: np.ndarray, fill: float | None = None) -> tuple[np.ndarray, float]:
    """Mean of the scores present in each row, and a flag for any score missing.

    A row with no score at all gets `fill` (the train median when it is not given).
    Returns the two columns side by side, and the fill value used.
    """
    ext = np.asarray(ext, dtype=np.float64)
    present = ~np.isnan(ext)
    n = present.sum(axis=1)
    mean = np.where(n > 0, np.nansum(ext, axis=1) / np.maximum(n, 1), np.nan)
    if fill is None:
        fill = float(np.nanmedian(mean))
    mean = np.where(np.isnan(mean), fill, mean)
    flag = (n < ext.shape[1]).astype(np.float64)
    return np.column_stack([mean, flag]), fill


def logreg_cv(
    ext: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = RANDOM_STATE
) -> dict[str, Any]:
    """5-fold CV of the logistic regression, on the same folds as the LightGBM arms."""
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    aucs = []
    for tr, va in folds.split(ext, y):
        f_tr, fill = mean_and_flag(ext[tr])
        f_va, _ = mean_and_flag(ext[va], fill)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(f_tr, y[tr])
        aucs.append(float(roc_auc_score(y[va], clf.predict_proba(f_va)[:, 1])))
    return {
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "fold_roc_auc": aucs,
    }


def logreg_test(ext_tr: np.ndarray, y_tr: np.ndarray, ext_te: np.ndarray) -> np.ndarray:
    """Fit on the train part, score the test part."""
    f_tr, fill = mean_and_flag(ext_tr)
    f_te, _ = mean_and_flag(ext_te, fill)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(f_tr, y_tr)
    return np.asarray(clf.predict_proba(f_te)[:, 1])


def lgb_arm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    cfg: dict[str, Any],
    seed: int = RANDOM_STATE,
    max_trees: int = T.MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> tuple[dict[str, Any], np.ndarray]:
    """CV on the train part, then a refit with the median best iteration and one test score."""
    r = T.lgb_cv(X_tr, y_tr, cfg, seed, 5, max_trees, stopping_rounds)
    n_trees = int(np.median(r["best_iteration"]))
    booster = lgb.train(
        T.lgb_params(cfg, y_tr, seed), lgb.Dataset(X_tr, label=y_tr), num_boost_round=n_trees
    )
    p = np.asarray(booster.predict(X_te))
    cv = {k: r[k] for k in ("cv_roc_auc_mean", "cv_roc_auc_sd", "fold_roc_auc", "best_iteration")}
    return {**cv, "n_trees_refit": n_trees}, p


def analyse(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    names: list[str],
    ext_tr: np.ndarray,
    ext_te: np.ndarray,
    cfg: dict[str, Any],
    full_test_score: np.ndarray,
    n_boot: int = FV.N_BOOT,
    max_trees: int = T.MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    log: Any = print,
) -> dict[str, Any]:
    """All arms: CV on train, one test score each, paired bootstrap against the full model."""
    only, rest = column_groups(names)
    if len(only) == 0 or len(rest) == 0:
        raise ValueError("need both outside-score and other columns")
    cv: dict[str, Any] = {}
    test: dict[str, np.ndarray] = {}
    specs = {
        "a": (only, {**cfg, "colsample_bytree": 1.0}),
        "a, tuned settings": (only, cfg),
        "b": (rest, cfg),
        FULL: (np.arange(len(names)), cfg),
    }
    for arm, (cols, c) in specs.items():
        cv[arm], p = lgb_arm(
            X_tr[:, cols], y_tr, X_te[:, cols], c, RANDOM_STATE, max_trees, stopping_rounds
        )
        cv[arm]["n_features"] = int(len(cols))
        if arm != FULL:
            test[arm] = p
        log(f"[{arm}] cv roc-auc {cv[arm]['cv_roc_auc_mean']:.4f}")
        gc.collect()
    cv["d"] = logreg_cv(ext_tr, y_tr)
    test["d"] = logreg_test(ext_tr, y_tr, ext_te)
    log(f"[d] cv roc-auc {cv['d']['cv_roc_auc_mean']:.4f}")
    test[FULL] = np.asarray(full_test_score, dtype=np.float64)
    boot = FV.paired_auc_bootstrap(y_te, test, PAIRS, n_boot)
    return {"cv": cv, "test": boot, "n_outside_features": int(len(only)),
            "outside_features": [names[i] for i in only]}  # fmt: skip


def main(  # pragma: no cover
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    n_boot: int = FV.N_BOOT,
) -> dict[str, Any]:
    t0 = time.time()
    protocol = json.loads((reports / T.PROTOCOL_NAME).read_text(encoding="utf-8"))
    final = json.loads((reports / FV.FINAL_NAME).read_text(encoding="utf-8"))
    print(f"[start] free RAM {A.free_ram_mb()} MB", flush=True)
    df = pd.read_csv(data_dir / "application_train.csv")
    parts = M.split(df)
    del df
    (X_tr, y_tr), _, (X_te, y_te) = parts
    mats, cur_names = FV.history_matrices(parts, A.history_cache(data_dir, out_dir))
    fam_cols: dict[str, list[str]] = {}
    tr_blocks, te_blocks = [mats[0]], [mats[2]]
    for fam in V.FAMILIES:
        table = V.read_family(fam, out_dir)
        for blocks, part in ((tr_blocks, X_tr), (te_blocks, X_te)):
            att = V.attach(part[A.ID_COL], table)
            fam_cols[fam] = [str(c) for c in att.columns]
            blocks.append(att.to_numpy(dtype=np.float32))
    names = cur_names + [c for f in V.FAMILIES for c in fam_cols[f]]
    if T.feature_hash(names) != protocol["features"]["sha256_of_ordered_names"]:
        raise FV.ProtocolError("the feature list differs from the one in the protocol")
    Xtr, Xte = np.hstack(tr_blocks), np.hstack(te_blocks)
    del mats, tr_blocks, te_blocks
    gc.collect()
    scores = V.read_table(out_dir / "v2_scores_test.parquet")
    if not np.array_equal(scores[TARGET].to_numpy(), y_te.to_numpy()):
        raise FV.ProtocolError("stored test scores are in a different row order")
    res = analyse(
        Xtr, y_tr.to_numpy(), Xte, y_te.to_numpy(), names,
        X_tr[list(EXT_RAW)].to_numpy(dtype=np.float64),
        X_te[list(EXT_RAW)].to_numpy(dtype=np.float64),
        protocol["lightgbm"]["config"], scores["v2 lightgbm"].to_numpy(), n_boot,
        log=lambda s: print(s, flush=True),
    )  # fmt: skip
    stored = protocol["cv_results"]["lgbm_v2_tuned"]["seeds"][0]["cv_roc_auc_mean"]
    out = {
        "note": "Post-hoc analysis, not model selection. The chosen version 2 model is unchanged.",
        "written_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "cv_scheme": "5-fold CV on the train part, folds from seed 42, one LightGBM seed (42)",
        "full_model_cv_stored_seed_42": stored,
        "full_model_test_roc_auc_stored": final["arms"]["v2 lightgbm"]["roc_auc"],
        "full_test_scores": "v2_scores_test.parquet, three seeds averaged; arms a, b are one seed",
        **res,
        "runtime_seconds": round(time.time() - t0),
    }
    reports.mkdir(exist_ok=True)
    (reports / REPORT_NAME).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[saved] {reports / REPORT_NAME}", flush=True)
    return out


if __name__ == "__main__":  # pragma: no cover
    main()

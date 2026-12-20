"""Tune LightGBM on the train part only, with cross-validation. The test part is not read.

Run:  python -m credit_risk_scorecard.history_tuning     (about an hour on 8 cores)

Setup: the model with all three history groups. The train part (60% of the rows) is cut
into 5 stratified folds (seed from config.py). For each of N random configurations, a
model is fitted on 4 folds with early stopping on the fifth, and scored by ROC-AUC on
that fifth. The configuration with the best mean fold ROC-AUC wins. The untuned settings
(600 trees, no early stopping) get the same 5 folds, so the two are comparable.

The final model is refitted on the whole train part with the median of the best
iteration counts, then scored on the test part once, in history_check.py.

Two small leaks stay inside the train part, and neither touches the test part. The
imputer and scaler were fitted on the full train part, not per fold (they never see
TARGET). And early stopping looks at the same fold that is then scored, so the fold
AUCs run a little high. Both affect the tuned and untuned numbers alike.

Writes reports/history_tuning.json.
"""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import features as F
from . import history as H
from . import model as M
from .config import RANDOM_STATE

EARLY_STOPPING_ROUNDS = 100
MAX_TREES = 2000
UNTUNED_TREES = 600
TUNING_PATH_NAME = "history_tuning.json"


def sample_configs(n: int, seed: int = RANDOM_STATE) -> list[dict[str, Any]]:
    """Random search over the six settings. The rng is seeded, so the list is fixed."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(
            {
                "learning_rate": round(float(rng.uniform(0.02, 0.05)), 4),
                "num_leaves": int(rng.choice([15, 31, 63, 127])),
                "min_child_samples": int(rng.choice([20, 50, 100, 200])),
                "colsample_bytree": round(float(rng.uniform(0.5, 0.9)), 3),
                "subsample": round(float(rng.uniform(0.6, 1.0)), 3),
                "subsample_freq": 1,
                "reg_lambda": round(float(np.exp(rng.uniform(np.log(0.1), np.log(50)))), 3),
            }
        )
    return out


def cv_scores(
    X: Any,
    y: pd.Series,
    params: dict[str, Any],
    n_estimators: int,
    early_stopping: bool,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Fold ROC-AUCs and best iteration counts for one configuration."""
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    yv = y.to_numpy()
    aucs: list[float] = []
    iters: list[int] = []
    for tr, va in folds.split(X, yv):
        Xa, Xb = X[tr], X[va]
        ya, yb = y.iloc[tr], yv[va]
        neg, pos = (ya == 0).sum(), (ya == 1).sum()
        clf = lgb.LGBMClassifier(
            **{
                "learning_rate": 0.02,
                "num_leaves": 31,
                "colsample_bytree": 0.8,
                **params,
                "n_estimators": n_estimators,
                "metric": "auc",  # the default log loss is distorted by class weighting
                "scale_pos_weight": neg / pos,
                "random_state": seed,
                "n_jobs": -1,
                "verbose": -1,
            }
        )
        if early_stopping:
            clf.fit(
                Xa,
                ya,
                eval_X=Xb,
                eval_y=yb,
                callbacks=[
                    lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)
                ],
            )
            iters.append(int(clf.best_iteration_))
        else:
            clf.fit(Xa, ya)
            iters.append(n_estimators)
        aucs.append(float(roc_auc_score(yb, np.asarray(clf.predict_proba(Xb))[:, 1])))
        del Xa, Xb, clf
        gc.collect()
    return {
        "cv_auc_mean": float(np.mean(aucs)),
        "cv_auc_sd": float(np.std(aucs, ddof=1)),
        "fold_auc": aucs,
        "best_iteration": iters,
    }


def tune(
    X: Any,
    y: pd.Series,
    n_configs: int = 24,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
    log: Callable[[str], None] = print,
    max_trees: int = MAX_TREES,
) -> dict[str, Any]:
    """Run the search and return the table, the untuned CV score and the chosen settings."""
    untuned = cv_scores(X, y, {}, UNTUNED_TREES, False, n_splits, seed)
    log(f"[untuned] cv auc {untuned['cv_auc_mean']:.4f}")
    table = []
    for i, params in enumerate(sample_configs(n_configs, seed), 1):
        r = cv_scores(X, y, params, max_trees, True, n_splits, seed)
        table.append({"config": i, "params": params, **r})
        log(
            f"[{i}/{n_configs}] cv auc {r['cv_auc_mean']:.4f} "
            f"iters {int(np.median(r['best_iteration']))} {params}"
        )
    best = max(table, key=lambda t: t["cv_auc_mean"])
    final = {**best["params"], "n_estimators": int(np.median(best["best_iteration"]))}
    chosen = "tuned" if best["cv_auc_mean"] > untuned["cv_auc_mean"] else "untuned"
    return {
        "n_splits": n_splits,
        "seed": seed,
        "n_configs": n_configs,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "max_trees": max_trees,
        "untuned": untuned,
        "search": table,
        "best_config": best["config"],
        "tuned_params": final,
        "tuned_cv_auc_mean": best["cv_auc_mean"],
        "chosen_by_cv": chosen,
    }


def main(n_configs: int = 24, path: Path | None = None) -> None:
    df = M.load_frame()
    frame = H.add_history(df, [H.history_table(g) for g in H.GROUPS])
    (X_tr, y_tr), _, _ = M.split(frame)  # the calibration and test parts are dropped here
    del frame, df
    pre = F.build_preprocessor(X_tr)
    Xtr = pre.fit_transform(X_tr).astype(np.float32)
    del X_tr
    gc.collect()
    result = tune(Xtr, y_tr, n_configs)
    path = path or M.REPORTS_DIR / TUNING_PATH_NAME
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {path}; chosen by CV: {result['chosen_by_cv']}")


if __name__ == "__main__":
    main()

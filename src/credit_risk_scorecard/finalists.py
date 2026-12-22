"""Train the final models on any machine and save only their scores.

The same functions run on a laptop and on a rented or free cloud machine, so the choice
made in cross-validation and the final fit use the same code. The large training job
never receives an outcome from the calibration or test part. It gets their columns, and
gives back one score per person. Those scores are judged once, here, by
`full_history.main_score`.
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
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from . import features_full as FF
from . import full_history as H
from . import lean_v2 as L
from . import model as M
from . import tune_v2 as T
from .config import DATA_DIR
from .new_families import NEW_FAMILIES

Predict = Callable[[np.ndarray], np.ndarray]
MAX_TREES = {"lgbm": 6000, "lgbm_et": 9000, "xgboost": 9000, "catboost": 9000}
WAIT = 100
SCORES_NAME = "full_refit_scores.npz"
BOOSTER_NAME = "full_primary_booster.txt"


def fit_one(
    kind: str,
    cfg: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    valid: tuple[np.ndarray, np.ndarray] | None = None,
    n_trees: int | None = None,
    device: str = "cpu",
) -> tuple[Predict, int, Any]:
    """Fit one model. With `valid` it stops early, otherwise it grows exactly `n_trees`.

    Returns a function that gives log odds, the number of trees, and the model itself.
    """
    limit = MAX_TREES[kind] if n_trees is None else int(n_trees)
    if kind in ("lgbm", "lgbm_et"):
        params = H.lgb_train_params(cfg, y, weighted=False, seed=seed)
        data = lgb.Dataset(X, y, params=params)
        sets: list[lgb.Dataset] = []
        calls: list[Callable[..., Any]] = []
        if valid is not None:
            sets = [lgb.Dataset(valid[0], valid[1], reference=data)]
            calls = [lgb.early_stopping(WAIT, first_metric_only=True, verbose=False)]
        booster = lgb.train(params, data, limit, valid_sets=sets, callbacks=calls)
        best = booster.best_iteration if valid is not None else limit
        return (
            lambda Z: np.asarray(booster.predict(Z, num_iteration=best, raw_score=True)),
            int(best),
            booster,
        )
    if kind == "xgboost":
        params = {
            **cfg,
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "max_bin": 255,
            "device": device,
            "seed": seed,
        }
        dtr = xgb.QuantileDMatrix(X, y, max_bin=255)
        if valid is None:
            bx = xgb.train(params, dtr, limit)
            best = limit
        else:
            dva = xgb.QuantileDMatrix(valid[0], valid[1], ref=dtr, max_bin=255)
            bx = xgb.train(
                params, dtr, limit, evals=[(dva, "v")], early_stopping_rounds=WAIT,
                verbose_eval=False,
            )  # fmt: skip
            best = bx.best_iteration + 1
        return (
            lambda Z: np.asarray(
                bx.predict(xgb.DMatrix(Z), iteration_range=(0, best), output_margin=True)
            ),
            int(best),
            bx,
        )
    if kind == "catboost":
        gpu = {"task_type": "GPU", "devices": "0"} if device == "cuda" else {"thread_count": 4}
        clf = CatBoostClassifier(
            loss_function="Logloss", eval_metric="AUC", border_count=128, iterations=limit,
            random_seed=seed, verbose=False, allow_writing_files=False, **gpu, **cfg,
        )  # fmt: skip
        if valid is None:
            clf.fit(X, y)
            best = limit
        else:
            clf.set_params(od_type="Iter", od_wait=150, metric_period=10)
            clf.fit(X, y, eval_set=valid)
            best = int(clf.get_best_iteration()) + 1
        return (
            lambda Z: np.asarray(clf.predict(Z, prediction_type="RawFormulaVal")),
            best,
            clf,
        )
    raise ValueError(f"unknown model {kind!r}")


def cross_validate(
    kind: str,
    cfg: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    seeds: tuple[int, ...],
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Out-of-fold log odds, averaged over the seeds, with the usual summary numbers."""
    oof = np.zeros(len(y))
    trees: list[int] = []
    for k in np.unique(fold):
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        for s in seeds:
            predict, best, model = fit_one(
                kind, cfg, X[tr], y[tr], s, valid=(X[va], y[va]), device=device
            )
            oof[va] += predict(X[va]) / len(seeds)
            trees.append(best)
            del predict, model
            gc.collect()
        log(f"{kind} fold {k}: {roc_auc_score(y[va], oof[va]):.5f} trees {trees[-len(seeds) :]}")
    return summary(kind, cfg, y, oof, fold, seeds, trees)


def summary(
    kind: str,
    cfg: dict[str, Any],
    y: np.ndarray,
    oof: np.ndarray,
    fold: np.ndarray,
    seeds: tuple[int, ...],
    trees: list[int],
) -> dict[str, Any]:
    aucs = [float(roc_auc_score(y[fold == k], oof[fold == k])) for k in np.unique(fold)]
    return {
        "kind": kind,
        "config": cfg,
        "seeds": list(seeds),
        "fold_roc_auc": aucs,
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "best_iteration": trees,
        "n_estimators": int(np.median(trees)),
        "oof": oof.astype(np.float32),
    }


def refit(
    kind: str,
    cfg: dict[str, Any],
    n_trees: int,
    seeds: tuple[int, ...],
    X: np.ndarray,
    y: np.ndarray,
    others: tuple[np.ndarray, ...],
    device: str = "cpu",
) -> tuple[list[np.ndarray], np.ndarray | None, Any]:
    """Fit on the whole train part. Returns scores for the train part and for each other
    matrix, the gain per column for LightGBM, and the first model."""
    sets = (X, *others)
    out = [np.zeros(len(Z)) for Z in sets]
    gain = np.zeros(X.shape[1]) if kind == "lgbm" else None
    first = None
    for s in seeds:
        predict, _, model = fit_one(kind, cfg, X, y, s, n_trees=n_trees, device=device)
        for j, Z in enumerate(sets):
            out[j] += predict(Z) / len(seeds)
        if gain is not None:
            gain += model.feature_importance("gain") / len(seeds)
        first = model if first is None else first
        gc.collect()
    return [o.astype(np.float32) for o in out], gain, first


def lock(
    results: dict[str, dict[str, Any]],
    ablation: dict[str, Any],
    y: np.ndarray,
    ids: np.ndarray,
    fold: np.ndarray,
    out_dir: Path,
    reports: Path,
    v2_protocol: dict[str, Any] | None = None,
    step: float = 0.1,
) -> dict[str, Any]:
    """Fix the blend, the calibrator and every setting in writing, before any test score.

    A blend of all models has to beat the best single model on average. If it does not,
    the single model is locked.
    """
    if (reports / H.FINAL_NAME).exists():
        raise H.FullProtocolError("the test part is already scored, so nothing can be locked")
    for kind, r in results.items():
        T.save_oof(ids, y, fold, r["oof"], out_dir / H.OOF_FILES[kind])
    oofs = {k: r["oof"].astype(np.float64) for k, r in results.items()}
    blend = H.search_blend_weights(y, oofs, fold, step=step)
    best = max(results, key=lambda k: results[k]["cv_roc_auc_mean"])
    if blend["cv_roc_auc_mean"] <= results[best]["cv_roc_auc_mean"]:
        blend = H.search_blend_weights(y, {best: oofs[best]}, fold, step=1.0)
        blend["weights"] = {k: float(k == best) for k in results}
    cv = {k: {n: v for n, v in r.items() if n != "oof"} for k, r in results.items()}
    cv["blend"] = {k: v for k, v in blend.items() if k != "oof"}
    tuning = {
        "n_rows": int(len(y)),
        "n_features": ablation["n_selected_features"],
        "weighted": False,
        "cv": cv,
        "paired": {
            f"blend_minus_{k}": T.paired_diff(blend["fold_roc_auc"], r["fold_roc_auc"])
            for k, r in results.items()
        },
        "weights": blend["weights"],
        "calibrator": L.choose_calibrator(blend["oof"].astype(np.float64), y, fold),
        "feature_hash": ablation["feature_hash"],
    }
    protocol = H.build_protocol(ablation, tuning, out_dir, v2_protocol=v2_protocol)
    protocol["trained_with"] = "finalists"
    reports.mkdir(exist_ok=True)
    for name, body in (
        (H.ABLATION_NAME, ablation),
        (H.TUNING_NAME, tuning),
        (H.PROTOCOL_NAME, protocol),
    ):
        (reports / name).write_text(json.dumps(body, indent=2), encoding="utf-8")
    return protocol


def save_matrices(path: Path, data_dir: Path = DATA_DIR, out_dir: Path = FF.FEATURES_DIR) -> int:
    """Write every column for all three parts, with the outcomes of the train part only."""
    parts = M.split(pd.read_csv(data_dir / "application_train.csv"))
    families = [*FF.ALL_FAMILIES, *NEW_FAMILIES]
    names, mats, columns = H.build_split_matrices(parts, families, None, out_dir)
    ids = [p[0][FF.ID_COL].to_numpy() for p in parts]
    np.savez(
        path,
        X_train=mats[0], X_cal=mats[1], X_test=mats[2], y_train=parts[0][1].to_numpy(),
        id_train=ids[0], id_cal=ids[1], id_test=ids[2],
    )  # fmt: skip
    text = json.dumps({"names": names, "families": columns})
    path.with_suffix(".json").write_text(text, encoding="utf-8")
    return len(names)


def load_refit(
    out_dir: Path, X_test: np.ndarray, ids: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> dict[str, Any]:
    """Read the scores made elsewhere and prove that they belong to this data.

    The people must be the same, in the same order, and the saved LightGBM model must give
    the same scores here as it did there.
    """
    z = np.load(out_dir / SCORES_NAME)
    for part, mine in zip(("train", "cal", "test"), ids, strict=True):
        if not np.array_equal(z[f"id_{part}"], mine):
            raise H.FullProtocolError(f"saved scores are for other people in the {part} part")
    booster = lgb.Booster(model_file=str(out_dir / BOOSTER_NAME))
    n = min(2000, len(X_test))
    here = np.asarray(booster.predict(X_test[:n], raw_score=True))
    gap = float(np.max(np.abs(here - z["check_test"][:n])))
    if gap > 1e-4:
        raise H.FullProtocolError(f"the saved model scores differently here, by up to {gap:.5f}")
    kinds = sorted(k.removeprefix("test_") for k in z.files if k.startswith("test_"))
    scores = {p: {k: z[f"{p}_{k}"].astype(np.float64) for k in kinds} for p in ("train", "cal")}
    test = {k: z[f"test_{k}"].astype(np.float64) for k in kinds}
    return {**scores, "test": test, "gain": z["gain"], "primary_booster": booster}

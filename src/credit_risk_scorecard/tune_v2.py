"""Phase B, steps 1 to 3: choose the version 2 model with cross-validation only.

Run:  python -m credit_risk_scorecard.tune_v2

The test part and the calibration part are never read. Every number here comes from the
same 5 stratified folds of the train part that history_tuning.py and ablation_v2.py use.

  1. LightGBM: a random search of 16 settings on the full version 2 feature set, early
     stopping on the fold's ROC-AUC. The best setting is refitted with 3 seeds and the
     out-of-fold predictions are averaged over the seeds.
  2. CatBoost: depth 6, learning rate 0.05, up to 3,000 trees, early stopping on the
     fold's ROC-AUC. If the first fold takes more than 15 minutes the learning rate is
     raised to 0.08 for every fold, and the report says so.
  3. Blend: rank-average the two sets of out-of-fold predictions and pick the weight on
     LightGBM (0.00 to 1.00 in steps of 0.05) with the highest out-of-fold ROC-AUC.

It then writes reports/v2_protocol.json, which fixes the choice before the test part is
scored (final_v2.py checks that file first). Also writes reports/v2_tuning.json and
three parquet files of out-of-fold predictions under data/features/.
"""

from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import ablation_v2 as A
from . import features_v2 as V
from . import model as M
from .config import DATA_DIR, RANDOM_STATE
from .history_tuning import EARLY_STOPPING_ROUNDS

THREADS = 4
MAX_TREES = 5000
SEEDS = (42, 43, 44)
N_CONFIGS = 16
GRID: dict[str, list[float | int]] = {
    "num_leaves": [15, 31, 47, 63],
    "min_child_samples": [50, 100, 200, 400],
    "colsample_bytree": [0.1, 0.2, 0.3, 0.5],
    "subsample": [0.7, 0.85, 1.0],
    "reg_lambda": [0, 1, 5, 20],
    "reg_alpha": [0, 0.5, 1],
}
CATBOOST = {"depth": 6, "learning_rate": 0.05, "iterations": 3000, "od_wait": 100}
CATBOOST_FAST_LR = 0.08
CATBOOST_FIRST_FOLD_LIMIT = 900.0  # seconds
WEIGHT_STEP = 0.05
PROTOCOL_NAME = "v2_protocol.json"
TUNING_NAME = "v2_tuning.json"
OOF_FILES = {
    "current": "oof_current.parquet",
    "lgbm": "oof_lgbm_v2_tuned.parquet",
    "catboost": "oof_catboost_v2.parquet",
}
NOT_SCORED = "test set not yet scored"


def sample_configs(n: int = N_CONFIGS, seed: int = RANDOM_STATE) -> list[dict[str, Any]]:
    """n different settings drawn from GRID. The learning rate is fixed at 0.02.

    The rng is seeded, so the list is the same on every run.
    """
    rng = np.random.default_rng(seed)
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    while len(out) < n:
        cfg: dict[str, Any] = {"learning_rate": 0.02}
        for k, values in GRID.items():
            cfg[k] = values[int(rng.integers(len(values)))]
        cfg["subsample_freq"] = 1
        key = tuple(sorted(cfg.items()))
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out


def lgb_params(cfg: dict[str, Any], y: np.ndarray, seed: int) -> dict[str, Any]:
    """lgb.train parameters for one setting: class weighting as in the rest of the repo."""
    return {**A.lgb_params(cfg, y, seed), "num_threads": THREADS}


def lgb_cv(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
    seed: int = RANDOM_STATE,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> dict[str, Any]:
    """5-fold CV of one setting. The folds do not depend on `seed`, only the model does."""
    return A.cv_arm(
        X, y, lgb_params(cfg, y, seed), n_splits, RANDOM_STATE, max_trees, stopping_rounds
    )


def search(
    X: np.ndarray,
    y: np.ndarray,
    configs: list[dict[str, Any]],
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    log: Callable[[str], None] = print,
    checkpoint: Path | None = None,
) -> list[dict[str, Any]]:
    """Cross-validate every setting once (seed 42). Resumes from `checkpoint`."""
    done: list[dict[str, Any]] = []
    if checkpoint is not None and checkpoint.exists():
        done = json.loads(checkpoint.read_text(encoding="utf-8"))
    for i, cfg in enumerate(configs):
        if i < len(done):
            log(f"[search {i + 1}/{len(configs)}] from checkpoint")
            continue
        r = lgb_cv(X, y, cfg, RANDOM_STATE, n_splits, max_trees, stopping_rounds)
        row = {
            "config": cfg,
            "cv_roc_auc_mean": r["cv_roc_auc_mean"],
            "cv_roc_auc_sd": r["cv_roc_auc_sd"],
            "fold_roc_auc": r["fold_roc_auc"],
            "best_iteration": r["best_iteration"],
            "fit_seconds": r["fit_seconds"],
        }
        done.append(row)
        log(f"[search {i + 1}/{len(configs)}] cv roc-auc {row['cv_roc_auc_mean']:.4f} {cfg}")
        if checkpoint is not None:
            checkpoint.write_text(json.dumps(done), encoding="utf-8")
        gc.collect()
    return done


def best_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The row with the highest mean fold ROC-AUC (the first one if two tie)."""
    return max(rows, key=lambda r: r["cv_roc_auc_mean"])


def fold_aucs(y: np.ndarray, score: np.ndarray, fold: np.ndarray) -> list[float]:
    """ROC-AUC inside each fold of an out-of-fold prediction."""
    return [float(roc_auc_score(y[fold == k], score[fold == k])) for k in np.unique(fold)]


def lgb_seeds(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
    seeds: tuple[int, ...] = SEEDS,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Refit the chosen setting with each seed and average the out-of-fold predictions."""
    oofs, iters, per_seed = [], [], []
    fold = np.zeros(len(y), dtype=np.int8)
    for s in seeds:
        r = lgb_cv(X, y, cfg, s, n_splits, max_trees, stopping_rounds)
        oofs.append(r["oof"])
        iters.append(r["best_iteration"])
        fold = r["fold"]
        per_seed.append({"seed": s, "cv_roc_auc_mean": r["cv_roc_auc_mean"]})
        log(f"[seed {s}] cv roc-auc {r['cv_roc_auc_mean']:.4f}")
    oof = np.mean(oofs, axis=0).astype(np.float32)
    aucs = fold_aucs(y, oof, fold)
    return {
        "oof": oof,
        "fold": fold,
        "fold_roc_auc": aucs,
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "roc_auc_oof": float(roc_auc_score(y, oof)),
        "seeds": per_seed,
        "best_iteration_by_seed": iters,
        "n_estimators": int(np.median(np.concatenate(iters))),
    }


class _TimeLimit:
    """CatBoost callback that stops training once `seconds` have passed."""

    def __init__(self, seconds: float) -> None:
        self.t0 = time.time()
        self.seconds = seconds
        self.hit = False

    def after_iteration(self, info: Any) -> bool:
        if time.time() - self.t0 > self.seconds:
            self.hit = True
            return False
        return True


def catboost_cv(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int = int(CATBOOST["iterations"]),
    od_wait: int = int(CATBOOST["od_wait"]),
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
    first_fold_limit: float | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """5-fold CV of CatBoost on the same folds. No class weights.

    If `first_fold_limit` is set and fold 0 is still training after that many seconds,
    the run stops and returns {"aborted": True} so the caller can raise the learning rate.
    """
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=np.float32)
    fold = np.zeros(len(y), dtype=np.int8)
    aucs, iters, seconds = [], [], []
    for k, (tr, va) in enumerate(folds.split(X, y)):
        t0 = time.time()
        clf = CatBoostClassifier(
            depth=int(CATBOOST["depth"]),
            learning_rate=learning_rate,
            iterations=iterations,
            eval_metric="AUC",
            od_type="Iter",
            od_wait=od_wait,
            auto_class_weights=None,
            thread_count=THREADS,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
        limit = _TimeLimit(first_fold_limit) if (k == 0 and first_fold_limit is not None) else None
        clf.fit(
            Pool(X[tr], y[tr]),
            eval_set=Pool(X[va], y[va]),
            use_best_model=True,
            callbacks=[limit] if limit else None,
        )
        if limit is not None and limit.hit:
            log(
                f"[catboost] fold 0 passed {first_fold_limit:.0f}s at learning rate {learning_rate}"
            )
            return {"aborted": True}
        p = clf.predict_proba(X[va])[:, 1]
        oof[va] = p
        fold[va] = k
        aucs.append(float(roc_auc_score(y[va], p)))
        iters.append(int(clf.get_best_iteration()))
        seconds.append(round(time.time() - t0, 1))
        log(f"[catboost fold {k}] auc {aucs[-1]:.4f} trees {iters[-1]} in {seconds[-1]:.0f}s")
        del clf
        gc.collect()
    return {
        "aborted": False,
        "oof": oof,
        "fold": fold,
        "fold_roc_auc": aucs,
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "roc_auc_oof": float(roc_auc_score(y, oof)),
        "best_iteration": iters,
        "n_estimators": int(np.median(iters)),
        "fold_seconds": seconds,
        "learning_rate": learning_rate,
        "learning_rate_raised": False,
    }


def catboost_run(
    X: np.ndarray,
    y: np.ndarray,
    first_fold_limit: float = CATBOOST_FIRST_FOLD_LIMIT,
    log: Callable[[str], None] = print,
    **kw: Any,
) -> dict[str, Any]:
    """CatBoost at learning rate 0.05, or 0.08 if the first fold is too slow."""
    r = catboost_cv(
        X, y, float(CATBOOST["learning_rate"]), first_fold_limit=first_fold_limit, log=log, **kw
    )
    if r["aborted"]:
        r = catboost_cv(X, y, CATBOOST_FAST_LR, log=log, **kw)
        r["learning_rate_raised"] = True
    return r


def rank01(x: np.ndarray) -> np.ndarray:
    """Ranks scaled to (0, 1]. Ties get the average rank."""
    return np.asarray(rankdata(x) / len(x), dtype=np.float64)


def blend(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """w times the rank of `a` plus (1 - w) times the rank of `b`."""
    return w * rank01(a) + (1 - w) * rank01(b)


def choose_weight(
    y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    fold: np.ndarray,
    step: float = WEIGHT_STEP,
) -> dict[str, Any]:
    """The weight on `a` with the highest ROC-AUC on the pooled out-of-fold predictions."""
    weights = [round(float(w), 2) for w in np.arange(0.0, 1.0 + step / 2, step)]
    grid = []
    for w in weights:
        s = blend(a, b, w)
        aucs = fold_aucs(y, s, fold)
        grid.append(
            {
                "weight": w,
                "roc_auc_oof": float(roc_auc_score(y, s)),
                "cv_roc_auc_mean": float(np.mean(aucs)),
            }
        )
    best = max(grid, key=lambda g: g["roc_auc_oof"])
    return {"weight_lgbm": best["weight"], "grid": grid, **best}


def paired_diff(a: list[float], b: list[float]) -> dict[str, Any]:
    """Per-fold differences a minus b, with their mean and spread."""
    d = [float(x - y) for x, y in zip(a, b, strict=True)]
    return {
        "per_fold": d,
        "mean": float(np.mean(d)),
        "sd": float(np.std(d, ddof=1)),
        "n_folds_positive": int(sum(x > 0 for x in d)),
    }


def feature_hash(names: list[str]) -> str:
    """SHA-256 of the ordered feature names, so the feature list cannot change silently."""
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_version() -> str | None:
    """The git commit of the code that made the choice, or None outside a checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=20
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def summarise(r: dict[str, Any]) -> dict[str, Any]:
    """A fit result without its arrays."""
    return {k: v for k, v in r.items() if k not in ("oof", "fold")}


def save_oof(ids: np.ndarray, y: np.ndarray, fold: np.ndarray, oof: np.ndarray, path: Path) -> None:
    A._save_oof(ids, y, oof, fold, path)


def choose(
    X: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    names: list[str],
    current_X: np.ndarray,
    tuned_current: dict[str, Any],
    out_dir: Path,
    configs: list[dict[str, Any]] | None = None,
    seeds: tuple[int, ...] = SEEDS,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    cb_kwargs: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Steps 1 to 3 on arrays. Returns the tuning report and the protocol content."""
    t0 = time.time()
    rows = search(
        X, y, configs or sample_configs(), n_splits, max_trees,
        log=log, checkpoint=out_dir / "v2_search_checkpoint.json",
    )  # fmt: skip
    best = best_config(rows)
    log(f"[search] best cv roc-auc {best['cv_roc_auc_mean']:.4f} {best['config']}")

    cur = A.cv_arm(
        current_X, y, {**A.lgb_params(tuned_current, y), "num_threads": THREADS},
        n_splits, RANDOM_STATE, max_trees,
    )  # fmt: skip
    log(f"[current] cv roc-auc {cur['cv_roc_auc_mean']:.4f}")
    lg = lgb_seeds(X, y, best["config"], seeds, n_splits, max_trees, log=log)
    fold = lg["fold"]
    cb = catboost_run(X, y, n_splits=n_splits, log=log, **(cb_kwargs or {}))
    w = choose_weight(y, lg["oof"], cb["oof"], fold)
    bl = blend(lg["oof"], cb["oof"], w["weight_lgbm"])
    bl_aucs = fold_aucs(y, bl, fold)
    save_oof(ids, y, fold, cur["oof"], out_dir / OOF_FILES["current"])
    save_oof(ids, y, fold, lg["oof"], out_dir / OOF_FILES["lgbm"])
    save_oof(ids, y, fold, cb["oof"], out_dir / OOF_FILES["catboost"])

    cv = {
        "current": {
            "fold_roc_auc": cur["fold_roc_auc"],
            "cv_roc_auc_mean": cur["cv_roc_auc_mean"],
            "cv_roc_auc_sd": cur["cv_roc_auc_sd"],
            "best_iteration": cur["best_iteration"],
        },
        "lgbm_v2_tuned": summarise(lg),
        "catboost_v2": summarise(cb),
        "blend": {
            "weight_lgbm": w["weight_lgbm"],
            "fold_roc_auc": bl_aucs,
            "cv_roc_auc_mean": float(np.mean(bl_aucs)),
            "cv_roc_auc_sd": float(np.std(bl_aucs, ddof=1)),
            "roc_auc_oof": float(roc_auc_score(y, bl)),
        },
    }
    paired = {
        "blend_minus_current": paired_diff(bl_aucs, cur["fold_roc_auc"]),
        "lgbm_v2_minus_current": paired_diff(lg["fold_roc_auc"], cur["fold_roc_auc"]),
        "blend_minus_lgbm_v2": paired_diff(bl_aucs, lg["fold_roc_auc"]),
    }
    return {
        "tuning": {
            "n_rows": int(len(y)),
            "n_features": len(names),
            "n_splits": n_splits,
            "search": rows,
            "best_config": best["config"],
            "blend_grid": w["grid"],
            "runtime_seconds": round(time.time() - t0, 1),
        },
        "cv": cv,
        "paired": paired,
        "lgbm_config": best["config"],
        "lgbm_n_estimators": lg["n_estimators"],
        "catboost_n_estimators": cb["n_estimators"],
        "catboost_learning_rate": cb["learning_rate"],
        "catboost_learning_rate_raised": cb["learning_rate_raised"],
        "weight_lgbm": w["weight_lgbm"],
        "n_features": len(names),
        "feature_hash": feature_hash(names),
    }


def protocol(res: dict[str, Any], out_dir: Path, timestamp: str | None = None) -> dict[str, Any]:
    """The content of reports/v2_protocol.json: the choice, fixed before the test part."""
    return {
        "status": NOT_SCORED,
        "written_at_utc": timestamp or datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": code_version(),
        "selection_data": "5-fold CV on the train part only (184,506 rows), folds from seed 42",
        "lightgbm": {
            "config": res["lgbm_config"],
            "seeds": list(SEEDS),
            "n_estimators_for_refit": res["lgbm_n_estimators"],
            "n_estimators_rule": "median best iteration over all folds and seeds",
        },
        "catboost": {
            **CATBOOST,
            "learning_rate": res["catboost_learning_rate"],
            "learning_rate_raised_to_0.08": res["catboost_learning_rate_raised"],
            "n_estimators_for_refit": res["catboost_n_estimators"],
            "n_estimators_rule": "median best iteration over the 5 folds",
            "auto_class_weights": None,
            "seed": RANDOM_STATE,
        },
        "blend": {
            "method": "rank average, weight on LightGBM",
            "weight_lgbm": res["weight_lgbm"],
            "weight_catboost": round(1 - res["weight_lgbm"], 2),
            "rank_reference": "ECDF of each model's out-of-fold predictions on the train part",
        },
        "features": {
            "n_features": res["n_features"],
            "sha256_of_ordered_names": res["feature_hash"],
        },
        "oof_files_sha256": {k: file_hash(out_dir / v) for k, v in OOF_FILES.items()},
        "cv_results": res["cv"],
        "paired_fold_differences": res["paired"],
        "arms_to_score_once": ["base", "current", "v2 lightgbm", "v2 blend"],
        "note": "The test part and the calibration part have not been read for version 2.",
    }


def main(
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    configs: list[dict[str, Any]] | None = None,
    seeds: tuple[int, ...] = SEEDS,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    cb_kwargs: dict[str, Any] | None = None,
) -> None:
    tuned = json.loads((reports / "history_tuning.json").read_text(encoding="utf-8"))[
        "tuned_params"
    ]
    print(f"[start] free RAM {A.free_ram_mb()} MB", flush=True)
    X_tr, y_tr = A.load_train_part(data_dir)
    history = A.history_cache(data_dir, out_dir)
    families = {f: V.read_family(f, out_dir) for f in V.FAMILIES}
    blocks = A.make_blocks(X_tr, history, families)
    ids = X_tr[A.ID_COL].to_numpy()
    del X_tr, history, families
    gc.collect()
    names, X = A.assemble(blocks, list(blocks))
    current_X = blocks[A.CURRENT][1]
    del blocks
    res = choose(
        X, y_tr.to_numpy(), ids, names, current_X, tuned, out_dir,
        configs, seeds, n_splits, max_trees, cb_kwargs,
        log=lambda s: print(s, flush=True),
    )  # fmt: skip
    reports.mkdir(exist_ok=True)
    (reports / TUNING_NAME).write_text(
        json.dumps({**res["tuning"], "cv": res["cv"], "paired": res["paired"]}, indent=2),
        encoding="utf-8",
    )
    (reports / PROTOCOL_NAME).write_text(
        json.dumps(protocol(res, out_dir), indent=2), encoding="utf-8"
    )
    print(f"[saved] {reports / PROTOCOL_NAME}", flush=True)


if __name__ == "__main__":
    main()

"""Phase A: measure each new feature family with 5-fold CV on the train part only.

Run:  python -m credit_risk_scorecard.ablation_v2

The test part and the calibration part are never read. Only the train part (60% of the
rows, same split as model.split) is loaded, in the same row order, and cut into the same
5 stratified folds that history_tuning.py used (seed from config.py). Every arm gets the
same folds, the tuned settings from reports/history_tuning.json, and early stopping on
the fold's ROC-AUC.

Arms are added in this order (cumulative):
  current          application columns plus the three history groups, as in history_check.py
  + app_domain, + bureau_balance, + pos_cash, + credit_card, + recent_history
Then, for the full set, each family dropped one at a time (leave-one-family-out), and a
pruning check: drop every feature that has zero LightGBM gain in all 5 folds and refit.
Pruning is kept only if the CV ROC-AUC does not go down.

The "current" block goes through the same imputer and scaler as the rest of the repo
(features.build_preprocessor, fitted on the train part, no TARGET). The new families are
left with their missing values, which LightGBM handles itself, because for a card or a
bureau loan "missing" means "has none" and a median fill would hide that.

Writes reports/v2_feature_ablation.json and data/features/oof_lgbm_v2.parquet (the
out-of-fold predictions of the full arm, for blending in phase B).
"""

from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import features as F
from . import features_v2 as V
from . import history as H
from . import model as M
from .config import DATA_DIR, RANDOM_STATE, TARGET
from .history_tuning import EARLY_STOPPING_ROUNDS, MAX_TREES

ID_COL = "SK_ID_CURR"
CURRENT = "current"
REPORT_NAME = "v2_feature_ablation.json"
OOF_NAME = "oof_lgbm_v2.parquet"

Blocks = dict[str, tuple[list[str], np.ndarray]]  # name -> (column names, float32 matrix)


def free_ram_mb() -> float | None:
    """Free physical memory in MB on Windows, None elsewhere."""
    if sys.platform != "win32":  # pragma: no cover
        return None

    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total_phys", ctypes.c_ulonglong),
            ("avail_phys", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong),
            ("avail_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("avail_virtual", ctypes.c_ulonglong),
            ("avail_ext", ctypes.c_ulonglong),
        ]

    s = Status()
    s.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return float(s.avail_phys) / 2**20


def train_ids(n_rows_df: pd.DataFrame) -> pd.Index:
    """Row positions of the train part, in the order model.split gives them.

    Only SK_ID_CURR and TARGET are needed for this, so the wide frame is not copied.
    """
    (X_tr, _), _, _ = M.split(n_rows_df[[ID_COL, TARGET]])
    return X_tr.index


def load_train_part(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """The cleaned train part of application_train.csv, in model.split order.

    The CSV is read in chunks and only the train rows are kept, so the other 40% of the
    rows never sit in memory next to the train part.
    """
    path = data_dir / "application_train.csv"
    slim = pd.read_csv(path, usecols=[ID_COL, TARGET])
    order = train_ids(slim)
    keep = np.zeros(len(slim), dtype=bool)
    keep[order.to_numpy()] = True
    chunks = []
    start = 0
    for chunk in pd.read_csv(path, chunksize=50_000):
        chunks.append(chunk[keep[start : start + len(chunk)]])
        start += len(chunk)
    part = pd.concat(chunks)
    part.index = np.flatnonzero(keep)
    part = F.clean(part.loc[order])
    y = part[TARGET].astype(int)
    return part.drop(columns=[TARGET]), y


def history_cache(data_dir: Path = DATA_DIR, out_dir: Path = V.FEATURES_DIR) -> list[pd.DataFrame]:
    """The three existing history tables, aggregated once and kept as parquet."""
    tables = []
    for g in H.GROUPS:
        path = out_dir / f"hist_{g}.parquet"
        if not path.exists():
            V.write_table(H.history_table(g, data_dir), path)
        tables.append(V.read_table(path))
    return tables


def make_blocks(
    X_tr: pd.DataFrame,
    history: list[pd.DataFrame],
    families: dict[str, pd.DataFrame],
) -> Blocks:
    """One float32 matrix per block: "current" first, then one per new family."""
    frame = H.add_history(X_tr, history)
    pre = F.build_preprocessor(frame)
    base = pre.fit_transform(frame).astype(np.float32)
    names = [str(n) for n in pre.get_feature_names_out()]
    blocks: Blocks = {CURRENT: (names, base)}
    for fam, table in families.items():
        att = V.attach(X_tr[ID_COL], table)
        blocks[fam] = ([str(c) for c in att.columns], att.to_numpy(dtype=np.float32))
    return blocks


def assemble(blocks: Blocks, arm: list[str]) -> tuple[list[str], np.ndarray]:
    names = [n for b in arm for n in blocks[b][0]]
    return names, np.hstack([blocks[b][1] for b in arm])


def lgb_params(tuned: dict[str, Any], y: np.ndarray, seed: int = RANDOM_STATE) -> dict[str, Any]:
    """The tuned settings as lgb.train parameters. n_estimators is replaced by early
    stopping, as in history_tuning.cv_scores."""
    p = {k: v for k, v in tuned.items() if k != "n_estimators"}
    return {
        **p,
        "objective": "binary",
        "metric": "auc",
        "scale_pos_weight": float((y == 0).sum() / (y == 1).sum()),
        "seed": seed,
        "num_threads": 8,
        "verbose": -1,
    }


def cv_arm(
    X: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> dict[str, Any]:
    """5-fold CV of one feature set. Returns fold scores, OOF predictions and gains.

    The Dataset is binned once and each fold is a subset of it, which saves the copies
    of the matrix that a per-fold fit would make. The bins come from the features only.
    """
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    full = lgb.Dataset(X, label=y, params={**params, "feature_pre_filter": False})
    full.construct()
    oof = np.zeros(len(y), dtype=np.float32)
    fold_of = np.zeros(len(y), dtype=np.int8)
    aucs, praucs, iters = [], [], []
    gain = np.zeros(X.shape[1])
    t0 = time.time()
    for k, (tr, va) in enumerate(folds.split(X, y)):
        dtr, dva = full.subset(tr), full.subset(va)
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=max_trees,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(stopping_rounds, first_metric_only=True, verbose=False)],
        )
        p = np.asarray(booster.predict(X[va], num_iteration=booster.best_iteration))
        oof[va] = p
        fold_of[va] = k
        aucs.append(float(roc_auc_score(y[va], p)))
        praucs.append(float(average_precision_score(y[va], p)))
        iters.append(int(booster.best_iteration))
        gain += booster.feature_importance("gain")
        del dtr, dva, booster
        gc.collect()
    return {
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
        "fold_roc_auc": aucs,
        "cv_pr_auc_mean": float(np.mean(praucs)),
        "pr_auc_oof": float(average_precision_score(y, oof)),
        "roc_auc_oof": float(roc_auc_score(y, oof)),
        "best_iteration": iters,
        "fit_seconds": round(time.time() - t0, 1),
        "oof": oof,
        "fold": fold_of,
        "gain": gain,
    }


def summarise(name: str, names: list[str], r: dict[str, Any]) -> dict[str, Any]:
    """The part of a cv_arm result that goes in the json (no arrays)."""
    keys = [k for k in r if k not in ("oof", "fold", "gain")]
    return {"arm": name, "n_features": len(names), **{k: r[k] for k in keys}}


def run(
    blocks: Blocks,
    y: np.ndarray,
    ids: np.ndarray,
    tuned: dict[str, Any],
    oof_path: Path,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
    stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    log: Callable[[str], None] = print,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Cumulative arms, leave-one-family-out, then the pruning check."""
    params = lgb_params(tuned, y)
    families = [b for b in blocks if b != CURRENT]
    done: dict[str, Any] = {}
    if checkpoint is not None and checkpoint.exists():
        done = json.loads(checkpoint.read_text(encoding="utf-8"))
    min_free = [free_ram_mb()]

    def measure(label: str, arm: list[str], keep_arrays: bool = False) -> dict[str, Any]:
        names, X = assemble(blocks, arm)
        free = free_ram_mb()
        min_free.append(free)
        log(f"[{label}] {len(names)} features, free RAM {free and round(free)} MB")
        r = cv_arm(X, y, params, n_splits, RANDOM_STATE, max_trees, stopping_rounds)
        log(
            f"[{label}] cv roc-auc {r['cv_roc_auc_mean']:.4f} sd {r['cv_roc_auc_sd']:.4f} "
            f"pr-auc {r['cv_pr_auc_mean']:.4f} in {r['fit_seconds']:.0f}s"
        )
        out = summarise(label, names, r)
        if checkpoint is not None:
            done[label] = dict(out)
            checkpoint.write_text(json.dumps(done), encoding="utf-8")
        if keep_arrays:
            out["_oof"], out["_fold"], out["_gain"], out["_names"] = (
                r["oof"],
                r["fold"],
                r["gain"],
                names,
            )
        return out

    def get(label: str, arm: list[str], keep_arrays: bool = False) -> dict[str, Any]:
        if label in done and not keep_arrays:
            log(f"[{label}] from checkpoint")
            return dict(done[label])
        return measure(label, arm, keep_arrays)

    arms: list[dict[str, Any]] = []
    cum = [CURRENT]
    arms.append(get(CURRENT, list(cum)))
    for fam in families:
        cum = [*cum, fam]
        arms.append(get(f"+ {fam}", list(cum), keep_arrays=len(cum) == len(blocks)))
    full_arm = arms[-1]
    all_blocks = list(blocks)

    lofo = []
    for fam in families:
        rest = [b for b in all_blocks if b != fam]
        r = get(f"full minus {fam}", rest)
        lofo.append(
            {
                "dropped": fam,
                **r,
                "change_vs_full": r["cv_roc_auc_mean"] - full_arm["cv_roc_auc_mean"],
            }
        )

    # Pruning: features with zero gain in all folds of the full arm.
    names, X_full = assemble(blocks, all_blocks)
    gain = full_arm["_gain"]
    keep_mask = gain > 0
    dropped = [n for n, k in zip(names, keep_mask, strict=True) if not k]
    pruned_arm: dict[str, Any] | None = None
    keep_pruning = False
    if dropped:
        Xp = X_full[:, keep_mask]
        pnames = [n for n, k in zip(names, keep_mask, strict=True) if k]
        del X_full
        free = free_ram_mb()
        min_free.append(free)
        log(f"[pruned] dropping {len(dropped)} zero-gain features, free {free and round(free)} MB")
        r = cv_arm(Xp, y, params, n_splits, RANDOM_STATE, max_trees, stopping_rounds)
        log(f"[pruned] cv roc-auc {r['cv_roc_auc_mean']:.4f}")
        pruned_arm = summarise("full, pruned", pnames, r)
        keep_pruning = r["cv_roc_auc_mean"] >= full_arm["cv_roc_auc_mean"]
        if keep_pruning:
            _save_oof(ids, y, r["oof"], r["fold"], oof_path.with_name("oof_lgbm_v2_pruned.parquet"))
        pruned_arm["kept"] = keep_pruning
    _save_oof(ids, y, full_arm["_oof"], full_arm["_fold"], oof_path)

    for a in arms:
        for k in ("_oof", "_fold", "_gain", "_names"):
            a.pop(k, None)
    return {
        "n_rows": int(len(y)),
        "n_splits": n_splits,
        "seed": RANDOM_STATE,
        "early_stopping_rounds": stopping_rounds,
        "max_trees": max_trees,
        "tuned_params": tuned,
        "families": {b: blocks[b][0] for b in blocks},
        "arms": arms,
        "leave_one_family_out": lofo,
        "pruning": {
            "n_dropped": len(dropped),
            "dropped_features": dropped,
            "arm": pruned_arm,
            "full_cv_roc_auc_mean": full_arm["cv_roc_auc_mean"],
            "kept": keep_pruning,
        },
        "min_free_ram_mb": min((m for m in min_free if m is not None), default=None),
    }


def _save_oof(
    ids: np.ndarray, y: np.ndarray, oof: np.ndarray, fold: np.ndarray, path: Path
) -> None:
    V.write_table(
        pd.DataFrame(
            {
                ID_COL: ids.astype("int32"),
                TARGET: y.astype("int8"),
                "fold": fold,
                "oof": oof.astype("float32"),
            }
        ),
        path,
    )


def main(
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    n_splits: int = 5,
    max_trees: int = MAX_TREES,
) -> None:
    t0 = time.time()
    tuned = json.loads((reports / "history_tuning.json").read_text(encoding="utf-8"))[
        "tuned_params"
    ]
    print(f"[start] free RAM {free_ram_mb()} MB", flush=True)
    X_tr, y_tr = load_train_part(data_dir)
    history = history_cache(data_dir, out_dir)
    families = {f: V.read_family(f, out_dir) for f in V.FAMILIES}
    blocks = make_blocks(X_tr, history, families)
    ids = X_tr[ID_COL].to_numpy()
    del X_tr, history, families
    gc.collect()
    result = run(
        blocks,
        y_tr.to_numpy(),
        ids,
        tuned,
        out_dir / OOF_NAME,
        n_splits=n_splits,
        max_trees=max_trees,
        checkpoint=out_dir / "ablation_checkpoint.json",
        log=lambda s: print(s, flush=True),
    )
    result["total_runtime_seconds"] = round(time.time() - t0, 1)
    path = reports / REPORT_NAME
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {path} in {result['total_runtime_seconds']:.0f}s")


if __name__ == "__main__":
    main()

"""Decide in seconds whether new columns are worth a full training run.

A full 5-fold run on 746 columns takes about 12 minutes on a laptop. Most of that time
relearns what the model already knew. Here the model is trained once. Each new group of
columns is then trained alone, starting from the scores the model already gives, so it
only learns what the model got wrong.

Every check also runs on shuffled rows. Shuffled columns cannot help, so any gain there
is leakage or luck, and it shows how small a real gain can be and still be trusted.

Shuffled rows cannot catch one kind of leak. If a column is built from outcomes, such as
the default rate of a group, a training row's value already contains outcomes of the fold
used for checking. `check_outcome_group` rebuilds such columns from scratch for every
fold, without that fold. On the real data this cut one gain from 0.0007 to 0.0002.

The answer is for choosing, not for reporting. New and old columns never meet in one
tree here, so large gains come out a little low, and gains under 0.001 depend on the
starting model. The final score always comes from a full run.

Published parts: boosting on residuals to rate new features is FeatureBoost in OpenFE
(Zhang et al., ICML 2023). Stopping weak settings after a few folds is studied in
"Don't Waste Your Time" (Bergman et al., 2024).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

QUICK_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 100,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 1.0,
    "lambda_l2": 5.0,
    "max_bin": 63,
    "num_threads": 4,
    "seed": 42,
    "verbose": -1,
}
MAX_TREES = 5000
STOP_AFTER = 30
# Shuffled columns moved the score by up to 0.0001 on the real data, so anything below
# that is noise. On small data luck is larger, so a gain must also be at least twice the
# shuffled one.
NOISE = 0.0001
# The same columns gained 0.0013 from one starting model and 0.0004 from another. Changing
# the seed moved a gain by 0.0003 at most. So a gain under 0.001 is a hint, not an answer.
SMALL = 0.001


@dataclass(frozen=True)
class GroupCheck:
    """The result of one check. `scores` can be the starting point of the next one."""

    name: str
    n_columns: int
    gain: float
    fold_gain: tuple[float, ...]
    shuffled_gain: float
    seconds: float
    scores: np.ndarray

    @property
    def keep(self) -> bool:
        """Clear of the noise in at least four of five folds, and not matched by luck."""
        agree = sum(g > 0 for g in self.fold_gain) / len(self.fold_gain)
        lucky = self.shuffled_gain > max(2 * NOISE, self.gain / 2)
        return self.gain >= 2 * NOISE and agree >= 0.8 and not lucky

    @property
    def verdict(self) -> str:
        if self.shuffled_gain > max(2 * NOISE, self.gain / 2):
            return "do not trust, shuffled rows gain too"
        if self.gain < NOISE:
            return "adds nothing"
        if self.keep and self.gain >= SMALL:
            return "adds signal"
        return "small, confirm with a full run"


def _splits(fold: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in np.unique(fold)]


def _boost(
    X: np.ndarray, y: np.ndarray, fold: np.ndarray, start: np.ndarray, params: dict[str, Any]
) -> np.ndarray:
    """Out-of-fold scores of a model that starts from `start` and only sees `X`."""
    out = np.asarray(start, dtype=np.float64).copy()
    for tr, va in _splits(fold):
        d_tr = lgb.Dataset(X[tr], y[tr], init_score=start[tr], params=params)
        d_va = lgb.Dataset(X[va], y[va], init_score=start[va], reference=d_tr)
        model = lgb.train(
            params,
            d_tr,
            MAX_TREES,
            valid_sets=[d_va],
            callbacks=[lgb.early_stopping(STOP_AFTER, verbose=False)],
        )
        raw = model.predict(X[va], num_iteration=model.best_iteration, raw_score=True)
        out[va] = start[va] + np.asarray(raw)
    return out


def fold_auc(y: np.ndarray, scores: np.ndarray, fold: np.ndarray) -> np.ndarray:
    return np.array([roc_auc_score(y[va], scores[va]) for _, va in _splits(fold)])


def base_scores(
    X: np.ndarray, y: np.ndarray, fold: np.ndarray, feature_fraction: float = 0.15
) -> np.ndarray:
    """Train the starting model once. Returns its out-of-fold scores in log odds."""
    start = np.full(len(y), np.log(y.mean() / (1 - y.mean())))
    return _boost(X, y, fold, start, {**QUICK_PARAMS, "feature_fraction": feature_fraction})


def check_group(
    name: str,
    X_new: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    start: np.ndarray,
    feature_fraction: float = 0.5,
    seed: int = 0,
) -> GroupCheck:
    """How much do these columns add to `start`, and how much do they add when shuffled?"""
    t0 = time.time()
    params = {**QUICK_PARAMS, "feature_fraction": feature_fraction}
    before = fold_auc(y, start, fold)
    scores = _boost(X_new, y, fold, start, params)
    gains = fold_auc(y, scores, fold) - before
    mixed = X_new[np.random.default_rng(seed).permutation(len(X_new))]
    control = fold_auc(y, _boost(mixed, y, fold, start, params), fold) - before
    return GroupCheck(
        name=name,
        n_columns=int(X_new.shape[1]),
        gain=float(gains.mean()),
        fold_gain=tuple(float(g) for g in gains),
        shuffled_gain=float(control.mean()),
        seconds=round(time.time() - t0, 1),
        scores=scores,
    )


def check_outcome_group(
    name: str,
    build: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    fold: np.ndarray,
    start: np.ndarray,
    feature_fraction: float = 0.5,
) -> GroupCheck:
    """The strict check for columns that are built from outcomes.

    `build(train_rows, check_rows)` returns the columns for both sets of rows. It may use
    the outcomes of the training rows only. There is no shuffled run, so the shuffled gain
    is reported as 0.
    """
    t0 = time.time()
    params = {**QUICK_PARAMS, "feature_fraction": feature_fraction}
    scores = np.asarray(start, dtype=np.float64).copy()
    for tr, va in _splits(fold):
        X_tr, X_va = build(tr, va)
        d_tr = lgb.Dataset(X_tr, y[tr], init_score=start[tr], params=params)
        d_va = lgb.Dataset(X_va, y[va], init_score=start[va], reference=d_tr)
        stop = lgb.early_stopping(STOP_AFTER, verbose=False)
        model = lgb.train(params, d_tr, MAX_TREES, valid_sets=[d_va], callbacks=[stop])
        raw = model.predict(X_va, num_iteration=model.best_iteration, raw_score=True)
        scores[va] = start[va] + np.asarray(raw)
    gains = fold_auc(y, scores, fold) - fold_auc(y, start, fold)
    return GroupCheck(
        name=name,
        n_columns=int(X_tr.shape[1]),
        gain=float(gains.mean()),
        fold_gain=tuple(float(g) for g in gains),
        shuffled_gain=0.0,
        seconds=round(time.time() - t0, 1),
        scores=scores,
    )


def check_groups(
    groups: Iterable[tuple[str, np.ndarray]],
    y: np.ndarray,
    fold: np.ndarray,
    start: np.ndarray,
    log: Callable[[str], None] = print,
) -> list[GroupCheck]:
    """Check groups in order. A group worth keeping joins the starting point of the next."""
    results = []
    for name, X_new in groups:
        r = check_group(name, X_new, y, fold, start)
        if r.keep:
            start = r.scores
        results.append(r)
        log(f"{name}: {r.gain:+.5f} (shuffled {r.shuffled_gain:+.5f}), {r.verdict}, {r.seconds} s")
    return results


def race(
    candidates: dict[str, Any],
    evaluate: Callable[[Any, int], float],
    n_folds: int = 5,
    first: int = 2,
    clear_gap: float = 0.0015,
) -> tuple[str, dict[str, list[float]]]:
    """Find the best setting without running every fold of every setting.

    All candidates run on the same first folds. One that trails the leader by more than
    `clear_gap` on average, and on every one of those folds, stops there. The rest run
    all the folds. Returns the winner and the fold scores of every candidate.
    """
    scores = {n: [evaluate(c, k) for k in range(first)] for n, c in candidates.items()}
    leader = max(scores, key=lambda n: float(np.mean(scores[n])))
    alive = []
    for n, s in scores.items():
        gap = np.array(scores[leader][:first]) - np.array(s)
        if n == leader or not (gap.mean() > clear_gap and (gap > 0).all()):
            alive.append(n)
    for n in alive:
        scores[n] += [evaluate(candidates[n], k) for k in range(first, n_folds)]
    return max(alive, key=lambda n: float(np.mean(scores[n]))), scores

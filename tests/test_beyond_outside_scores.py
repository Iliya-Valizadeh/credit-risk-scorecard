"""beyond_outside_scores on synthetic arrays."""

from typing import Any

import numpy as np

from credit_risk_scorecard import beyond_outside_scores as B

CFG = {
    "learning_rate": 0.2, "num_leaves": 7, "min_child_samples": 10,
    "colsample_bytree": 0.5, "subsample": 0.85, "subsample_freq": 1,
    "reg_lambda": 1, "reg_alpha": 0,
}  # fmt: skip


def test_feature_groups_cover_every_outside_derived_name() -> None:
    names = ["num__EXT_SOURCE_1", "APP_EXT_MEAN", "APP_EXT_N_MISSING", "num__AMT_INCOME", "cat__x"]
    only, rest = B.column_groups(names)
    assert only.tolist() == [0, 1, 2]
    assert rest.tolist() == [3, 4]
    assert not B.is_outside_score_feature("APP_LOAN_TERM_MONTHS")


def test_mean_and_flag_uses_the_scores_present() -> None:
    ext = np.array([[0.2, 0.4, 0.6], [0.5, np.nan, 0.7], [np.nan, np.nan, np.nan]])
    f, fill = B.mean_and_flag(ext)
    assert np.allclose(f[:2, 0], [0.4, 0.6])
    assert f[:, 1].tolist() == [0.0, 1.0, 1.0]
    assert fill == 0.5 and f[2, 0] == 0.5
    g, _ = B.mean_and_flag(ext[:1], fill=0.9)
    assert np.isclose(g[0, 0], 0.4)


def make(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    ext = rng.uniform(size=(n, 3))
    other = rng.normal(size=(n, 3))
    logit = -2 + 3 * (0.5 - ext.mean(axis=1)) + 0.8 * other[:, 0]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = np.column_stack([ext, ext.mean(axis=1), other]).astype(np.float32)
    names = ["num__EXT_SOURCE_1", "num__EXT_SOURCE_2", "num__EXT_SOURCE_3", "APP_EXT_MEAN",
            "a", "b", "c"]  # fmt: skip
    return X, y, names, ext


def test_logreg_cv_and_test_are_better_than_chance() -> None:
    X, y, _, ext = make()
    cv = B.logreg_cv(ext, y)
    assert len(cv["fold_roc_auc"]) == 5 and cv["cv_roc_auc_mean"] > 0.55
    p = B.logreg_test(ext[:400], y[:400], ext[400:])
    assert p.shape == (200,) and ((p >= 0) & (p <= 1)).all()


def test_analyse_runs_every_arm_and_pairs_the_full_model() -> None:
    X, y, names, ext = make()
    full = X[400:, 3] * -1 + X[400:, 4] * 0.3
    msgs: list[str] = []
    r: dict[str, Any] = B.analyse(
        X[:400], y[:400], X[400:], y[400:], names, ext[:400], ext[400:], CFG, full,
        n_boot=20, max_trees=60, stopping_rounds=10, log=msgs.append,
    )  # fmt: skip
    assert set(r["cv"]) == {"a", "a, tuned settings", "b", B.FULL, "d"}
    assert r["cv"]["a"]["n_features"] == 4 and r["cv"]["b"]["n_features"] == 3
    assert r["cv"][B.FULL]["n_features"] == 7
    assert set(r["test"]["arms"]) == {"a", "a, tuned settings", "b", "d", B.FULL}
    assert len(r["test"]["differences"]) == 4
    assert len(msgs) == 5

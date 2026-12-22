"""The optional network: inputs are clean, and it learns a pattern that is really there."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

pytest.importorskip("torch")

from credit_risk_scorecard import network as N  # noqa: E402


def test_inputs_are_finite_and_repeat_gap_patterns_once() -> None:
    X = np.random.default_rng(0).normal(size=(400, 3)).astype(np.float32)
    X[:100, 0] = X[:100, 1] = np.nan
    X[0, 2] = 1e9
    Z = N.Inputs().fit(X).apply(X)
    assert Z.shape == (400, 4) and np.isfinite(Z).all() and np.abs(Z).max() <= N.LIMIT
    assert Z[:100, 3].all() and not Z[100:, 3].any()


def test_network_learns_and_repeats_with_the_same_seed() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 5)).astype(np.float32)
    y = (rng.random(3000) < 1 / (1 + np.exp(-2 * X[:, 0] * X[:, 1]))).astype(int)
    cfg = {**N.BASE_CFG, "width": 64, "dropout": 0.0, "epochs": 25, "batch": 200}
    cfg["learning_rate"] = 0.01
    a = N.fit_network(X[:2000], y[:2000], cfg, 7)(X[2000:])
    b = N.fit_network(X[:2000], y[:2000], cfg, 7)(X[2000:])
    assert roc_auc_score(y[2000:], a) > 0.7
    assert np.allclose(a, b, atol=1e-4)

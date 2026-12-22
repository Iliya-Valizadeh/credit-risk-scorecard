"""The final training step: same code for the check and the final fit, no hidden outcomes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import finalists as Z
from credit_risk_scorecard import full_history as H
from credit_risk_scorecard import tune_v2 as T
from credit_risk_scorecard.new_families import NEW_FAMILIES

CONFIGS: dict[str, dict[str, Any]] = {
    "lgbm": {"learning_rate": 0.2, "num_leaves": 7, "min_child_samples": 10},
    "xgboost": {"learning_rate": 0.2, "max_depth": 3},
    "catboost": {"learning_rate": 0.2, "depth": 3},
}


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(900, 4)).astype(np.float32)
    y = (rng.random(900) < 1 / (1 + np.exp(1 - 2 * X[:, 0]))).astype(int)
    return X, y, np.arange(900) % 3


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_check_and_final_fit_agree_on_the_scale(
    kind: str, data: tuple[np.ndarray, np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    X, y, fold = data
    monkeypatch.setattr(Z, "MAX_TREES", dict.fromkeys(Z.MAX_TREES, 60))
    lines: list[str] = []
    r = Z.cross_validate(kind, CONFIGS[kind], X, y, fold, (1, 2), log=lines.append)
    assert r["cv_roc_auc_mean"] > 0.75 and len(r["best_iteration"]) == 6 and len(lines) == 3
    assert 1 <= r["n_estimators"] <= 60
    [tr, other], gain, model = Z.refit(
        kind, CONFIGS[kind], r["n_estimators"], (1, 2), X, y, (X[:50],)
    )
    assert np.allclose(tr[:50], other) and model is not None
    assert (gain is not None) == (kind == "lgbm")
    assert np.corrcoef(tr, r["oof"])[0, 1] > 0.8  # both are log odds


def test_unknown_model_is_refused(data: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    with pytest.raises((KeyError, ValueError)):
        Z.fit_one("magic", {}, data[0], data[1], 1)
    with pytest.raises(ValueError, match="unknown model"):
        Z.fit_one("magic", {}, data[0], data[1], 1, n_trees=5)


def test_saved_matrices_hold_no_outcome_of_the_other_parts(tmp_path: Path) -> None:
    tables = full_synthetic_tables()
    for name, df in tables.items():
        df.to_csv(tmp_path / name, index=False)
    ids = tables["application_train.csv"][FF.ID_COL]
    for i, fam in enumerate([*FF.ALL_FAMILIES, *NEW_FAMILIES]):
        t = pd.DataFrame({FF.ID_COL: ids, f"c{i}": np.arange(len(ids), dtype=float)})
        V.write_table(t, FF.family_path(fam, tmp_path))
    n = Z.save_matrices(tmp_path / "all.npz", tmp_path, tmp_path)
    z = np.load(tmp_path / "all.npz")
    assert [k for k in z.files if k.startswith("y_")] == ["y_train"]
    assert len(z["y_train"]) == len(z["X_train"]) < len(ids)
    assert z["X_test"].shape == (len(z["id_test"]), n)
    names = json.loads((tmp_path / "all.json").read_text(encoding="utf-8"))["names"]
    assert len(names) == n and "TARGET" not in names


def test_saved_scores_must_match_the_people_and_the_model(
    data: tuple[np.ndarray, np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    X, y, _ = data
    [tr, cal, te], gain, model = Z.refit(
        "lgbm", CONFIGS["lgbm"], 20, (1,), X, y, (X[:100], X[100:200])
    )
    ids = (np.arange(900), np.arange(100), np.arange(100, 200))
    model.save_model(str(tmp_path / Z.BOOSTER_NAME))
    good: dict[str, Any] = {
        "id_train": ids[0], "id_cal": ids[1], "id_test": ids[2],
        "train_lgbm": tr, "cal_lgbm": cal, "test_lgbm": te, "check_test": te, "gain": gain,
    }  # fmt: skip
    np.savez(tmp_path / Z.SCORES_NAME, **good)
    fit = Z.load_refit(tmp_path, X[100:200], ids)
    assert np.allclose(fit["test"]["lgbm"], te) and set(fit["cal"]) == {"lgbm"}
    with pytest.raises(H.FullProtocolError, match="other people"):
        Z.load_refit(tmp_path, X[100:200], (ids[0], ids[1], ids[1]))
    with pytest.raises(H.FullProtocolError, match="scores differently"):
        Z.load_refit(tmp_path, X[200:300], ids)


def _ablation() -> dict[str, Any]:
    names = ["a", "b", "c", "d"]
    return {
        "kept_families": ["rates"], "dropped_families": ["cross_ratios"],
        "pruning": {"kept": False}, "n_selected_features": 4, "selected_features": names,
        "feature_hash": T.feature_hash(names),
    }  # fmt: skip


def test_lock_writes_a_protocol_that_a_changed_file_breaks(
    data: tuple[np.ndarray, np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    X, y, fold = data
    rng = np.random.default_rng(3)
    a, b = X[:, 0] + rng.normal(0, 0.5, 900), X[:, 0] + rng.normal(0, 0.5, 900)
    results = {
        k: Z.summary(k, {}, y, o, fold, (1,), [5, 6, 7]) for k, o in (("lgbm", a), ("xgboost", b))
    }
    p = Z.lock(results, _ablation(), y, np.arange(900), fold, tmp_path, tmp_path / "reports")
    assert p["trained_with"] == "finalists" and p["models"]["lgbm"]["n_estimators_for_refit"] == 6
    assert 0 < p["blend"]["weights"]["lgbm"] < 1 and "network" not in p["models"]
    assert H.load_protocol(tmp_path / "reports", tmp_path)["blend"] == p["blend"]
    T.save_oof(np.arange(900), y, fold, b.astype(np.float32), tmp_path / H.OOF_FILES["lgbm"])
    with pytest.raises(H.FullProtocolError, match="changed"):
        H.load_protocol(tmp_path / "reports", tmp_path)
    (tmp_path / "reports" / H.FINAL_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(H.FullProtocolError, match="already scored"):
        Z.lock(results, _ablation(), y, np.arange(900), fold, tmp_path, tmp_path / "reports")


def test_lock_keeps_one_model_when_the_blend_does_not_help(
    data: tuple[np.ndarray, np.ndarray, np.ndarray], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    X, y, fold = data
    noise = np.random.default_rng(4).normal(size=900)
    results = {
        k: Z.summary(k, {}, y, o, fold, (1,), [5])
        for k, o in (("lgbm", X[:, 0]), ("xgboost", noise))
    }
    real = H.search_blend_weights

    def worse(y: np.ndarray, oofs: Any, fold: np.ndarray, step: float) -> dict[str, Any]:
        out = real(y, oofs, fold, step)
        return {**out, "cv_roc_auc_mean": 0.0} if len(oofs) > 1 else out

    monkeypatch.setattr(H, "search_blend_weights", worse)
    p = Z.lock(results, _ablation(), y, np.arange(900), fold, tmp_path, tmp_path / "reports")
    assert p["blend"]["weights"] == {"lgbm": 1.0, "xgboost": 0.0}

"""Phase B tuning code, on synthetic data. No real data or long fits."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_features_v2 import write_inputs

from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import tune_v2 as T

CFG = {
    "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10,
    "colsample_bytree": 0.5, "subsample": 0.85, "subsample_freq": 1,
    "reg_lambda": 1, "reg_alpha": 0,
}  # fmt: skip

TWO = [CFG, {**CFG, "num_leaves": 5}]


def small(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    y = (signal + rng.normal(size=n) > 1.0).astype(int)
    X = np.c_[signal, rng.normal(size=(n, 3))].astype(np.float32)
    X[::7, 1] = np.nan
    return X, y


def test_sample_configs_are_fixed_distinct_and_inside_the_grid() -> None:
    a = T.sample_configs(16)
    assert a == T.sample_configs(16)
    assert len({tuple(sorted(c.items())) for c in a}) == 16
    for c in a:
        assert c["learning_rate"] == 0.02 and c["subsample_freq"] == 1
        assert all(c[k] in v for k, v in T.GRID.items())


def test_rank_blend_and_weight_choice() -> None:
    rng = np.random.default_rng(1)
    n = 800
    y = rng.integers(0, 2, n)
    good = y + rng.normal(scale=1.0, size=n)
    noise = rng.normal(size=n)
    fold = np.arange(n) % 4
    assert T.rank01(np.array([5.0, 1.0, 1.0])).tolist() == [1.0, 0.5, 0.5]
    assert np.allclose(T.blend(good, noise, 1.0), T.rank01(good))
    w = T.choose_weight(y, good, noise, fold)
    assert w["weight_lgbm"] > 0.5 and len(w["grid"]) == 21
    assert w["roc_auc_oof"] == max(g["roc_auc_oof"] for g in w["grid"])
    assert [g["weight"] for g in w["grid"]][:3] == [0.0, 0.05, 0.1]
    assert len(T.fold_aucs(y, good, fold)) == 4


def test_paired_diff_and_hashes(tmp_path: Path) -> None:
    d = T.paired_diff([0.78, 0.79, 0.77], [0.77, 0.78, 0.78])
    assert d["n_folds_positive"] == 2 and d["mean"] == pytest.approx(1 / 300)
    assert T.feature_hash(["a", "b"]) != T.feature_hash(["b", "a"])
    assert len(T.feature_hash(["a"])) == 64
    p = tmp_path / "f.bin"
    p.write_bytes(b"x")
    assert T.file_hash(p) == T.file_hash(p) and len(T.file_hash(p)) == 64


def test_code_version_is_none_when_git_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert T.code_version() is None


def test_search_resumes_from_its_checkpoint_and_picks_the_best(tmp_path: Path) -> None:
    X, y = small()
    ckpt = tmp_path / "c.json"
    logs: list[str] = []
    cfgs = [CFG, {**CFG, "num_leaves": 3}]
    rows = T.search(X, y, cfgs, 3, 30, 5, log=logs.append, checkpoint=ckpt)
    assert len(rows) == 2 and T.best_config(rows)["cv_roc_auc_mean"] == max(
        r["cv_roc_auc_mean"] for r in rows
    )
    logs.clear()
    again = T.search(X, y, cfgs, 3, 30, 5, log=logs.append, checkpoint=ckpt)
    assert again == rows and all("from checkpoint" in s for s in logs)


def test_lgb_seeds_average_the_seeds() -> None:
    X, y = small()
    r = T.lgb_seeds(X, y, CFG, (1, 2), 3, 30, 5, log=lambda s: None)
    assert len(r["fold_roc_auc"]) == 3 and len(r["seeds"]) == 2
    assert r["n_estimators"] >= 1 and 0.5 < r["roc_auc_oof"] <= 1
    assert r["cv_roc_auc_sd"] >= 0


def test_catboost_runs_and_raises_the_learning_rate_when_fold_0_is_slow() -> None:
    X, y = small()
    kw = {"iterations": 20, "od_wait": 5, "n_splits": 3}
    ok = T.catboost_run(X, y, first_fold_limit=1e6, log=lambda s: None, **kw)
    assert ok["learning_rate"] == 0.05 and not ok["learning_rate_raised"]
    assert len(ok["fold_roc_auc"]) == 3 and ok["n_estimators"] >= 1
    slow = T.catboost_run(X, y, first_fold_limit=0.0, log=lambda s: None, **kw)
    assert slow["learning_rate"] == 0.08 and slow["learning_rate_raised"]
    assert slow["aborted"] is False


def test_main_writes_the_protocol_before_any_test_scoring(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    write_inputs(data, 600)
    out_dir, reports = tmp_path / "features", tmp_path / "reports"
    reports.mkdir()
    tuned = {"learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10, "n_estimators": 50}
    (reports / "history_tuning.json").write_text(json.dumps({"tuned_params": tuned}), "utf-8")
    V.build_all(data, out_dir, log=lambda s: None)
    T.main(
        data, out_dir, reports, configs=TWO, seeds=(1, 2), n_splits=2, max_trees=20,
        cb_kwargs={"iterations": 15, "od_wait": 5},
    )  # fmt: skip
    p = json.loads((reports / T.PROTOCOL_NAME).read_text(encoding="utf-8"))
    assert p["status"] == "test set not yet scored"
    assert p["blend"]["weight_lgbm"] + p["blend"]["weight_catboost"] == pytest.approx(1)
    assert set(p["oof_files_sha256"]) == {"current", "lgbm", "catboost"}
    assert p["features"]["n_features"] > 0 and len(p["features"]["sha256_of_ordered_names"]) == 64
    assert set(p["paired_fold_differences"]) >= {"blend_minus_current", "lgbm_v2_minus_current"}
    t = json.loads((reports / T.TUNING_NAME).read_text(encoding="utf-8"))
    assert len(t["search"]) == 2 and len(t["blend_grid"]) == 21
    for f in T.OOF_FILES.values():
        assert (out_dir / f).exists()

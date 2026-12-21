"""The lean champion's code on small synthetic arrays. No real data, short fits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import lean_v2 as L
from credit_risk_scorecard import tune_v2 as T

CFG = {
    "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10,
    "colsample_bytree": 0.5, "subsample": 0.85, "subsample_freq": 1,
    "reg_lambda": 1, "reg_alpha": 0,
}  # fmt: skip
NAMES = ["num__EXT_SOURCE_1", "num__EXT_SOURCE_2", "num__EXT_SOURCE_3", "num__OTHER"]
TWO: dict[str, dict[str, Any]] = {
    "lean": {"monotone": False, "colsample_bytree": None},
    "lean monotone": {"monotone": True, "colsample_bytree": 0.9},
}


def small(n: int = 800, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ext = rng.normal(size=(n, 3))
    other = rng.normal(size=n)
    y = (-ext.sum(axis=1) + other + rng.normal(size=n) > 2.2).astype(int)
    X = np.c_[ext, other].astype(np.float32)
    X[::9, 3] = np.nan
    return X, y


def test_monotone_vector_marks_only_the_outside_scores() -> None:
    assert L.monotone_vector(NAMES) == [-1, -1, -1, 0]


def test_candidate_params_add_constraints_and_colsample() -> None:
    y = np.array([0, 0, 0, 1])
    plain = L.candidate_params(CFG, L.CANDIDATES["lean"], NAMES, y)
    mono = L.candidate_params(CFG, {"monotone": True, "colsample_bytree": 0.2}, NAMES, y)
    assert "monotone_constraints" not in plain and plain["colsample_bytree"] == 0.5
    assert mono["monotone_constraints"] == [-1, -1, -1, 0] and mono["colsample_bytree"] == 0.2
    assert plain["seed"] == 42 and plain["scale_pos_weight"] == 3.0


def test_select_candidate_prefers_a_monotone_one_within_the_tolerance() -> None:
    mono = {"a": False, "b": True, "c": True}
    assert L.select_candidate({"a": 0.780, "b": 0.7797, "c": 0.7790}, mono) == "b"
    assert L.select_candidate({"a": 0.780, "b": 0.7790, "c": 0.7790}, mono) == "a"
    assert L.select_candidate({"a": 0.780, "b": 0.7801, "c": 0.7790}, mono) == "b"


def test_choose_calibrator_picks_the_lower_brier() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.4, 3000)
    y = (rng.uniform(size=3000) < p).astype(int)
    fold = np.arange(3000) % 5
    out = L.choose_calibrator(p, y, fold)
    assert out["chosen"] in ("platt", "isotonic")
    m = out["mean_brier_by_calibrator"]
    assert m[out["chosen"]] == min(m.values())


def test_a_monotone_model_never_rises_with_the_outside_scores() -> None:
    X, y = small()
    p = L.candidate_params(CFG, {"monotone": True, "colsample_bytree": None}, NAMES, y)
    import lightgbm as lgb

    b = lgb.train(p, lgb.Dataset(X, label=y), num_boost_round=30)
    grid = np.tile(np.nanmedian(X, axis=0), (20, 1))
    grid[:, 0] = np.linspace(-3, 3, 20)
    assert np.all(np.diff(b.predict(grid)) <= 1e-12)


def make_protocol(tmp_path: Path) -> tuple[dict[str, Any], Path, Path, np.ndarray, np.ndarray]:
    X, y = small()
    out_dir, reports = tmp_path / "features", tmp_path / "reports"
    reports.mkdir()
    out_dir.mkdir()
    ids = np.arange(len(y))
    chosen = L.choose(X, y, ids, NAMES, CFG, out_dir, TWO, n_splits=2, max_trees=15,
                      log=lambda s: None)  # fmt: skip
    v2 = {"cv_results": {"blend": {"fold_roc_auc": [0.9, 0.9], "cv_roc_auc_mean": 0.9}}}
    protocol = L.build_protocol(chosen, CFG, NAMES, v2, len(y))
    (reports / L.PROTOCOL_NAME).write_text(json.dumps(protocol), encoding="utf-8")
    return protocol, out_dir, reports, X, y


def test_choose_and_protocol(tmp_path: Path) -> None:
    p, out_dir, _, _, _ = make_protocol(tmp_path)
    assert p["status"] == L.NOT_SCORED
    assert set(p["selection"]["candidates"]) == set(TWO)
    assert p["selection"]["chosen"] in TWO
    assert p["calibration"]["chosen"] in ("platt", "isotonic")
    assert p["features"]["n_features"] == 4 and len(p["features"]["sha256_of_ordered_names"]) == 64
    assert p["lightgbm"]["n_estimators_for_refit"] >= 1
    d = p["cv_vs_v2_blend"]["paired_fold_differences_lean_minus_blend"]
    assert len(d["per_fold"]) == 2
    oof = V.read_table(out_dir / L.OOF_NAME)
    assert set(oof.columns) >= {"oof", "fold", "TARGET"}


def test_the_lock_refuses_every_way_it_can_be_broken(tmp_path: Path) -> None:
    p, out_dir, reports, _, _ = make_protocol(tmp_path)
    assert L.load_lean_protocol(reports, out_dir)["status"] == L.NOT_SCORED
    with pytest.raises(L.LeanProtocolError, match="missing"):
        L.load_lean_protocol(tmp_path / "nowhere", out_dir)
    path = reports / L.PROTOCOL_NAME
    path.write_text(json.dumps({**p, "status": "scored"}), encoding="utf-8")
    with pytest.raises(L.LeanProtocolError, match="status"):
        L.load_lean_protocol(reports, out_dir)
    path.write_text(json.dumps(p), encoding="utf-8")
    (out_dir / L.OOF_NAME).write_bytes(b"changed")
    with pytest.raises(L.LeanProtocolError, match="changed"):
        L.load_lean_protocol(reports, out_dir)
    (reports / L.FINAL_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(L.LeanProtocolError, match="scored once"):
        L.load_lean_protocol(reports, out_dir)


def test_fit_calibrate_evaluate_and_explain(tmp_path: Path) -> None:
    p, out_dir, _, X, y = make_protocol(tmp_path)
    booster = L.fit_lean(X, y, NAMES, p)
    raw = np.asarray(booster.predict(X))
    oof = V.read_table(out_dir / L.OOF_NAME)
    (cal,) = L.calibrated_scores(oof["oof"].to_numpy(), oof["TARGET"].to_numpy(), p, raw)
    assert abs(cal.mean() - y.mean()) < 0.03  # the weighting is calibrated away
    assert raw.mean() > cal.mean()
    ead = np.full(len(y), 1000.0)
    blend = raw + np.random.default_rng(0).normal(0, 0.02, len(raw))
    r = L.evaluate(y, ead, cal, cal, raw, blend, n_boot=20)
    assert (
        0.5 < r["roc_auc"]["roc_auc"] <= 1 and r["roc_auc"]["ci"]["lo"] < r["roc_auc"]["ci"]["hi"]
    )
    assert "ci" in r["difference_lean_minus_blend"]
    assert set(r["calibration"]) >= {"brier", "ece", "raw_ece_before_calibration"}
    assert r["decision"]["decline_share"] == pytest.approx(0.2, abs=0.02)
    assert r["expected_loss"]["lgd"] == 0.45
    thr = L.decline_cutoff(cal)
    declined = cal >= thr
    frame = L.reason_codes_for(
        booster, X, np.arange(len(y)), cal, declined, NAMES, np.nanmedian(X, axis=0)
    )
    assert len(frame) == declined.sum()
    assert frame["reason_1"].str.len().min() > 0
    gain = booster.feature_importance("gain")
    imp = L.importance_summary(NAMES, gain, ["application"] * 4, k=2)
    assert len(imp["top10"]) == 2
    s = L.stability_summary(cal, cal, cal, X, X, NAMES, gain)
    assert s["score_psi_train_oof_vs_test"] == pytest.approx(0, abs=1e-9)
    assert len(s["csi_top10_by_gain"]) == 4 and s["score_status"] == "stable"
    assert T.file_hash(out_dir / L.OOF_NAME)


def test_the_blend_frame_columns_survive_a_parquet_round_trip(tmp_path: Path) -> None:
    df = pd.DataFrame({"SK_ID_CURR": [1, 2], "CODE_GENDER": ["F", "M"], "lean_pd": [0.1, 0.2]})
    V.write_table(df, tmp_path / "t.parquet")
    assert V.read_table(tmp_path / "t.parquet")["CODE_GENDER"].tolist() == ["F", "M"]

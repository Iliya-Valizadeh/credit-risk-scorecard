"""Unit tests for full_history: metrics, ablation, tuning, protocol checks, bootstrap and refit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import full_history as FH
from credit_risk_scorecard import model as M


def test_gini_ks_and_rank_blending() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert FH.gini(y, perfect) == pytest.approx(1.0)
    assert FH.ks_stat(y, perfect) == pytest.approx(1.0)

    oofs = {
        "a": np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9]),
        "b": np.array([0.2, 0.1, 0.3, 0.7, 0.9, 0.8]),
    }
    w = {"a": 0.6, "b": 0.4}
    bl = FH.blend_rank_multi(oofs, w)
    ec = FH.blend_ecdf_multi(oofs, oofs, w)
    assert bl.shape == (6,) and ec.shape == (6,)
    assert np.all((bl > 0) & (bl <= 1.0))

    fold = np.array([0, 0, 0, 1, 1, 1])
    res = FH.search_blend_weights(y, oofs, fold, step=0.25)
    assert pytest.approx(sum(res["weights"].values())) == 1.0
    assert res["roc_auc_oof"] == pytest.approx(1.0)


def test_paired_full_bootstrap_and_assign_families() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 40 + [1] * 20)
    s_good = y * 0.5 + rng.uniform(0, 0.5, len(y))
    s_weak = rng.uniform(0, 1.0, len(y))
    out = FH.paired_full_bootstrap(
        y, {"good": s_good, "weak": s_weak}, (("good", "weak"),), n_boot=30, seed=42
    )
    assert out["arms"]["good"]["roc_auc"] > out["arms"]["weak"]["roc_auc"]
    assert out["arms"]["good"]["gini"] == pytest.approx(2 * out["arms"]["good"]["roc_auc"] - 1)
    assert 0.0 <= out["arms"]["good"]["ks"] <= 1.0
    assert out["differences"]["good minus weak"]["diff"] > 0

    fams = FH.assign_full_families(
        ["num__EXT_SOURCE_2", "BF_N_CREDITS", "PF_N_APPS"],
        {"bureau_full": ["BF_N_CREDITS"], "previous_full": ["PF_N_APPS"]},
    )
    assert fams == ["application", "bureau_full", "previous_full"]


def test_ablation_tune_protocol_and_refit_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "features"
    reports = tmp_path / "reports"
    data_dir.mkdir()
    out_dir.mkdir()
    reports.mkdir()

    tables = full_synthetic_tables(n=200, seed=19)
    for fname, df in tables.items():
        df.to_csv(data_dir / fname, index=False)
    FF.build_all(data_dir=data_dir, out_dir=out_dir, log=lambda _: None)

    app = tables["application_train.csv"]
    parts = M.split(app)
    (X_tr, y_tr), _, _ = parts
    y_arr = y_tr.to_numpy()
    fams = {f: FF.read_family(f, out_dir) for f in ("app_ratios", "bureau_full")}

    # Small leaves, so that trees really split on 200 synthetic rows.
    monkeypatch.setattr(FH, "BASE_LGB_CFG", {**FH.BASE_LGB_CFG, "min_child_samples": 5})
    ckpt = out_dir / "ablation_ckpt.json"
    ab = FH.run_ablation(
        X_tr,
        y_arr,
        fams,
        n_splits=2,
        max_trees=8,
        stopping_rounds=4,
        log=lambda _: None,
        checkpoint=ckpt,
    )
    assert ab["n_selected_features"] > 0
    # Running again exercises checkpoint loading
    ab2 = FH.run_ablation(
        X_tr,
        y_arr,
        fams,
        n_splits=2,
        max_trees=8,
        stopping_rounds=4,
        log=lambda _: None,
        checkpoint=ckpt,
    )
    assert ab2["n_selected_features"] == ab["n_selected_features"]

    kept_fams = ab["kept_families"]
    sel = ab["selected_features"]
    names, [Xtr, Xcal, Xte], fam_cols = FH.build_split_matrices(parts, kept_fams, sel, out_dir)
    assert names == sel and Xtr.shape[1] == len(sel)
    assert set(fam_cols) == set(kept_fams)

    tiny_lgb = [
        {
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_child_samples": 5,
            "colsample_bytree": 0.5,
            "subsample": 0.8,
            "subsample_freq": 1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    ]
    tiny_xgb = [
        {
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_child_weight": 2,
            "colsample_bytree": 0.5,
            "subsample": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    ]
    tiny_cb = {
        "depth": 3,
        "learning_rate": 0.1,
        "l2_leaf_reg": 3.0,
        "rsm": 0.5,
        "iterations": 8,
        "od_wait": 4,
    }
    ids = X_tr[FF.ID_COL].to_numpy()
    tun = FH.tune_models(
        Xtr,
        y_arr,
        ids,
        sel,
        weighted=bool(ab["weighted"]),
        out_dir=out_dir,
        lgb_configs=tiny_lgb,
        xgb_configs=tiny_xgb,
        cb_cfg=tiny_cb,
        seeds=(42,),
        n_splits=2,
        max_trees=8,
        stopping_rounds=4,
        log=lambda _: None,
    )
    assert pytest.approx(sum(tun["weights"].values())) == 1.0
    # Second call exercises checkpoint resume for all models
    tun2 = FH.tune_models(
        Xtr,
        y_arr,
        ids,
        sel,
        weighted=bool(ab["weighted"]),
        out_dir=out_dir,
        lgb_configs=tiny_lgb,
        xgb_configs=tiny_xgb,
        cb_cfg=tiny_cb,
        seeds=(42,),
        n_splits=2,
        max_trees=8,
        stopping_rounds=4,
        log=lambda _: None,
    )
    assert tun2["weights"] == tun["weights"]

    v2_mock = {"cv_results": {"blend": {"cv_roc_auc_mean": 0.70, "fold_roc_auc": [0.7, 0.7]}}}
    proto = FH.build_protocol(ab, tun, out_dir, v2_protocol=v2_mock)
    assert proto["status"] == FH.NOT_SCORED
    assert "cv_vs_v2_blend" in proto

    # Protocol load guards
    with pytest.raises(FH.FullProtocolError, match="missing"):
        FH.load_protocol(reports, out_dir)
    proto_path = reports / FH.PROTOCOL_NAME
    proto_path.write_text(json.dumps(proto), encoding="utf-8")
    loaded = FH.load_protocol(reports, out_dir)
    assert loaded["status"] == FH.NOT_SCORED

    # Force positive weights for all 4 models to exercise every refit branch
    loaded["blend"]["weights"] = {
        "lgbm": 0.4,
        "lgbm_et": 0.2,
        "xgboost": 0.2,
        "catboost": 0.2,
    }
    loaded["models"]["lgbm"]["seeds"] = [42, 43]
    fit = FH.refit_and_score_models(Xtr, y_arr, Xcal, Xte, loaded, log=lambda _: None)
    assert set(fit["test"]) == {"lgbm", "lgbm_et", "xgboost", "catboost"}
    assert fit["primary_booster"] is not None

    # Bad status, existing final file, and tampered OOF guards
    (reports / FH.FINAL_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(FH.FullProtocolError, match="exists"):
        FH.load_protocol(reports, out_dir)
    (reports / FH.FINAL_NAME).unlink()

    bad = dict(proto, status="already scored")
    proto_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(FH.FullProtocolError, match="status"):
        FH.load_protocol(reports, out_dir)

    bad_oof = dict(proto)
    bad_oof["oof_files_sha256"] = {**proto["oof_files_sha256"], "lgbm": "0" * 64}
    proto_path.write_text(json.dumps(bad_oof), encoding="utf-8")
    with pytest.raises(FH.FullProtocolError, match="changed"):
        FH.load_protocol(reports, out_dir)

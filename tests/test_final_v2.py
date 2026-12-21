"""Phase B scoring code, on synthetic data. The protocol lock is tested too."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_features_v2 import write_inputs

from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import final_v2 as FV
from credit_risk_scorecard import tune_v2 as T

CFG = {
    "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10,
    "colsample_bytree": 0.8, "subsample": 0.85, "subsample_freq": 1,
    "reg_lambda": 1, "reg_alpha": 0,
}  # fmt: skip

TWO = [CFG, {**CFG, "num_leaves": 5}]


def test_ecdf_matches_rank_and_blend_follows_the_weight() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200), rng.normal(size=200)
    assert np.allclose(FV.ecdf(a)(a), T.rank01(a))
    assert np.allclose(FV.blend_scores(a, b, a, b, 1.0), T.rank01(a))
    assert np.allclose(FV.blend_scores(a, b, a, b, 0.25), T.blend(a, b, 0.25))
    assert FV.ecdf(a)(np.array([-99.0, 99.0])).tolist() == [0.0, 1.0]


def test_reproduction_gate_stops_on_a_mismatch() -> None:
    ok = FV.check_reproduction(
        {"base": 0.7691, "current": 0.7824}, {"base": 0.769, "current": 0.782}
    )
    assert ok["base"] == {"expected": 0.769, "got": 0.7691}
    with pytest.raises(FV.ReproductionError, match="current"):
        FV.check_reproduction({"base": 0.769, "current": 0.79}, {"base": 0.769, "current": 0.782})


def test_families_and_gain_shares() -> None:
    names = ["num__AMT_CREDIT", "num__BUR_N_X", "num__PREV_A", "num__INST_N", "cc_1", "cat__x_y"]
    fam = FV.assign_families(names, {"credit_card": ["cc_1"]})
    assert fam == [
        "application", "history_bureau", "history_previous", "history_inst",
        "credit_card", "application",
    ]  # fmt: skip
    g = FV.gain_by_family(names, np.array([5.0, 1.0, 0.0, 0.0, 3.0, 1.0]), fam)
    assert g["family_gain_share"]["application"] == pytest.approx(0.6)
    assert next(iter(g["family_gain_share"])) == "application"
    assert g["top10"][0] == {"feature": "AMT_CREDIT", "family": "application", "gain_share": 0.5}
    assert g["n_features"] == 6 and g["n_features_with_gain"] == 4
    assert abs(sum(g["family_gain_share"].values()) - 1) < 1e-9


def test_decision_metrics_on_a_hand_checked_example() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.1, 0.2, 0.1, 0.1])
    m = FV.decision_metrics(y, s, 0.7)
    assert m["decline_share"] == 0.3 and m["recall"] == pytest.approx(2 / 3)
    assert m["precision_declined"] == pytest.approx(2 / 3)
    assert m["default_rate_approved"] == pytest.approx(1 / 7)
    assert m["accuracy"] == pytest.approx(0.8) and m["accuracy_approve_everyone"] == 0.7
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 6 / 7) / 2)
    assert m["default_rate_all"] == 0.3


def test_bootstraps_give_paired_intervals_and_skip_one_class_resamples() -> None:
    rng = np.random.default_rng(3)
    n = 400
    y = (rng.random(n) < 0.2).astype(int)
    good = y + rng.normal(size=n)
    weak = 0.3 * y + rng.normal(size=n)
    sc = {"base": weak, "current": weak, "v2 lightgbm": good, "v2 blend": good}
    r = FV.paired_auc_bootstrap(y, sc, FV.PAIRS, 60)
    d = r["differences"]["v2 blend minus current"]
    assert d["ci"]["lo"] < d["diff"] < d["ci"]["hi"] and d["diff"] > 0
    assert r["differences"]["v2 blend minus v2 lightgbm"]["diff"] == 0
    assert set(r["arms"]) == set(sc)
    tiny = np.array([0, 0, 0, 1])
    t = FV.paired_auc_bootstrap(tiny, {"a": np.array([0.1, 0.2, 0.3, 0.9]), "b": np.arange(4.0)},
                                (("a", "b"),), 80)  # fmt: skip
    assert "a minus b" in t["differences"]
    ead = rng.uniform(1, 2, n)
    db = FV.decision_bootstrap(y, ead, (weak, 0.8), (good, 0.8), 60)
    assert set(db) == {"recall", "default_rate_approved", "realised_loss"}
    assert db["recall"]["lo"] > 0 and db["default_rate_approved"]["hi"] < db["recall"]["lo"]
    with np.errstate(invalid="ignore"):
        FV.decision_bootstrap(tiny, np.ones(4), (np.arange(4.0), 2.0), (np.arange(4.0), 1.0), 80)


def test_calibration_view_uses_only_the_train_scores_to_fit() -> None:
    rng = np.random.default_rng(1)
    s = rng.random(1000)
    y_oof = (rng.random(1000) < s * 0.3).astype(int)
    s_te = rng.random(500)
    y_te = (rng.random(500) < s_te * 0.3).astype(int)
    c, p = FV.calibration_view(y_te, s, y_oof, s_te)
    assert 0 <= c["brier"] < 0.25 and 0 <= c["ece"] < 0.2 and len(p) == 500
    assert c["observed_default_rate"] == y_te.mean() and 0 < c["mean_pd"] < 0.3


def locked(tmp_path: Path) -> tuple[Path, Path]:
    reports, out = tmp_path / "reports", tmp_path / "features"
    reports.mkdir()
    out.mkdir()
    rng = np.random.default_rng(0)
    for name in T.OOF_FILES.values():
        (out / name).write_bytes(rng.bytes(16))
    p = {
        "status": T.NOT_SCORED,
        "oof_files_sha256": {k: FV.sha256_file(out / v) for k, v in T.OOF_FILES.items()},
    }
    (reports / T.PROTOCOL_NAME).write_text(json.dumps(p), encoding="utf-8")
    return reports, out


def test_protocol_lock_refuses_every_way_it_can_be_broken(tmp_path: Path) -> None:
    reports, out = locked(tmp_path)
    assert FV.load_protocol(reports, out)["status"] == T.NOT_SCORED
    (out / T.OOF_FILES["lgbm"]).write_bytes(b"changed")
    with pytest.raises(FV.ProtocolError, match="changed"):
        FV.load_protocol(reports, out)
    (tmp_path / "b").mkdir()
    reports2, out2 = locked(tmp_path / "b")
    p = json.loads((reports2 / T.PROTOCOL_NAME).read_text())
    p["status"] = "scored"
    (reports2 / T.PROTOCOL_NAME).write_text(json.dumps(p), encoding="utf-8")
    with pytest.raises(FV.ProtocolError, match="status"):
        FV.load_protocol(reports2, out2)
    (reports2 / FV.FINAL_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(FV.ProtocolError, match="scored once"):
        FV.load_protocol(reports2, out2)
    (reports2 / T.PROTOCOL_NAME).unlink()
    with pytest.raises(FV.ProtocolError, match="missing"):
        FV.load_protocol(reports2, out2)


def test_main_scores_once_and_refuses_a_second_run(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    write_inputs(data, 900)
    out_dir, reports = tmp_path / "features", tmp_path / "reports"
    reports.mkdir()
    tuned = {"learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10, "n_estimators": 30}
    (reports / "history_tuning.json").write_text(json.dumps({"tuned_params": tuned}), "utf-8")
    expected = {"arms": {"base": {"roc_auc": 0.99}, "all, tuned": {"roc_auc": 0.99}}}
    (reports / "history_check.json").write_text(json.dumps(expected), "utf-8")
    V.build_all(data, out_dir, log=lambda s: None)
    T.main(
        data, out_dir, reports, configs=TWO, seeds=(1, 2), n_splits=2, max_trees=20,
        cb_kwargs={"iterations": 15, "od_wait": 5},
    )  # fmt: skip
    with pytest.raises(FV.ReproductionError):
        FV.main(data, out_dir, reports, n_boot=10)
    assert not (reports / FV.FINAL_NAME).exists()
    r: dict[str, Any] = FV.main(data, out_dir, reports, n_boot=20, decimals=0)
    saved = json.loads((reports / FV.FINAL_NAME).read_text(encoding="utf-8"))
    assert saved["test_rows"] == r["test_rows"] == 180 and set(saved["arms"]) == set(FV.ARMS)
    assert set(saved["differences"]) == {f"{a} minus {b}" for a, b in FV.PAIRS}
    ops = saved["decision"]["arms"]["v2 blend"]
    assert 0.1 < ops["decline_share"] < 0.3
    assert set(saved["calibration_isotonic_fitted_on_train_oof"]) == set(FV.CALIBRATED)
    assert saved["importance"]["n_features"] == saved["n_features_v2"]
    assert (out_dir / "v2_scores_test.parquet").exists()
    with pytest.raises(FV.ProtocolError, match="scored once"):
        FV.main(data, out_dir, reports, n_boot=10)
    d = FV.decision_differences(out_dir, reports, n_boot=20)
    diff = d["v2 blend minus current"]
    assert d["test_rows"] == 180 and set(d["arms"]) == {"current", "v2 blend"}
    assert diff["recall"]["diff"] == pytest.approx(
        d["arms"]["v2 blend"]["recall"] - d["arms"]["current"]["recall"]
    )
    assert diff["recall"]["lo"] <= diff["recall"]["hi"] and "lo" not in diff["accuracy"]
    assert d["defaulters_caught_per_1000"]["current"] == 1000 * d["arms"]["current"]["recall"]
    assert json.loads((reports / FV.DECISION_NAME).read_text(encoding="utf-8")) == d

"""A rehearsal of the whole path on made-up people: tables, choice, lock, refit, one score.

The real test part can be scored only once, so every step has to work before that.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from full_tables import full_synthetic_tables

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import features_v2 as V
from credit_risk_scorecard import finalists as Z
from credit_risk_scorecard import full_history as H
from credit_risk_scorecard import model as M
from credit_risk_scorecard import tune_v2 as T
from credit_risk_scorecard.config import TARGET
from credit_risk_scorecard.new_families import NEW_FAMILIES, train_folds

KEPT = ["app_ratios", "bureau_full", "rates"]
CFG = {"learning_rate": 0.2, "num_leaves": 4, "min_child_samples": 20}


def test_the_path_from_tables_to_the_single_test_score(tmp_path: Path) -> None:
    data, out, reports = tmp_path / "data", tmp_path / "features", tmp_path / "reports"
    data.mkdir()
    out.mkdir()
    tables = full_synthetic_tables(n=1500)
    for name, df in tables.items():
        df.to_csv(data / name, index=False)
    app = tables["application_train.csv"]
    ids = app[FF.ID_COL]
    rng = np.random.default_rng(1)
    for fam in (*FF.ALL_FAMILIES, *NEW_FAMILIES):
        signal = app[TARGET] + rng.normal(0, 2, len(app))
        t = pd.DataFrame({FF.ID_COL: ids, f"{fam}_a": signal, f"{fam}_b": rng.normal(size=1500)})
        V.write_table(t, FF.family_path(fam, out))
    parts = M.split(pd.read_csv(data / "application_train.csv"))
    for part, (X, y) in zip(("cal", "test"), parts[1:], strict=True):
        t = pd.DataFrame({FF.ID_COL: X[FF.ID_COL], TARGET: y, "AMT_CREDIT": X["AMT_CREDIT"]})
        V.write_table(
            t.assign(**{"v2 blend": rng.random(len(t))}), out / f"v2_scores_{part}.parquet"
        )

    Z.save_matrices(out / "all_parts.npz", data, out)
    z = np.load(out / "all_parts.npz")
    info = json.loads((out / "all_parts.json").read_text(encoding="utf-8"))
    names, _, _ = H.build_split_matrices(parts, KEPT, None, out)
    use = [info["names"].index(n) for n in names]
    X, X_cal, X_test = (z[f"X_{p}"][:, use] for p in ("train", "cal", "test"))
    people, y, fold = train_folds(pd.read_csv(data / "application_train.csv"))
    assert np.array_equal(people, z["id_train"]) and np.array_equal(y, z["y_train"])

    results = {
        "lgbm": Z.cross_validate("lgbm", CFG, X, y, fold, (1, 2), log=lambda _: None),
        "lgbm_et": Z.cross_validate(
            "lgbm_et", {**CFG, "extra_trees": True}, X, y, fold, (1,), log=lambda _: None
        ),
    }
    ablation = {
        "kept_families": KEPT, "dropped_families": ["cross_ratios"], "pruning": {"kept": False},
        "n_selected_features": len(names), "selected_features": names,
        "feature_hash": T.feature_hash(names),
    }  # fmt: skip
    protocol = Z.lock(results, ablation, y, people, fold, out, reports)

    got = {f"id_{p}": z[f"id_{p}"] for p in ("train", "cal", "test")}
    for kind, m in protocol["models"].items():
        n, seeds = m["n_estimators_for_refit"], tuple(m["seeds"])
        scores, gain, first = Z.refit(kind, m["config"], n, seeds, X, y, (X_cal, X_test))
        got |= {f"{p}_{kind}": s for p, s in zip(("train", "cal", "test"), scores, strict=True)}
        if kind == "lgbm":
            assert gain is not None
            got |= {"gain": gain, "check_test": first.predict(X_test, raw_score=True)}
            first.save_model(str(out / Z.BOOSTER_NAME))
    np.savez(out / Z.SCORES_NAME, **got)  # type: ignore[arg-type]

    final = H.main_score(data, out, reports, n_boot=20)
    assert final["test_rows"] == len(X_test) and final["n_features"] == len(names)
    assert final["arms"]["full_blend"]["roc_auc"] > 0.55
    assert json.loads((reports / H.FINAL_NAME).read_text(encoding="utf-8")) == final
    with pytest.raises(H.FullProtocolError):
        H.main_score(data, out, reports, n_boot=20)

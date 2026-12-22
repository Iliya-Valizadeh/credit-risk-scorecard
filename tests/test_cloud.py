"""The cloud runner sends only the locked settings and joins scores for the same people."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

CLOUD = Path(__file__).parents[1] / "cloud"
PROTOCOL = {
    "features": {"selected_features": ["a", "b"]},
    "blend": {"weights": {"lgbm": 0.6, "catboost": 0.0, "network": 0.4}},
    "models": {
        "lgbm": {"config": {"num_leaves": 31}, "seeds": [42], "n_estimators_for_refit": 100},
        "catboost": {"config": {}, "seeds": [42], "n_estimators_for_refit": 100},
        "network": {"config": {"width": 8}, "seeds": [42, 43], "n_estimators_for_refit": 6},
    },
}


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, CLOUD / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_job_carries_only_locked_settings_and_compiles() -> None:
    send = load("send")
    values = send.settings(["lgbm", "catboost"], "cpu", PROTOCOL)
    assert values["columns"] == ["a", "b"]
    assert list(values["models"]) == ["lgbm"]  # no weight in the blend, so not trained
    assert list(send.settings([], "cuda", PROTOCOL)["models"]) == ["lgbm", "network"]
    for job in ("refit", "tables", "contest", "practice"):
        compile(send.script(job, values), job, "exec")


def test_scores_for_different_people_are_not_joined(tmp_path: Path) -> None:
    collect = load("collect")
    ids: dict[str, Any] = {f"id_{p}": np.arange(3) for p in ("train", "cal", "test")}
    np.savez(tmp_path / "a.npz", test_lgbm=np.zeros(3), **ids)
    np.savez(tmp_path / "b.npz", test_network=np.ones(3), **ids)
    files = [tmp_path / "a.npz", tmp_path / "b.npz"]
    assert collect.join(files, tmp_path / "all.npz") == ["lgbm", "network"]
    np.savez(tmp_path / "b.npz", test_network=np.ones(3), **{**ids, "id_cal": np.arange(3) + 1})
    with pytest.raises(SystemExit, match="id_cal"):
        collect.join(files, tmp_path / "all.npz")


def test_dropped_groups_leave_the_locked_column_list() -> None:
    info = {"names": ["a", "x", "b"], "families": {"cross_ratios": ["x"], "rates": ["b"]}}
    out = load("lock").chosen_columns(info, ["cross_ratios"])
    assert out["selected_features"] == ["a", "b"] and out["n_selected_features"] == 2
    assert "cross_ratios" not in out["kept_families"] and "rates" in out["kept_families"]

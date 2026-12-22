"""Fix the final choice in writing, from the practice scores of the train part.

    python cloud/lock.py cloud/out/practice

The folder holds oof_<model>.npy and cv_<model>.json for every candidate. Writes
reports/full_protocol.json. Commit and push that file before the test part is scored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import finalists
from credit_risk_scorecard import model as M
from credit_risk_scorecard import tune_v2 as T
from credit_risk_scorecard.config import DATA_DIR
from credit_risk_scorecard.new_families import NEW_FAMILIES, train_folds

HERE = Path(__file__).parent


def chosen_columns(info: dict[str, Any], dropped: list[str]) -> dict[str, Any]:
    """The column list that every model used, in order."""
    gone = {c for group in dropped for c in info["families"][group]}
    names = [n for n in info["names"] if n not in gone]
    return {
        "kept_families": [f for f in (*FF.ALL_FAMILIES, *NEW_FAMILIES) if f not in dropped],
        "dropped_families": dropped,
        "pruning": {"kept": False},
        "n_selected_features": len(names),
        "selected_features": names,
        "feature_hash": T.feature_hash(names),
    }


def main(folder: Path) -> None:
    plan = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    info = json.loads((FF.FEATURES_DIR / "all_parts.json").read_text(encoding="utf-8"))
    applications = pd.read_csv(DATA_DIR / "application_train.csv")
    ids, y, fold = train_folds(applications)
    results = {}
    for kind, m in plan["models"].items():
        r = json.loads((folder / f"cv_{kind}.json").read_text(encoding="utf-8"))
        if r["config"] != m["config"] or r["seeds"] != m["seeds"]:
            raise SystemExit(f"{kind} was trained with other settings than cloud/models.json")
        results[kind] = {**r, "oof": np.load(folder / f"oof_{kind}.npy")}
    v2 = json.loads((M.REPORTS_DIR / "v2_protocol.json").read_text(encoding="utf-8"))
    columns = chosen_columns(info, plan["dropped_groups"])
    p = finalists.lock(results, columns, y, ids, fold, FF.FEATURES_DIR, M.REPORTS_DIR, v2)
    for kind, r in results.items():
        print(f"{kind:8s} {r['cv_roc_auc_mean']:.5f}")
    print("blend", p["blend"]["weights"], round(p["cv_results"]["blend"]["cv_roc_auc_mean"], 5))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import age_fix as A

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    "num__AMT_CREDIT",
    "num__DAYS_BIRTH",
    "gap_ext_source_1",
    "AF_N_ADULTS",
    "cat__NAME_FAMILY_STATUS_Widow",
    "freq__NAME_TYPE_SUITE",
]


def people(n: int = 6000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    bands = rng.choice(["20-29", "30-44", "45-59", "60+"], n)
    y = (rng.random(n) < 0.1).astype(int)
    score = rng.normal(size=n) + y + (bands == "20-29") * 1.0
    return bands, y, score


def test_protected_columns_are_taken_out_and_the_rest_stay() -> None:
    assert A.without_family(A.without_age(COLUMNS)) == ["num__AMT_CREDIT"]
    assert len(A.without_age(COLUMNS)) == 4


def test_every_listed_column_is_in_the_locked_model_and_none_is_left_after() -> None:
    text = (ROOT / "reports" / "full_protocol.json").read_text(encoding="utf-8")
    locked = json.loads(text)["features"]["selected_features"]
    listed = {*A.OPEN_AGE_COLUMNS, *A.HIDDEN_AGE_COLUMNS, *A.FAMILY_COLUMNS}
    assert listed <= set(locked)
    left = A.without_family(A.without_age(locked))
    assert not listed & set(left)
    age_words = [c for c in left if "BIRTH" in c or c.endswith("_AGE") or "FAMILY" in c]
    assert age_words == ["num__OWN_CAR_AGE"]  # the age of the car


def test_compare_finds_a_rate_that_passes_and_keeps_the_first_model_as_the_base() -> None:
    bands, y, score = people()
    fair = score - (bands == "20-29") * 1.0
    parts = {"cal": bands, "test": bands}
    models = {"before": {"cal": score, "test": score}, "after": {"cal": fair, "test": fair}}
    out = A.compare(y, parts, models, n_boot=20)
    assert not out["rules"]["before"]["passes"]
    assert out["rules"]["before_fewer_declines"]["rate"] < A.START_RATE
    assert out["rules"]["after"]["passes"] and "after_fewer_declines" not in out["rules"]
    assert set(out["roc_auc_drop_interval"]) == {"after"}
    assert A.rate_used(out, "after") == A.START_RATE
    assert A.rate_used(out, "before") < A.START_RATE


def test_no_rate_passes_when_one_group_is_always_declined_first() -> None:
    bands, _, _ = people()
    assert A.first_rate_that_passes((bands == "20-29").astype(float), bands) is None


def test_load_lines_the_scores_up_by_person(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "features").mkdir()
    np.savez(tmp_path / "features" / "x.npz", id_test=[3, 1], test_lgbm=[0.3, 0.1])
    monkeypatch.setattr(A, "DATA_DIR", tmp_path)
    assert A.load("x.npz", {"test": np.array([1, 3])})["test"].tolist() == [0.1, 0.3]


class FakeBooster:
    """Pushes the risk up through the first column only."""

    def predict(self, X: np.ndarray, pred_contrib: bool) -> np.ndarray:
        assert pred_contrib
        out = np.zeros((len(X), X.shape[1] + 1))
        out[:, 0] = 1.0
        return out


def test_explain_gives_plain_reasons_and_stops_at_a_code_name() -> None:
    X, ids, score = np.ones((3, 2)), np.array([7, 8, 9]), np.array([0.1, 0.5, 0.9])
    middle = np.zeros(2)
    named = ["num__AMT_CREDIT", "num__AMT_ANNUITY"]
    out = A.explain(FakeBooster(), X, ids, score, 0.5, named, middle)
    assert out["SK_ID_CURR"].tolist() == [8, 9]
    assert out.loc[0, "reason_1"] == "Loan amount is higher than for the typical applicant"
    with pytest.raises(ValueError, match="plain words"):
        A.explain(FakeBooster(), X, ids, score, 0.5, ["BF_SECRET", "num__AMT_CREDIT"], middle)


def test_main_reads_the_saved_scores_and_writes_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "data" / "features"
    folder.mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "full_protocol.json").write_text(
        json.dumps({"features": {"selected_features": COLUMNS}}), encoding="utf-8"
    )
    bands, y, score = people(4000)
    birth = pd.Series(bands).map({"20-29": -9000, "30-44": -13000, "45-59": -18000, "60+": -23000})
    ids = np.arange(4000)
    pd.DataFrame({"SK_ID_CURR": ids, "DAYS_BIRTH": birth}).to_csv(
        tmp_path / "data" / "application_train.csv", index=False
    )
    halves = {"cal": ids[:2000], "test": ids[2000:]}
    for part, use in halves.items():
        rows = pd.DataFrame({"SK_ID_CURR": use, "TARGET": y[use]})
        target = (folder / f"full_scores_{part}.parquet").as_posix()
        duckdb.sql(f"COPY (SELECT * FROM rows) TO '{target}'")
        assert len(rows) == 2000
    saved = {f"id_{k}": v for k, v in halves.items()}
    saved |= {f"{k}_lgbm": score[v] for k, v in halves.items()}
    for name in A.SCORES.values():
        np.savez(folder / name, **saved)  # type: ignore[arg-type]
    monkeypatch.setattr(A, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(A, "ROOT", tmp_path)
    monkeypatch.setattr(A, "N_BOOT", 5)
    A.main()
    out = json.loads((tmp_path / "reports" / "age_fix.json").read_text(encoding="utf-8"))
    assert out["columns_removed"]["family"] == 3
    assert out["rules"]["before"]["lowest_group"] == "20-29"

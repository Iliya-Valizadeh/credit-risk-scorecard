from __future__ import annotations

import csv
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from credit_risk_scorecard import age_fix as A
from credit_risk_scorecard import control_pack as P
from credit_risk_scorecard import control_tests as C

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = ["num__DAYS_BIRTH", "gap_ext_source_2", "cat__NAME_FAMILY_STATUS_Widow"]
COLUMNS = ["num__AMT_CREDIT", *PROTECTED]


def made_up_people(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.3, n)
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "y": (rng.random(n) < p).astype(int),
            "pd": p,
            "score": p,
            "gender": rng.choice(["F", "M"], n),
            "days_birth": rng.integers(-25000, -7500, n),
        }
    )


def test_verdict_reads_the_limit_from_the_right_side() -> None:
    by_id = {c.id: c for c in C.CONTROLS}
    assert C.verdict(by_id["M2"], 1.0) == "Pass" and C.verdict(by_id["M2"], 1.01) == "Fail"
    assert C.verdict(by_id["F3"], 80) == "Pass" and C.verdict(by_id["F3"], 79.9) == "Fail"
    assert C.verdict(by_id["S1"], None) == "Can't test"


def test_every_control_that_can_fail_here_has_an_issue_written() -> None:
    saved = json.loads((ROOT / "reports" / "control_tests.json").read_text(encoding="utf-8"))
    failed = {r["id"] for r in saved["first"] if r["result"] != "Pass"}
    assert failed == set(P.ISSUES)


def test_protected_inputs_are_found() -> None:
    assert C.protected_inputs([*COLUMNS, "cat__CODE_GENDER_M"]) == [
        *PROTECTED,
        "cat__CODE_GENDER_M",
    ]


def test_reason_checks_count_people_and_not_reasons() -> None:
    frame = pd.DataFrame(
        {
            "feature_1": ["AMT_CREDIT", "BF_ODD_THING", "DAYS_BIRTH", ""],
            "reason_1": ["Loan amount is higher", "Bf odd thing is higher", "Age is lower", ""],
            "feature_2": ["", "BF_ODD_THING", "CNT_CHILDREN", ""],
            "reason_2": ["", "Bf odd thing is higher", "Children is higher", ""],
        }
    )
    assert C.reason_checks(frame) == {"R1": 1.0, "R2": 1.0, "R3": 1.0}


def test_score_checks_are_small_for_a_true_model() -> None:
    out = C.score_checks(made_up_people(40_000), 0.25)
    assert out["M2"] < 0.5 and out["M3"] < 2 and out["F2"] > 90


def test_hours_and_blank_lines() -> None:
    assert C.hours_between("2026-12-22T01:00:00+00:00", "2026-12-22T02:30:00+00:00") == 1.5
    assert C.blank_lines({"a": "yes", "b": "", "c": "None yet"}) == 2


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Small made-up copies of every file the two rounds read."""
    reports, features = tmp_path / "reports", tmp_path / "data" / "features"
    reports.mkdir()
    features.mkdir(parents=True)
    cal, test = made_up_people(4000, 1), made_up_people(4000, 2)
    test["id"] += 4000
    both = pd.concat([cal, test])
    pd.DataFrame(
        {"SK_ID_CURR": both["id"], "CODE_GENDER": both["gender"], "DAYS_BIRTH": both["days_birth"]}
    ).to_csv(tmp_path / "data" / "application_train.csv", index=False)
    for name, part in (("cal", cal), ("test", test)):
        rows = pd.DataFrame({"SK_ID_CURR": part["id"], "TARGET": part["y"], "full_pd": part["pd"]})
        assert len(rows)
        target = (features / f"full_scores_{name}.parquet").as_posix()
        duckdb.sql(f"COPY (SELECT * FROM rows) TO '{target}'")
    target = (features / "full_app_ratios.parquet").as_posix()
    duckdb.sql(f"COPY (SELECT 5.0 AS AF_BIRTH_MINUS_EMPLOYED) TO '{target}'")
    np.savez(
        features / A.SCORES[P.FIXED],
        id_cal=cal["id"], id_test=test["id"], cal_lgbm=cal["score"], test_lgbm=test["score"],
    )  # fmt: skip
    codes = {f"feature_{i}": "AMT_CREDIT" for i in (1, 2, 3)}
    words = {f"reason_{i}": "Loan amount is higher" for i in (1, 2, 3)}
    given = pd.DataFrame({"SK_ID_CURR": test["id"], **codes, **words})
    given.to_csv(features / "no_age_family_reasons.csv", index=False)
    given.to_csv(reports / "reason_codes_full.csv", index=False)
    ages = [{"group": g, "approval_rate": r} for g, r in (("20-29", 0.7), ("60+", 0.9))]
    rule = {"rate": 0.2, "declined": 0.2, "bad_rate_among_approved": 0.04, "by_age": ages}
    rule |= {"lowest_ratio": 0.7}
    files = {
        "full_protocol": {
            "features": {"selected_features": COLUMNS},
            "written_at_utc": "2026-12-22T01:00:00+00:00",
        },
        "full_final": {"scored_at_utc": "2026-12-22T02:00:00+00:00"},
        "model_record": {"Model ID": "X", "Reviewer": "None"},
        "age_fix": {
            "rule_saved_at": "2026-12-23T01:00:00+00:00",
            "scored_at": "2026-12-23T02:00:00+00:00",
            "roc_auc": {"before": 0.8, P.FIXED: 0.79},
            "rules": {
                "before": rule,
                P.FIXED: rule,
                f"{P.FIXED}_fewer_declines": {**rule, "rate": 0.1, "lowest_ratio": 0.81},
            },
        },
    }
    for name, body in files.items():
        (reports / f"{name}.json").write_text(json.dumps(body), encoding="utf-8")
    monkeypatch.setattr(C, "REPORTS", reports)
    monkeypatch.setattr(C, "RECORD", reports / "model_record.json")
    monkeypatch.setattr(C, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(A, "DATA_DIR", tmp_path / "data")
    return reports


def test_both_rounds_and_the_pack(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from openpyxl import load_workbook
    from pptx import Presentation

    path = workspace / "control_tests.json"
    first = C.save("first", C.first_round(), path)
    second = C.save("second", C.second_round(), path)
    results = [{r["id"]: r["result"] for r in rows} for rows in (first, second)]
    assert results[0]["F1"] == "Fail" and results[1]["F1"] == "Pass"
    assert results[1]["S1"] == "Can't test" and results[1]["G2"] == "Fail"
    with path.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2 * len(C.CONTROLS)

    # A real result for every control that has an issue, so the pack has something to say.
    saved = json.loads(path.read_text(encoding="utf-8"))
    for row in saved["first"]:
        row["result"] = "Can't test" if row["id"] == "S1" else (
            "Fail" if row["id"] in P.ISSUES else "Pass")  # fmt: skip
    for row in saved["second"]:
        if row["id"] not in P.ISSUES:
            row["result"] = "Pass"
    saved["second"][0]["result"] = "Fail"
    path.write_text(json.dumps(saved), encoding="utf-8")
    P.main(workspace)
    assert P.new_failures(saved) == ["D1"]
    log = P.issue_log(saved)
    assert [r["Severity"] for r in log] == sorted(
        (r["Severity"] for r in log), key=lambda s: P.ORDER[s]
    )
    assert {r["Control"] for r in log if r["Status"] == "Open"} >= {"G2", "S1"}
    summary = json.loads((workspace / "control_summary.json").read_text(encoding="utf-8"))
    assert summary["controls"] == len(C.CONTROLS) and summary["failed_before"] == 6
    book = load_workbook(workspace / "control_pack.xlsx")
    assert book.sheetnames == ["Tests", "Issues", "Approval by age", "Model record"]
    assert str(book["Tests"]["G8"].value).startswith("=IF(")
    assert len(book["Approval by age"]._charts[0].series) == 2
    deck = Presentation(str(workspace / "control_pack.pptx"))
    titles = [s.shapes.title.text for s in deck.slides if s.shapes.title is not None]
    assert len(titles) == 4 and titles[2].startswith("Taking age out did not close the gap")
    assert P.gap_title([("a", 0.7), ("b", 0.85)]).endswith("from 70% to 85%")


def test_main_asks_which_round(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="first or second"):
        C.main([])
    monkeypatch.setattr(C, "RESULT", tmp_path / "r.json")
    monkeypatch.setattr(C, "first_round", lambda: {c.id: 0.0 for c in C.CONTROLS})
    C.main(["first"])

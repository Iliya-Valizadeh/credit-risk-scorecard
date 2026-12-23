"""Test the controls on the final model the way a bank's second line would.

Each control is one question with a limit and an official source behind it. A control
passes, fails, or can't be tested with this data. The first round tests the final model as
it was published. The second round tests the model again after the fixes.

The limits come from earlier files in this repo where one existed (the 80% line, the 0.762
floor and the one-point gap were all there before this test was written). The rest are zero,
because no applicant should be missing a score or a readable reason.

    python -m credit_risk_scorecard.control_tests first     # the model as published
    python -m credit_risk_scorecard.control_tests second    # after the fixes

Needs the Kaggle data and the saved scores. `control_pack.py` turns the result into an
Excel workbook and slides, and needs neither.
"""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from . import age_fix as A
from . import reason_codes as R
from .bank_report import fairness_at_cutoff
from .config import DATA_DIR, ROOT
from .fairness import age_band
from .rate_leak import calibration_bins

REPORTS = ROOT / "reports"
RESULT = REPORTS / "control_tests.json"
RECORD = REPORTS / "model_record.json"

E23 = "OSFI E-23, principle "
RIGHTS = "Canadian Human Rights Act, protected grounds"
CLEAR = "FCAC, information must be clear, simple and not misleading"


@dataclass(frozen=True)
class Control:
    """One question about the model. `at_most` says which side of the limit is a pass."""

    id: str
    area: str
    question: str
    unit: str
    limit: float
    at_most: bool
    source: str


CONTROLS = (
    Control("D1", "Data", "Applicants with no score or more than one", "people", 0, True,
            E23 + "3.2"),
    Control("D2", "Data", "Fake job lengths (365,243 days) left in the data", "people", 0, True,
            E23 + "3.2"),
    Control("M1", "Model", "Ranks risk at least as well as the floor (ROC-AUC)", "", 0.762, False,
            E23 + "3.6"),
    Control("M2", "Model", "Gap between predicted and real default rate", "points", 1, True,
            E23 + "3.3"),
    Control("M3", "Model", "Largest such gap in any tenth of applicants", "points", 1, True,
            E23 + "3.3"),
    Control("M4", "Model", "Largest such gap for any gender or age group", "points", 1, True,
            E23 + "3.3"),
    Control("F1", "Fairness", "Inputs that hold age, gender, marital or family status", "inputs",
            0, True, RIGHTS),
    Control("F2", "Fairness", "Lowest approval rate of any gender against the highest", "%", 80,
            False, "Common 80% line"),
    Control("F3", "Fairness", "Lowest approval rate of any age group against the highest", "%", 80,
            False, "Common 80% line"),
    Control("R1", "Reasons", "Declined people with no reason", "people", 0, True, CLEAR),
    Control("R2", "Reasons", "Declined people with a reason in computer code", "people", 0, True,
            CLEAR),
    Control("R3", "Reasons", "Declined people with a reason built from a protected ground",
            "people", 0, True, RIGHTS),
    Control("G1", "Governance", "Hours between saving the choice and scoring the test", "hours", 0,
            False, E23 + "3.4"),
    Control("G2", "Governance", "Blank lines in the model record", "lines", 0, True,
            "OSFI E-23, appendix 1"),
    Control("S1", "Monitoring", "Later time periods the model was tested on", "periods", 1, False,
            E23 + "3.6"),
)  # fmt: skip


def verdict(control: Control, value: float | None) -> str:
    if value is None:
        return "Can't test"
    good = value <= control.limit if control.at_most else value >= control.limit
    return "Pass" if good else "Fail"


def protected_inputs(columns: Sequence[str]) -> list[str]:
    """The inputs that hold age, gender, marital status or family status."""
    kept = set(A.without_family(A.without_age(list(columns))))
    return [c for c in columns if c not in kept or "GENDER" in c]


def reason_checks(reasons: pd.DataFrame) -> dict[str, float]:
    """People with no reason, with an unreadable one, and with one from a protected ground."""
    codes = reasons[[c for c in reasons if str(c).startswith("feature_")]].fillna("")
    texts = reasons[[c for c in reasons if str(c).startswith("reason_")]].fillna("")
    protected = {R.bare(c) for c in (*A.OPEN_AGE_COLUMNS, *A.HIDDEN_AGE_COLUMNS)}

    def is_protected(code: str) -> bool:
        return code in protected or A.shows_family(code) or A.shows_family(f"num__{code}")

    raw = pd.DataFrame(
        {
            i: [t.startswith(R.humanize(c)) for c, t in zip(codes[c_], texts[t_], strict=True)]
            for i, (c_, t_) in enumerate(zip(codes, texts, strict=True))
        }
    ) & (codes.to_numpy() != "")
    return {
        "R1": float((codes == "").all(axis=1).sum()),
        "R2": float(raw.any(axis=1).sum()),
        "R3": float(codes.map(is_protected).any(axis=1).sum()),
    }


def score_checks(people: pd.DataFrame, cutoff: float) -> dict[str, float]:
    """Ranking, risk level and group results. Needs y, pd, score, gender and days_birth."""
    y = people["y"].to_numpy(dtype=int)
    p = people["pd"].to_numpy(dtype=float)
    declined = people["score"].to_numpy() >= cutoff
    known = people["gender"].isin(["F", "M"])
    groups = [
        people[known].groupby("gender")[["y", "pd"]].mean(),
        people.groupby(age_band(people["days_birth"]))[["y", "pd"]].mean(),
    ]
    tables = fairness_at_cutoff(
        people["gender"].to_numpy(), people["days_birth"].to_numpy(), y, declined
    )
    return {
        "M1": float(roc_auc_score(y, people["score"])),
        "M2": 100 * abs(float(p.mean() - y.mean())),
        "M3": 100 * max(abs(b["predicted"] - b["observed"]) for b in calibration_bins(y, p)),
        "M4": 100 * max(float((g["y"] - g["pd"]).abs().max()) for g in groups),
        "F2": 100 * float(tables["gender"]["adverse_impact_ratio"].min()),
        "F3": 100 * float(tables["age_band"]["adverse_impact_ratio"].min()),
    }


def hours_between(saved: str, scored: str) -> float:
    gap = datetime.fromisoformat(scored) - datetime.fromisoformat(saved)
    return gap.total_seconds() / 3600


def blank_lines(record: dict[str, str]) -> float:
    return float(sum(not v or v.startswith("None") for v in record.values()))


def table(values: dict[str, float | None]) -> list[dict[str, Any]]:
    """One row per control, in order. A control with no value can't be tested."""
    return [
        {"id": c.id, "value": values.get(c.id), "result": verdict(c, values.get(c.id))}
        for c in CONTROLS
    ]


def load_people(part: str) -> pd.DataFrame:
    path = (DATA_DIR / "features" / f"full_scores_{part}.parquet").as_posix()
    raw = (DATA_DIR / "application_train.csv").as_posix()
    with duckdb.connect() as con:
        return con.execute(
            "SELECT s.SK_ID_CURR AS id, s.TARGET AS y, s.full_pd AS pd, s.full_pd AS score, "
            "a.CODE_GENDER AS gender, a.DAYS_BIRTH AS days_birth "
            f"FROM '{path}' s JOIN '{raw}' a USING (SK_ID_CURR) ORDER BY 1"
        ).df()


def fake_job_lengths() -> float:
    path = (DATA_DIR / "features" / "full_app_ratios.parquet").as_posix()
    with duckdb.connect() as con:
        row = con.execute(
            f"SELECT count(*) FILTER (WHERE abs(AF_BIRTH_MINUS_EMPLOYED) > 300000) FROM '{path}'"
        ).fetchone()
    assert row is not None
    return float(row[0])


def both_rounds(values: dict[str, float | None], people: pd.DataFrame) -> dict[str, float | None]:
    """The checks that read the same files in both rounds."""
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    return {
        "D1": float(people["id"].duplicated().sum() + people["pd"].isna().sum()),
        "D2": fake_job_lengths(),
        "G2": blank_lines(record),
        "S1": None,
        **values,
    }


def first_round() -> dict[str, float | None]:
    protocol = json.loads((REPORTS / "full_protocol.json").read_text(encoding="utf-8"))
    final = json.loads((REPORTS / "full_final.json").read_text(encoding="utf-8"))
    people, cal = load_people("test"), load_people("cal")
    cutoff = float(np.quantile(cal["score"], 1 - A.START_RATE))
    reasons = pd.read_csv(REPORTS / "reason_codes_full.csv", keep_default_na=False)
    return both_rounds(
        {
            **score_checks(people, cutoff),
            **reason_checks(reasons),
            "F1": float(len(protected_inputs(protocol["features"]["selected_features"]))),
            "G1": hours_between(protocol["written_at_utc"], final["scored_at_utc"]),
        },
        people,
    )


def second_round() -> dict[str, float | None]:
    """The model without protected inputs, at the decline rate `age_fix.py` settled on."""
    fix = json.loads((REPORTS / "age_fix.json").read_text(encoding="utf-8"))
    protocol = json.loads((REPORTS / "full_protocol.json").read_text(encoding="utf-8"))
    name = "without_age_and_family"
    people, cal = load_people("test"), load_people("cal")
    ids = {"test": people["id"].to_numpy(), "cal": cal["id"].to_numpy()}
    score = A.load(A.SCORES[name], ids)
    level = IsotonicRegression(out_of_bounds="clip").fit(score["cal"], cal["y"])
    people["score"], people["pd"] = score["test"], level.predict(score["test"])
    cutoff = float(np.quantile(score["cal"], 1 - A.rate_used(fix, name)))
    reasons = pd.read_csv(DATA_DIR / "features" / "no_age_family_reasons.csv")
    declined = people.loc[people["score"] >= cutoff, "id"]
    given = reasons.set_index("SK_ID_CURR").reindex(declined)
    columns = A.without_family(A.without_age(protocol["features"]["selected_features"]))
    return both_rounds(
        {
            **score_checks(people, cutoff),
            **reason_checks(given),
            "F1": float(len(protected_inputs(columns))),
            "G1": hours_between(fix["rule_saved_at"], fix["scored_at"]),
        },
        people,
    )


def save(
    name: str, values: dict[str, float | None], path: Path | None = None
) -> list[dict[str, Any]]:
    """Write one round next to the other, plus a flat table for a dashboard tool."""
    path = path or RESULT
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = table(values)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(["round", "id", "area", "question", "value", "unit", "limit", "result",
                      "source"])  # fmt: skip
        for round_, rows in data.items():
            for c, row in zip(CONTROLS, rows, strict=True):
                shown = "" if row["value"] is None else round(row["value"], 3)
                out.writerow([round_, c.id, c.area, c.question, shown, c.unit, c.limit,
                              row["result"], c.source])  # fmt: skip
    return table(values)


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in (["first"], ["second"]):
        raise SystemExit("say which round: first or second")
    rounds = {"first": first_round, "second": second_round}
    for control, row in zip(CONTROLS, save(args[0], rounds[args[0]]()), strict=True):
        shown = "" if row["value"] is None else f"{row['value']:g}"
        print(f"{row['result']:<11}{control.id}  {control.question}: {shown} {control.unit}")


if __name__ == "__main__":
    main()

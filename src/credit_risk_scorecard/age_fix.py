"""Can the age gap be closed, and what does closing it cost?

The final model approves people aged 20 to 29 at 73% of the rate of the best-treated age
group. The common line for a closer look is 80%. This check tries fixes and says before
any new model has given a result what counts as a pass.

The rule:
  1. Pass means every age group is approved at 80% or more of the best group's rate.
  2. Fix one takes out every input that holds age and keeps the 20% decline rate.
  3. Fix two also takes out marital and family status, which Canadian human rights law
     protects as well.
  4. Each model is also tried with fewer declines. The rate steps down from 20% one point
     at a time and stops at the first one that passes on the calibration part. No outcome
     is used for that.
  5. The test part then shows the pass or fail and the cost in bad loans, once per fix.
  6. No group gets its own cutoff. Treating people by age is the problem, not the fix.

Six of the inputs hide age. A helper model guesses each outside credit score from the
application form, and the form has the birth date in it. The guess holds age, and so does
the gap between the guess and the real score.

The refit is the single LightGBM with the locked settings, so the "before" here is that
model too, not the blend. It runs on Kaggle:
`python cloud/send.py refit --models lgbm --without-age`, then the same with
`--without-family` added.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import evaluate as E
from . import reason_codes as R
from .bank_report import FOUR_FIFTHS, adverse_impact
from .config import DATA_DIR, ROOT
from .fairness import age_band
from .lean_v2 import reason_codes_for

OPEN_AGE_COLUMNS = (
    "num__DAYS_BIRTH",
    "AF_EMPLOYED_TO_BIRTH",
    "AF_BIRTH_MINUS_EMPLOYED",
    "AF_ID_TO_BIRTH",
    "AF_REG_TO_BIRTH",
    "AF_PHONE_TO_BIRTH",
    "AF_CAR_TO_BIRTH",
    "AF_INCOME_PER_AGE",
    "AF_CREDIT_PER_AGE",
    "AF_EXT_MEAN_X_AGE",
    "AF_EXT_MEAN_DIV_AGE",
    "AF_EXT1_DIV_AGE",
)
HIDDEN_AGE_COLUMNS = tuple(f"{kind}_ext_source_{i}" for i in (1, 2, 3) for kind in ("guess", "gap"))
FAMILY_COLUMNS = (
    "num__CNT_CHILDREN",
    "num__CNT_FAM_MEMBERS",
    "cat__NAME_INCOME_TYPE_Maternity leave",
    "AF_INCOME_PER_PERSON",
    "AF_INCOME_PER_CHILD",
    "AF_CHILDREN_RATIO",
    "AF_N_ADULTS",
    "AF_CREDIT_PER_PERSON",
    "AF_ANNUITY_PER_PERSON",
)
FAMILY_ANSWERS = ("NAME_FAMILY_STATUS", "NAME_TYPE_SUITE")  # the second names who came along
START_RATE = 0.20
STEP = 0.01
N_BOOT = 1000
RULE_SAVED_AT = "2026-12-23T20:15:46+00:00"  # commit 19293ff, before either model was trained
SCORES = {
    "before": "full_refit_scores.npz",
    "without_age": "no_age_scores.npz",
    "without_age_and_family": "no_age_family_scores.npz",
}


def without_age(columns: list[str]) -> list[str]:
    drop = {*OPEN_AGE_COLUMNS, *HIDDEN_AGE_COLUMNS}
    return [c for c in columns if c not in drop]


def shows_family(column: str) -> bool:
    """True if a column holds marital status, children or household size."""
    return column in FAMILY_COLUMNS or any(name in column for name in FAMILY_ANSWERS)


def without_family(columns: list[str]) -> list[str]:
    return [c for c in columns if not shows_family(c)]


def lowest_ratio(bands: np.ndarray, declined: np.ndarray) -> float:
    """The lowest approval rate of any age group, as a share of the highest."""
    table = adverse_impact(bands, np.zeros(len(bands)), declined)
    return float(table["adverse_impact_ratio"].min())


def first_rate_that_passes(score: np.ndarray, bands: np.ndarray) -> float | None:
    """The highest decline rate, in one-point steps from 20%, with no group under 80%."""
    for points in range(round(START_RATE / STEP), 0, -1):
        rate = points * STEP
        if lowest_ratio(bands, score >= np.quantile(score, 1 - rate)) >= FOUR_FIFTHS:
            return round(rate, 2)
    return None


def outcome(
    y: np.ndarray, bands: np.ndarray, declined: np.ndarray, n_boot: int = N_BOOT
) -> dict[str, Any]:
    """What one rule does on the test part, by age group and in total."""
    table = adverse_impact(bands, y, declined)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        draws.append(lowest_ratio(bands[i], declined[i]))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    lowest = table.loc[table["adverse_impact_ratio"].idxmin()]
    return {
        "declined": float(declined.mean()),
        "bad_rate_among_approved": float(y[~declined].mean()),
        "bad_loans_caught": float(declined[y == 1].mean()),
        "lowest_ratio": float(lowest["adverse_impact_ratio"]),
        "lowest_ratio_interval": [float(lo), float(hi)],
        "lowest_group": str(lowest["group"]),
        "passes": bool(lowest["adverse_impact_ratio"] >= FOUR_FIFTHS),
        "by_age": table.to_dict(orient="records"),
    }


def compare(
    y: np.ndarray,
    bands: dict[str, np.ndarray],
    models: dict[str, dict[str, np.ndarray]],
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Every rule on the same people. The first model is the one the others are held against.

    Bands and the scores of each model come as {"cal": ..., "test": ...}.
    """
    rules: dict[str, Any] = {}
    for name, score in models.items():
        fewer = first_rate_that_passes(score["cal"], bands["cal"])
        rates = {name: START_RATE, f"{name}_fewer_declines": fewer}
        for rule, rate in rates.items():
            if rate is None or (rule != name and rate == START_RATE):
                continue
            cutoff = float(np.quantile(score["cal"], 1 - rate))
            declined = score["test"] >= cutoff
            rules[rule] = {"rate": rate, **outcome(y, bands["test"], declined, n_boot)}
    first = next(iter(models))
    tests = {name: score["test"] for name, score in models.items()}
    drops = {
        name: E.bootstrap_ci(y, {first: tests[first], name: s}, n_boot=n_boot, diff=(first, name))[
            "diff"
        ]
        for name, s in tests.items()
        if name != first
    }
    return {
        "roc_auc": {k: float(roc_auc_score(y, v)) for k, v in tests.items()},
        "roc_auc_drop_interval": drops,
        "rules": rules,
    }


def load(name: str, ids: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The LightGBM scores of one refit, lined up by applicant id."""
    z = np.load(DATA_DIR / "features" / name)
    out = {}
    for part, wanted in ids.items():
        at = {int(i): k for k, i in enumerate(z[f"id_{part}"])}
        out[part] = np.asarray(z[f"{part}_lgbm"], dtype=float)[[at[int(i)] for i in wanted]]
    return out


def rate_used(out: dict[str, Any], name: str) -> float:
    """The decline rate the rule settled on for one model."""
    rules = out["rules"]
    return float(rules.get(f"{name}_fewer_declines", rules[name])["rate"])


def explain(
    booster: Any,
    X: np.ndarray,
    ids: np.ndarray,
    score: np.ndarray,
    cutoff: float,
    columns: list[str],
    medians: np.ndarray,
) -> pd.DataFrame:
    """Three plain reasons for everyone declined. Stops if a reason has no plain words."""
    out = reason_codes_for(booster, X, ids, score, score >= cutoff, columns, medians)
    given = {f for i in (1, 2, 3) for f in out[f"feature_{i}"] if f}
    silent = sorted(f for f in given if not R.has_label(f))
    if silent:
        raise ValueError(f"write plain words in reason_codes.py for: {', '.join(silent)}")
    return out


def main() -> None:
    folder = DATA_DIR / "features"
    raw = (DATA_DIR / "application_train.csv").as_posix()
    ids, bands, y = {}, {}, np.array([])
    with duckdb.connect() as con:
        for part in ("cal", "test"):
            path = (folder / f"full_scores_{part}.parquet").as_posix()
            rows = con.execute(
                f"SELECT s.SK_ID_CURR, s.TARGET, a.DAYS_BIRTH FROM '{path}' s "
                f"JOIN '{raw}' a USING (SK_ID_CURR) ORDER BY 1"
            ).fetchnumpy()
            ids[part] = np.asarray(rows["SK_ID_CURR"])
            bands[part] = age_band(pd.Series(np.asarray(rows["DAYS_BIRTH"]))).to_numpy()
            y = np.asarray(rows["TARGET"], dtype=int)
    protocol = json.loads((ROOT / "reports" / "full_protocol.json").read_text(encoding="utf-8"))
    columns = protocol["features"]["selected_features"]
    out = {
        "rule_saved_at": RULE_SAVED_AT,
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "columns_removed": {
            "open_age": len(OPEN_AGE_COLUMNS),
            "hidden_age": len(HIDDEN_AGE_COLUMNS),
            "family": len(columns) - len(without_family(columns)),
        },
        **compare(y, bands, {name: load(file, ids) for name, file in SCORES.items()}),
    }
    write(out, ROOT / "reports" / "age_fix.json")


def write(out: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, rule in out["rules"].items():
        print(
            f"{name:<38} declines {rule['declined']:.1%}, lowest ratio {rule['lowest_ratio']:.3f} "
            f"({rule['lowest_group']}), bad loans {rule['bad_rate_among_approved']:.2%}"
        )


if __name__ == "__main__":
    main()

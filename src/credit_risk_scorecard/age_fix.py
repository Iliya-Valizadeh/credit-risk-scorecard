"""Can the age gap be closed, and what does closing it cost?

The final model approves people aged 20 to 29 at 73% of the rate of the best-treated age
group. The common line for a closer look is 80%. This check tries two fixes and says
before the run what counts as a pass.

The rule, written before the new model was trained:
  1. Pass means every age group is approved at 80% or more of the best group's rate.
  2. Fix one takes out every input that holds age and keeps the 20% decline rate.
  3. Fix two also declines fewer people. It steps down from 20% one point at a time and
     stops at the first rate that passes on the calibration part. No outcome is used.
  4. The test part then shows the pass or fail and the cost in bad loans, once per fix.
  5. No group gets its own cutoff. Treating people by age is the problem, not the fix.

Three of the inputs hide age. A helper model guesses each outside credit score from the
application form, and the form has the birth date in it.

The refit is the single LightGBM with the locked settings, so the "before" here is that
model too, not the blend. It runs on Kaggle:
`python cloud/send.py refit --models lgbm --without-age`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import evaluate as E
from .bank_report import FOUR_FIFTHS, adverse_impact
from .config import DATA_DIR, ROOT
from .fairness import age_band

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
HIDDEN_AGE_COLUMNS = ("guess_ext_source_1", "guess_ext_source_2", "guess_ext_source_3")
START_RATE = 0.20
STEP = 0.01
N_BOOT = 1000


def without_age(columns: list[str]) -> list[str]:
    drop = {*OPEN_AGE_COLUMNS, *HIDDEN_AGE_COLUMNS}
    return [c for c in columns if c not in drop]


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
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Every rule on the same people. Scores and bands come as {"cal": ..., "test": ...}."""

    def at(score: dict[str, np.ndarray], rate: float) -> dict[str, Any]:
        cutoff = float(np.quantile(score["cal"], 1 - rate))
        return {"rate": rate, **outcome(y, bands["test"], score["test"] >= cutoff, n_boot)}

    rules = {"before": at(before, START_RATE), "without_age": at(after, START_RATE)}
    for name, score in (("before_fewer_declines", before), ("without_age_fewer_declines", after)):
        rate = first_rate_that_passes(score["cal"], bands["cal"])
        if rate is not None:
            rules[name] = at(score, rate)
    scores = {"before": before["test"], "without_age": after["test"]}
    return {
        "roc_auc": {k: float(roc_auc_score(y, v)) for k, v in scores.items()},
        "roc_auc_ci": E.bootstrap_ci(y, scores, n_boot=n_boot, diff=("before", "without_age")),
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
    before, after = load("full_refit_scores.npz", ids), load("no_age_scores.npz", ids)
    out = {
        "columns_removed": {"open": len(OPEN_AGE_COLUMNS), "hidden": len(HIDDEN_AGE_COLUMNS)},
        **compare(y, bands, before, after),
    }
    write(out, ROOT / "reports" / "age_fix.json")


def write(out: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for name, rule in out["rules"].items():
        print(
            f"{name:<28} declines {rule['declined']:.1%}, lowest ratio {rule['lowest_ratio']:.3f} "
            f"({rule['lowest_group']}), bad loans {rule['bad_rate_among_approved']:.2%}"
        )


if __name__ == "__main__":
    main()

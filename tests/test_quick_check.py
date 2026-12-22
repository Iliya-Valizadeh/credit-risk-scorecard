"""The quick check must find a real signal, reject noise, and never reward shuffled rows."""

from __future__ import annotations

import numpy as np
import pytest

from credit_risk_scorecard import quick_check as Q


@pytest.fixture(scope="module")
def data() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 6000
    old, new = rng.normal(size=(n, 3)), rng.normal(size=(n, 2))
    p = 1 / (1 + np.exp(-(-1.5 + old[:, 0] + 0.9 * new[:, 0])))
    y = (rng.random(n) < p).astype(int)
    fold = rng.permutation(np.arange(n) % 5)
    return {
        "old": old.astype(np.float32),
        "new": new.astype(np.float32),
        "noise": rng.normal(size=(n, 4)).astype(np.float32),
        "y": y,
        "fold": fold,
        "start": Q.base_scores(old.astype(np.float32), y, fold, feature_fraction=1.0),
    }


def test_real_columns_add_signal(data: dict[str, np.ndarray]) -> None:
    r = Q.check_group("new", data["new"], data["y"], data["fold"], data["start"])
    assert r.verdict == "adds signal"
    assert r.gain > 0.03 and all(g > 0 for g in r.fold_gain)
    assert r.shuffled_gain < r.gain / 10


def test_noise_is_not_kept_and_does_not_move_the_start(data: dict[str, np.ndarray]) -> None:
    lines: list[str] = []
    out = Q.check_groups(
        [("noise", data["noise"]), ("new", data["new"])],
        data["y"], data["fold"], data["start"], log=lines.append,
    )  # fmt: skip
    assert not out[0].keep
    direct = Q.check_group("new", data["new"], data["y"], data["fold"], data["start"])
    assert out[1].gain == pytest.approx(direct.gain)
    assert len(lines) == 2


def test_strict_check_gives_the_builder_no_check_rows(data: dict[str, np.ndarray]) -> None:
    y, fold, start = data["y"], data["fold"], data["start"]
    seen: list[tuple[set[int], set[int]]] = []

    def build(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seen.append((set(tr.tolist()), set(va.tolist())))
        return data["new"][tr], data["new"][va]

    r = Q.check_outcome_group("new", build, y, fold, start)
    assert len(seen) == 5 and all(not (tr & va) for tr, va in seen)
    same = Q.check_group("new", data["new"], y, fold, start)
    assert r.gain == pytest.approx(same.gain) and r.verdict == "adds signal"


@pytest.mark.parametrize(
    ("folds", "shuffled", "expected"),
    [
        ((0.002, 0.002, 0.002, 0.002, -0.0001), 0.0, "adds signal"),
        ((0.0005, 0.0005, 0.0005, 0.0005, 0.0005), 0.0, "small, confirm with a full run"),
        ((0.004, -0.001, -0.001, 0.001, -0.001), 0.0, "small, confirm with a full run"),
        ((0.0, 0.0, 0.0001, -0.0001, 0.0), 0.0, "adds nothing"),
        ((0.01, 0.01, 0.01, 0.01, 0.01), 0.006, "do not trust, shuffled rows gain too"),
    ],
)
def test_verdicts(folds: tuple[float, ...], shuffled: float, expected: str) -> None:
    r = Q.GroupCheck("g", 1, float(np.mean(folds)), folds, shuffled, 0.0, np.zeros(1))
    assert r.verdict == expected


def test_race_drops_a_clear_loser_early_and_keeps_a_close_one() -> None:
    table = {
        "best": [0.80, 0.80, 0.80, 0.80, 0.80],
        "close": [0.8005, 0.7995, 0.81, 0.81, 0.81],
        "bad": [0.78, 0.78, 0.99, 0.99, 0.99],
    }
    calls: list[tuple[str, int]] = []

    def evaluate(name: str, k: int) -> float:
        calls.append((name, k))
        return table[name][k]

    winner, scores = Q.race({n: n for n in table}, evaluate)
    assert winner == "close"
    assert len(scores["bad"]) == 2 and len(calls) == 12

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_risk_scorecard import reason_codes as RC


def test_labels_and_fallbacks() -> None:
    assert RC.label_for("num__EXT_SOURCE_2") == "Outside credit score 2"
    assert RC.label_for("num__SOME_NEW_FEATURE") == "Some new feature"
    assert RC.label_for("NAME_EDUCATION_TYPE") == "Education"
    assert RC.bare("cat__X_y") == "X_y"
    assert RC.humanize("num__A_B") == "A b"


def test_split_category_finds_the_longest_column_prefix() -> None:
    assert RC.split_category("cat__NAME_EDUCATION_TYPE_Secondary / secondary special") == (
        "Education",
        "Secondary / secondary special",
    )
    assert RC.split_category("num__AMT_CREDIT") is None
    col, level = RC.split_category("cat__UNKNOWN_COLUMN_a") or ("", "x")
    assert level == ""
    assert col


def test_describe_covers_each_case() -> None:
    assert (
        RC.describe("num__AMT_CREDIT", 2.0, 1.0)
        == "Loan amount is higher than for the typical applicant"
    )
    assert (
        RC.describe("num__AMT_CREDIT", 0.5, 1.0)
        == "Loan amount is lower than for the typical applicant"
    )
    assert (
        RC.describe("num__AMT_CREDIT", 1.0, 1.0) == "Loan amount counted against this application"
    )
    assert (
        RC.describe("num__CC_UTIL_MEAN", float("nan"), 1.0)
        == "Average credit card utilisation is not on file"
    )
    assert RC.describe("cat__OCCUPATION_TYPE_Laborers", 1.0, 0.0) == "Occupation: Laborers"
    assert RC.describe("cat__MYSTERY", 1.0, 0.0) == "Mystery"


def test_top_reasons_take_the_largest_positive_pushes_and_skip_zero_one_hots() -> None:
    names = ["num__EXT_SOURCE_1", "num__AMT_CREDIT", "cat__OCCUPATION_TYPE_Laborers", "num__X"]
    contrib = np.array([[0.5, 0.2, 0.9, -0.3], [-1.0, -0.1, -0.2, -0.3]])
    X = np.array([[-1.0, 3.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    out = RC.top_reasons(contrib, X, names, np.zeros(4), k=3)
    assert [f for f, _ in out[0]] == ["EXT_SOURCE_1", "AMT_CREDIT"]  # the 0 one-hot is skipped
    assert out[0][0][1].startswith("Outside credit score 1 is lower")
    assert out[1] == []
    frame = RC.reasons_frame(np.array([7, 8]), np.array([0.123456, 0.2]), out)
    assert frame.loc[0, "feature_1"] == "EXT_SOURCE_1" and frame.loc[1, "reason_1"] == ""
    assert frame.loc[0, "predicted_pd"] == 0.1235


def test_scorecard_reasons_rank_by_points_lost() -> None:
    points = np.array([[10.0, 5.0, 9.0], [10.0, 10.0, 10.0]])
    best = np.array([10.0, 10.0, 10.0])
    labels = [["a0", "a1"], ["b0", "b1"], ["c0", "c1"]]
    labels[2][1] = "MISSING"
    idx = np.array([[0, -1, 1], [0, 0, 0]])
    out = RC.scorecard_reasons(points, best, ["EXT_SOURCE_2", "B", "C"], labels, idx, k=3)
    assert out[0][0][0] == "B" and "not on file" in out[0][0][1] and "lost 5.0" in out[0][0][1]
    assert out[0][1][1].startswith("C: not on file")
    assert len(out[0]) == 2 and out[1] == []


def test_refresh_labels_swaps_only_the_code_words() -> None:
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2],
            "feature_1": ["loan_prev_mean", ""],
            "reason_1": ["Loan prev mean is higher than for the typical applicant", ""],
            "feature_2": ["AMT_CREDIT", "BF_UNKNOWN"],
            "reason_2": ["Loan amount is higher", "Bf unknown is lower"],
        }
    )
    out = RC.refresh_labels(frame)
    assert out.loc[0, "reason_1"].startswith("Average risk of the applicant's earlier loans")
    assert out["reason_2"].tolist() == ["Loan amount is higher", "Bf unknown is lower"]
    assert RC.has_label("cat__OCCUPATION_TYPE_Laborers") and not RC.has_label("BF_UNKNOWN")

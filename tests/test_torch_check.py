from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from credit_risk_scorecard import torch_check as T  # noqa: E402


def test_ece_is_zero_for_perfectly_calibrated_scores() -> None:
    y = np.array([0, 0, 0, 1] * 250)
    assert T.ece(y, np.full(len(y), 0.25)) == pytest.approx(0.0, abs=1e-9)


def test_ece_is_large_for_confidently_wrong_scores() -> None:
    y = np.zeros(1000, dtype=int)
    assert T.ece(y, np.full(1000, 0.9)) == pytest.approx(0.9, abs=1e-9)


def test_network_learns_a_simple_signal() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 6)).astype("float32")
    y = (X[:, 0] + 0.5 * rng.normal(size=4000) > 0).astype(int)
    net, epochs, val_auc = T.train_net(X[:3000], y[:3000], X[3000:], y[3000:], max_epochs=8)
    p = T.predict(net, X[3000:])
    assert val_auc > 0.8 and p.min() >= 0 and p.max() <= 1 and epochs <= 8


def test_boot_gap_interval_is_ordered_and_excludes_zero_for_a_better_model() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(0, 0.8, 2000)
    bad = rng.normal(0, 1, 2000)
    lo, hi = T.boot_gap(y, good, bad, n=60)
    assert lo < hi and lo > 0


def test_main_writes_the_markdown_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from credit_risk_scorecard import model as M
    from credit_risk_scorecard.synthetic import make_applicants

    df = make_applicants(n=1500, seed=3)
    monkeypatch.setattr(M, "load_frame", lambda from_db=False: df)
    monkeypatch.setattr(M, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(T, "BOOT", 20)
    T.main()
    text = (tmp_path / "torch_challenger.md").read_text(encoding="utf-8")
    assert "# PyTorch challenger" in text and "PyTorch network, isotonic calibrated" in text

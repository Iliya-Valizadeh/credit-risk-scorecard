"""Download the finished refit jobs and join their scores into data/features/.

python cloud/collect.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import finalists

HERE = Path(__file__).parent


def join(files: list[Path], target: Path) -> list[str]:
    """One file with every model. The people must be the same in all of them."""
    parts = [dict(np.load(f)) for f in files]
    joined: dict[str, np.ndarray] = {}
    for part in parts:
        for name, values in part.items():
            if name.startswith("id_") and not np.array_equal(joined.get(name, values), values):
                raise SystemExit(f"{name} differs between the jobs")
            joined[name] = values
    np.savez(target, **joined)  # type: ignore[arg-type]
    return sorted(k.removeprefix("test_") for k in joined if k.startswith("test_"))


def main() -> None:
    shown = subprocess.run(
        ["kaggle", "config", "view"], capture_output=True, text=True, check=True
    ).stdout
    found = re.search(r"username: (\S+)", shown)
    if found is None:
        raise SystemExit("sign in to the kaggle command first")
    files = []
    for device in ("cpu", "cuda"):
        folder = HERE / "out" / f"scores_{device}"
        job = f"{found.group(1)}/credit-full-history-refit-{device}"
        subprocess.run(
            ["kaggle", "kernels", "output", job, "-p", str(folder), "-o"],
            check=True,
            capture_output=True,
        )
        files.append(folder / f"refit_{device}.npz")
    models = join(files, FF.FEATURES_DIR / finalists.SCORES_NAME)
    booster = HERE / "out" / "scores_cpu" / finalists.BOOSTER_NAME
    shutil.copy(booster, FF.FEATURES_DIR / finalists.BOOSTER_NAME)
    print("joined", models)


if __name__ == "__main__":
    main()

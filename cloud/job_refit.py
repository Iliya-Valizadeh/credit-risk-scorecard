# Runs on Kaggle. Fits the locked models on the whole train part and gives back one score
# per person. The input holds no calibration or test outcome, so none can leak in here.
import glob
import json
import subprocess
from pathlib import Path

subprocess.run("pip install -q duckdb lightgbm==4.7.0 catboost==1.2.10 xgboost==3.2.0", shell=True)

import numpy as np

from credit_risk_scorecard import finalists

z = np.load(glob.glob("/kaggle/input/**/all_parts.npz", recursive=True)[0])
info = json.loads(Path(glob.glob("/kaggle/input/**/all_parts.json", recursive=True)[0]).read_text())
at = {name: i for i, name in enumerate(info["names"])}
use = [at[name] for name in JOB["columns"]]  # noqa: F821  (send.py writes JOB above)
X, X_cal, X_test = (z[f"X_{part}"][:, use] for part in ("train", "cal", "test"))
y = z["y_train"]
device = JOB["device"]  # noqa: F821
out = Path("/kaggle/working")
got = {f"id_{part}": z[f"id_{part}"] for part in ("train", "cal", "test")}

for kind, m in JOB["models"].items():  # noqa: F821
    seeds = tuple(m["seeds"])
    if kind == "network":
        from credit_risk_scorecard import network

        prep = network.Inputs().fit(X)
        parts = [prep.apply(part) for part in (X, X_cal, X_test)]
        scores = [np.zeros(len(part)) for part in parts]
        for seed in seeds:
            predict = network.fit_network(parts[0], y, m["config"], seed, device)
            for total, part in zip(scores, parts, strict=True):
                total += predict(part) / len(seeds)
    else:
        n = m["n_estimators_for_refit"]
        scores, gain, first = finalists.refit(
            kind, m["config"], n, seeds, X, y, (X_cal, X_test), device
        )
        if kind == "lgbm":
            first.save_model(str(out / finalists.BOOSTER_NAME))
            got["gain"] = gain
            got["check_test"] = first.predict(X_test, raw_score=True)
    for part, s in zip(("train", "cal", "test"), scores, strict=True):
        got[f"{part}_{kind}"] = np.asarray(s, np.float32)
    print(kind, "fitted with", len(seeds), "seeds", flush=True)

np.savez(out / f"refit_{device}.npz", **got)

# Runs on Kaggle. Trains each candidate on the five practice folds of the train part and
# saves its practice scores. The input holds no calibration or test outcome.
import glob
import json
import subprocess
from pathlib import Path

subprocess.run("pip install -q duckdb lightgbm==4.7.0 catboost==1.2.10 xgboost==3.2.0", shell=True)

import numpy as np
from sklearn.model_selection import StratifiedKFold

from credit_risk_scorecard import finalists

z = np.load(glob.glob("/kaggle/input/**/all_parts.npz", recursive=True)[0])
info = json.loads(Path(glob.glob("/kaggle/input/**/all_parts.json", recursive=True)[0]).read_text())
drop = {c for group in JOB["dropped_groups"] for c in info["families"][group]}  # noqa: F821
use = [i for i, name in enumerate(info["names"]) if name not in drop]
X, y = z["X_train"][:, use], z["y_train"]
fold = np.zeros(len(y), np.int64)
folds = StratifiedKFold(5, shuffle=True, random_state=42)
for k, (_, va) in enumerate(folds.split(np.zeros(len(y)), y)):
    fold[va] = k
device = JOB["device"]  # noqa: F821

for kind, m in JOB["models"].items():  # noqa: F821
    seeds = tuple(m["seeds"])
    if kind == "network":
        from credit_risk_scorecard import network

        ready = network.Inputs().fit(X).apply(X)
        oof = np.zeros(len(y))
        for k in range(5):
            tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            for seed in seeds:
                predict = network.fit_network(ready[tr], y[tr], m["config"], seed, device)
                oof[va] += predict(ready[va]) / len(seeds)
        epochs = [m["config"]["epochs"]]
        r = finalists.summary(kind, m["config"], y, oof, fold, seeds, epochs)
    else:
        r = finalists.cross_validate(kind, m["config"], X, y, fold, seeds, device)
    np.save(f"/kaggle/working/oof_{kind}.npy", r.pop("oof"))
    Path(f"/kaggle/working/cv_{kind}.json").write_text(json.dumps(r, indent=1))
    print(kind, round(r["cv_roc_auc_mean"], 5), flush=True)

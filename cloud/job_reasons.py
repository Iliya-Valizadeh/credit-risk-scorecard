# Runs on Kaggle. Writes three plain reasons for everyone the fixed model declines. It reads
# scores and inputs only, never an outcome.
import glob
import json
import subprocess
from pathlib import Path

subprocess.run("pip install -q duckdb lightgbm==4.7.0", shell=True)

import lightgbm as lgb
import numpy as np

from credit_risk_scorecard import age_fix, finalists


def find(name: str) -> str:
    return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]


z = np.load(find("all_parts.npz"))
names = json.loads(Path(find("all_parts.json")).read_text())["names"]
at = {name: i for i, name in enumerate(names)}
use = [at[name] for name in JOB["columns"]]  # noqa: F821  (send.py writes JOB above)
medians = np.nanmedian(z["X_train"][:, use], axis=0)
fit = np.load(find("refit_cpu.npz"))
cutoff = float(np.quantile(fit["cal_lgbm"].astype(float), 1 - JOB["rate"]))  # noqa: F821
table = age_fix.explain(
    lgb.Booster(model_file=find(finalists.BOOSTER_NAME)),
    z["X_test"][:, use],
    z["id_test"],
    fit["test_lgbm"].astype(float),
    cutoff,
    JOB["columns"],  # noqa: F821
    medians,
)
table.to_csv("/kaggle/working/no_age_family_reasons.csv", index=False)
print(len(table), "declined people have their reasons", flush=True)

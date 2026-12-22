# Runs on Kaggle. Scores the contest's own test people with the locked settings and writes
# submission.csv. Like every team did, it trains on all the people whose outcome is public.
import glob
import subprocess
from pathlib import Path

subprocess.run("pip install -q duckdb lightgbm==4.7.0 catboost==1.2.10 xgboost==3.2.0", shell=True)

import numpy as np
import pandas as pd

from credit_risk_scorecard import features as F
from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import finalists, full_history, network
from credit_risk_scorecard import model as M
from credit_risk_scorecard.new_families import NEW_FAMILIES, build_new_families

data, out = Path("/tmp/home_credit/data"), Path("/tmp/home_credit/features")
for folder in (data, out):
    folder.mkdir(parents=True)
files = {Path(f).name: f for f in glob.glob("/kaggle/input/**/*.csv", recursive=True)}
labelled = pd.read_csv(files.pop("application_train.csv"))
contest = pd.read_csv(files.pop("application_test.csv")).assign(TARGET=0)
pd.concat([labelled, contest], ignore_index=True).to_csv(
    data / "application_train.csv", index=False
)
for name, found in files.items():
    (data / name).symlink_to(found)


def split(df: pd.DataFrame, *_: object) -> tuple:
    """Everyone with a public outcome is the train part. The contest people come last."""
    df = F.clean(df)
    X, y = df.drop(columns="TARGET"), df["TARGET"].astype(int)
    known = X[FF.ID_COL].isin(labelled[FF.ID_COL])
    return (X[known], y[known]), (X[~known].head(10), y[~known].head(10)), (X[~known], y[~known])


M.split = split
FF.build_all(data, out)
build_new_families(data, out)
parts = M.split(pd.read_csv(data / "application_train.csv"))
families = [*FF.ALL_FAMILIES, *NEW_FAMILIES]
columns = JOB["columns"]  # noqa: F821  (send.py writes JOB above)
_, [X, _, X_new], _ = full_history.build_split_matrices(parts, families, columns, out)
y = parts[0][1].to_numpy()
print(X.shape, X_new.shape, flush=True)

total = np.zeros(len(X_new))
for kind, m in JOB["models"].items():  # noqa: F821
    seeds = tuple(m["seeds"])
    if kind == "network":
        prep = network.Inputs().fit(X)
        a, b = prep.apply(X), prep.apply(X_new)
        score = sum(network.fit_network(a, y, m["config"], s, "cuda")(b) for s in seeds)
    else:
        n = m["n_estimators_for_refit"]
        device = "cuda" if kind == "xgboost" else "cpu"
        score = finalists.refit(kind, m["config"], n, seeds, X, y, (X_new,), device)[0][1]
    total += JOB["weights"][kind] * pd.Series(score).rank(pct=True).to_numpy()  # noqa: F821
    print(kind, "done", flush=True)
answer = pd.DataFrame({FF.ID_COL: parts[2][0][FF.ID_COL].to_numpy(), "TARGET": total})
answer.to_csv("/kaggle/working/submission.csv", index=False)
print(len(answer), "people scored")

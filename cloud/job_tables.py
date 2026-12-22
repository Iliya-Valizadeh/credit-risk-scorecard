# Runs on Kaggle. Builds every column for all three parts and saves them with the outcomes
# of the train part only.
import glob
import subprocess
from pathlib import Path

subprocess.run("pip install -q duckdb lightgbm==4.7.0 catboost==1.2.10 xgboost==3.2.0", shell=True)

from credit_risk_scorecard import features_full as FF
from credit_risk_scorecard import finalists
from credit_risk_scorecard.new_families import build_new_families

# The input folder is read only and the table builder needs a place for temporary files.
data = Path("/tmp/home_credit/data")
data.mkdir(parents=True)
for found in glob.glob("/kaggle/input/**/*.csv", recursive=True):
    (data / Path(found).name).symlink_to(found)
features = Path("/kaggle/working/features")
features.mkdir(exist_ok=True)
FF.build_all(data, features)
build_new_families(data, features)
print(finalists.save_matrices(Path("/kaggle/working/all_parts.npz"), data, features), "columns")

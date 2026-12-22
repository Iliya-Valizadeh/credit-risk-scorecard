# Credit-risk scorecard

A LightGBM model that ranks loan applicants by default risk and turns that score into
a calibrated probability of default, built on 307,511 applications from Kaggle's Home
Credit data.

## In plain words

This project scores loan applicants for the risk that they miss payments. The raw
score was much too high for everyone. It said the average applicant had a 40% chance
of missing payments, when the real rate is 8%. That came from how the model was
trained: it gave extra weight to the few people who missed payments. A second step
fixes the score. The project also checks whether declines fall unevenly across gender
and age.

## Try it

```bash
make setup   # installs the pinned packages with uv
make demo    # runs the real pipeline on synthetic applicants, no download needed
make all     # setup, lint, test, the real evaluation, demo, and the doc checks
```

`make all` needs Kaggle's data (see [data/README.md](data/README.md)); `make demo`
does not. To see the decision view, run `make eval` once, then
`uv run streamlit run app/streamlit_app.py`.

## Result

RESULT_GOES_HERE

## How I worked

- Evaluation plan, written after the results, because the results already existed when
  I adopted the house standard: [docs/eval_plan.md](docs/eval_plan.md) (commit
  `8dc5c70`). It says so plainly, and names the commit behind each choice.
- Decision records: [docs/decisions/](docs/decisions/), one per past modelling choice
  I could reconstruct from the git history.
- Error analysis: the gender and age group checks above, and
  [reports/gender_check.md](reports/gender_check.md), which trains the model with and
  without `CODE_GENDER` to see what changes.
- Full list of weaknesses, ranked by how much each could change the result:
  [docs/whats_weak.md](docs/whats_weak.md).
- Self-score against Google's ML Test Score: [docs/ml_test_score.md](docs/ml_test_score.md).

## How it works

```mermaid
flowchart LR
    A[application_train.csv] --> B[features.py: clean, add ratios]
    B --> C[Split 60/20/20:\ntrain / calibration / test]
    C --> D[model.py: logistic regression\nand LightGBM, class-weighted]
    D --> E[calibrate.py: Platt and\nisotonic on calibration split]
    E --> F[evaluate.py: ROC-AUC, PR-AUC,\nBrier, ECE, bootstrap intervals]
    F --> G[expected_loss.py, fairness.py,\ngender_check.py, explain.py]
```

The data is cleaned and three ratios are added (credit-to-income, annuity-to-income,
annuity-to-credit), then split into train, calibration and test parts, stratified on
the target. Logistic regression and LightGBM both train on the train part with class
weighting, since only 8.07% of applicants have the target. Platt scaling and isotonic
regression are fitted on the calibration part to turn LightGBM's raw score into a
probability. Every reported metric, the decline threshold, the expected-loss view and
the SHAP explanations are computed on the test part. `CODE_GENDER` never reaches the
model; it is kept only to check the decisions afterward.

## What's weak

The three weaknesses most likely to change the headline result, from
[docs/whats_weak.md](docs/whats_weak.md):

1. The split is random, not by time. The data has no application date, so a model that
   looked good today could look different on tomorrow's applicants, and this repo can't
   measure that.
2. The [baseline](docs/glossary.md#baseline) is a plain logistic regression, not a
   scorecard with binned inputs, which is what banks use. Neither model is tuned, so the
   gap between them could move either way with more work.
3. The saved pipeline, the app and every section except History features use only the
   application table. The history tables lifted ROC-AUC by a small amount, and the group,
   expected-loss and scorecard checks were not rerun on the history model.

Also worth knowing: there are no SQL features built yet (`sql/features.sql` holds one
commented example).
Earlier versions of this README said there was a SQL feature pipeline. There isn't
one yet. Missing values are imputed without a flag saying they were missing, which
credit data often needs. The full ranked list of 34 weaknesses, including the smaller ones, is in <!-- not-a-claim -->
[docs/whats_weak.md](docs/whats_weak.md). The model shouldn't be used for pricing,
collections or any real lending decision; see [MODEL_CARD.md](MODEL_CARD.md) and
[reports/model_risk_writeup.md](reports/model_risk_writeup.md).

## Docs

- Tutorial: [docs/tutorial.md](docs/tutorial.md), a first run from a fresh clone.
- How-to guides: [docs/how-to/](docs/how-to/), for a specific task such as running the
  checks or reproducing the full evaluation.
- Reference: [docs/reference.md](docs/reference.md), the make targets, scripts and
  files, looked up rather than read start to end.
- Explanation: [docs/explanation.md](docs/explanation.md), the reasoning behind the
  pipeline's design.
- Model card, by the headings of OSFI Guideline E-23: [docs/model_card.md](docs/model_card.md).
- Glossary: [docs/glossary.md](docs/glossary.md), one plain sentence per technical
  term used across these docs.

## Repo map

<!-- repo-map:start -->
| Path | What it holds |
|---|---|
| `.github/` | CI workflows and GitHub settings |
| `app/` | The Streamlit demo app; needs `models/pipeline.joblib` from `make eval` |
| `CLAIMS.md` | Every number in the docs, with its source file and command |
| `cloud/` | Sends the heavy training to a private Kaggle notebook and collects the scores |
| `data/` | Download steps for the Kaggle data; the raw CSV is not committed |
| `docs/` | Evaluation plan, decisions, glossary and the four kinds of docs |
| `Makefile` | One command for each step: setup, lint, test, eval, demo |
| `models/` | Trained pipeline (`pipeline.joblib`), not committed; `make eval` rebuilds it |
| `notebooks/` | Exploration notebooks (not used to make the reported numbers) |
| `reports/` | Generated results, including metrics.json |
| `sql/` | A placeholder feature query; see "What's weak" |
| `src/` | The package code |
| `tests/` | Unit and data tests |
| `tools/` | Checks for claims, readability, writing style and links |
<!-- repo-map:end -->

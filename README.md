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

- I lock before I look. The final choice goes into the git history first, and the test part
  is scored after that. The reason is in [ADR 0006](docs/decisions/0006-lock-the-model-before-scoring-the-test-set.md).
- I try to break my own results. New features are compared with the same features in a
  random order. One idea that looked good failed a stricter check, so I dropped it.
- I rebuild to be sure. A second build of the features gave different numbers for a few
  columns. I found the cause, fixed it and added [a test](tests/test_row_order.py) for it.
- I write down what is weak. There is a [ranked list](docs/whats_weak.md), a
  [record of each decision](docs/decisions/) and a self-score against
  [Google's ML Test Score](docs/ml_test_score.md).
- The first models are older than these habits. Their [evaluation plan](docs/eval_plan.md)
  was written after the results, and it says so.

## How it works

```mermaid
flowchart LR
    A[Seven raw tables] --> B[DuckDB SQL:\nfeatures per applicant]
    B --> C[Split 60/20/20:\ntrain / calibration / test]
    C --> D[Quick check and\n5-fold practice on the train part]
    D --> E[Lock the choice\nin a commit]
    E --> F[Train on Kaggle,\nscores come back]
    F --> G[Score the test part once:\nranking, risk level, fairness, reasons]
```

The raw tables hold the application form, loans at other lenders, earlier applications,
card use and every past payment. SQL in
[features_full.py](src/credit_risk_scorecard/features_full.py) turns them into one row per
applicant. Only 8.07% of applicants had payment trouble, so the raw model scores are turned
into real probabilities with [calibration](docs/glossary.md#calibration). Gender never reaches the model. It is kept only to
check the decisions afterward. The Streamlit app and `make demo` use the smaller
application-form model, so they run on any laptop.

## What's weak

The three limits most likely to change the headline result, from
[docs/whats_weak.md](docs/whats_weak.md):

1. The split is random, not by time. The data has no application date, so I can't measure
   how the model would do on next year's applicants.
2. The newest model is one of several that have been scored on this test part. I locked each
   choice first, but a fresh test part would be better proof.
3. The interest rate hidden in the loan terms may carry some of the lender's own opinion. A
   lender that sets the rate after judging the risk would not have it in time.

The saved pipeline and the app still use only the application form. The model shouldn't be
used for pricing, collections or any real lending decision. See
[MODEL_CARD.md](MODEL_CARD.md) and [the model risk write-up](reports/model_risk_writeup.md).
The full ranked list has 38 items and is in [docs/whats_weak.md](docs/whats_weak.md). <!-- not-a-claim -->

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
| `sql/` | A small example query; the feature SQL is in `features_full.py` |
| `src/` | The package code |
| `tests/` | Unit and data tests |
| `tools/` | Checks for claims, readability, writing style and links |
<!-- repo-map:end -->

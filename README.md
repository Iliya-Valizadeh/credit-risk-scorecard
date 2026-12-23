# Credit-risk scorecard

A LightGBM model that ranks loan applicants by default risk and turns that score into
a calibrated probability of default, built on 307,511 applications from Kaggle's Home
Credit data.

## In plain words

This project scores loan applicants for the risk that they miss payments. The newest model
reads each person's whole loan history. It ranks risk better than every version I built
before it. I saved my final choice in public before I looked at the test results, so
anyone can check that I didn't pick it after the fact. Then I tested it against the rules
Canadian banks follow. It failed 6 of 15 checks, and I fixed 5 of them.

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

The newest model ranks risk better than every earlier version here. Its test
[ROC-AUC](docs/glossary.md#roc-auc) is 0.802. I chose it on the train part, saved the choice in commit
`68ff044`, and only then scored the test part, once.

| Model | Test ROC-AUC | 95% interval |
|---|---|---|
| Bank-style points scorecard, application form only | 0.743 | 0.736 to 0.750 |
| LightGBM, application form only | 0.769 | 0.762 to 0.775 |
| Loan history added, tuned | 0.782 | 0.775 to 0.788 |
| Version 2 | 0.790 | 0.784 to 0.796 |
| Full loan history, blend of four models | 0.802 | 0.796 to 0.808 |
| Full loan history, one LightGBM | 0.802 | 0.795 to 0.807 |
| The same LightGBM without this loan's rate, payment or length | 0.799 | 0.792 to 0.804 |

The gain over version 2 is 0.0119, with a paired 95% interval of 0.0094 to 0.0144.

What that means for lending, if the riskiest 20% of applicants are declined:

- It finds 59.7% of the people who later had payment trouble. Version 2 found 56.6%.
- Only 4.06% of the approved loans had trouble. With version 2 it was 4.35%.
- The average predicted risk is 8.1%. The real rate is 8.1%.
- The [Brier score](docs/glossary.md#brier-score) is 0.0647. Giving everyone the average rate would score 0.0742, and lower is better.

How I got there:

- I built 877 features in DuckDB from all seven tables in the data. One group works out the
  interest rate hidden in the loan amount and the monthly payment.
- I wrote a [quick check](src/credit_risk_scorecard/quick_check.py) that tells me in seconds if a new
  group of features is worth keeping. On 7 groups it gave the same order as the slow way and
  was 31 times faster.
- The final score blends LightGBM, LightGBM with random splits, XGBoost and a small PyTorch
  network. My laptop is too small to train them all, so they train on a
  [free Kaggle machine](cloud/README.md).

What to know before you trust it:

- The blend is only 0.0005 better than one LightGBM on its own. A bank would probably pick
  the single model because it is easier to explain.
- The earlier versions were scored on the same test part, so a fresh one would be better proof.
- The lender may have set the interest rate after judging the person, and a model used before
  that point would not have it. So I trained the same model again without the 17 columns that
  show it. The ROC-AUC fell by 0.0027, with a 95% interval of 0.0015 to 0.0039. The result
  does not rest on the rate.
- As first built, it treated young people unevenly. The next part shows how I found that and
  what it took to fix it.

### Tested the way a bank tests a model

A new Canadian rule for bank models starts on May 1, 2027. It is
[OSFI Guideline E-23](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027).
I wrote 15 controls from it and from Canadian consumer and human rights rules, and ran them on
my own model. It passed 8. I found the cause of each failure, fixed what I could and tested
again. Now it passes 13.

| What was wrong | Before | After |
|---|---|---|
| Inputs that hold age, marital or family status | 42 | 0 |
| Approval of people aged 20 to 29 against the best-treated age group | 73% | 81% |
| Declined people with a reason only a programmer could read | 9,468 | 0 |
| Declined people with a reason built from age or family status | 1,679 | 0 |
| Largest gap between predicted and real risk in any tenth | 1.1 points | 0.8 points |

Age was the surprise. Taking it out did not close the gap, because other inputs still follow
age. Declining 12% of applicants and not 20% did. That has a cost: 5.17% of the approved loans
go bad, and it was 4.11%.

Two controls stay open. Nobody independent has reviewed the model, and the data has no dates to
test it on later applicants. The [risk assessment](docs/risk_assessment.md) says what that leaves,
and the [model policy](docs/model_policy.md) says who may change the model and when to stop using it. Every test, cause and fix is in an
[Excel workbook](reports/control_pack.xlsx), in [four slides](reports/control_pack.pptx) and in
a Power BI report. Picking an area or a severity filters the tests and the issues together.

![Power BI page with the 15 control tests before and after the fixes and the log of seven issues. Five issues are closed and two are open.](power_bi/control_tests.png)

The report loads its data straight from [this repo](power_bi/data.xlsx). Its
[formulas](power_bi/model.tmdl) are here too.

![Predicted risk against the real default rate for ten equal groups of test applicants. The points sit close to the diagonal.](reports/figures/final_calibration.png)

Each point is a tenth of the test applicants, from the safest to the riskiest. On the dashed
line, the predicted risk equals the real rate. The first model was far off that line: its raw
score said 40% for the average applicant, when the real rate is 8%. [Calibration](docs/glossary.md#calibration) fixed that.

Every earlier model and check is in [results in full](docs/results_in_full.md). It covers the
[baseline](docs/glossary.md#baseline), fairness by gender and age, reasons for a decline and the scorecard points.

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
3. The applicants are Home Credit's, not a Canadian lender's, and the target is payment
   trouble, not a formal default. A real lender would have to train and test it again.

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
- Risk assessment and policy: [docs/risk_assessment.md](docs/risk_assessment.md) and
  [docs/model_policy.md](docs/model_policy.md).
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
| `power_bi/` | The Power BI report: a picture, its formulas, its data and the script that builds the data |
| `reports/` | Generated results, including metrics.json |
| `sql/` | A small example query; the feature SQL is in `features_full.py` |
| `src/` | The package code |
| `tests/` | Unit and data tests |
| `tools/` | Checks for claims, readability, writing style and links |
<!-- repo-map:end -->

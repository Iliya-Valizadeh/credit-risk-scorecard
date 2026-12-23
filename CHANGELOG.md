# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and each release matches a
git tag.

## [Unreleased]

### Added

- A [risk assessment](docs/risk_assessment.md) of the final model and a
  [model policy](docs/model_policy.md) (2026-12-23). Six of the eight risks came down with the
  checks in place and two stay high.
- A Power BI report of the 15 controls and the issue log (2026-12-23). `power_bi/` holds its
  picture, its formulas and its data.
- `control_tests.py` and `control_pack.py` (2026-12-23): 15 controls taken from OSFI Guideline
  E-23 and from Canadian consumer and human rights rules. The final model passed 8 of them.
  After the fixes it passes 13. The tests, causes and fixes are in an Excel workbook and slides.
- `age_fix.py` (2026-12-23): the locked LightGBM trained again without the inputs that hold age,
  marital or family status. The gap for young applicants closed only when fewer people were
  declined. The rule was committed before either new model gave a result.
- Plain words for every decline reason the model gives. The program now stops if one has none.
- `rate_leak.py` (2026-12-22): the locked LightGBM trained again without the 17 columns that
  show the current loan's rate, payment or length. Test [ROC-AUC](docs/glossary.md#roc-auc)
  goes from 0.802 to 0.799. The README chart now shows the [calibration](docs/glossary.md#calibration)
  of the final model.
- Full loan history (2026-12-22): features from all seven tables, past loans scored one by
  one, the interest rate hidden in the loan terms, and how unusual each outside score is
  for that person. A blend of models was chosen on the train part and written to
  `reports/full_protocol.json`, which was committed before the test part was scored. Test
  [ROC-AUC](docs/glossary.md#roc-auc) is 0.802, and version 2 has 0.790.
- `quick_check.py` and `feature_search.py`: rate a new group of columns in seconds, next to
  the same columns with shuffled rows. See [ADR 0007](docs/decisions/0007-check-features-fast-and-train-elsewhere.md).
- `cloud/`: trains the locked models in a private Kaggle notebook. The scores that come back
  are checked before use.
- `docs/results_in_full.md`: the long results moved out of the README.

- Lean champion (2026-12-21): one LightGBM on 291 features, monotone in the three outside
  credit scores, with Platt-calibrated probabilities. `lean_v2.py` chooses it by CV and
  writes `reports/lean_protocol.json` before it scores the test part (a second look at
  the same part). Also added: scorecard points and score bands, reason codes for each
  declined applicant, [PSI](docs/glossary.md#psi) and CSI, fairness and adverse impact ratios at the cutoff, a
  cutoff table for decline rates 5% to 40%, and `docs/model_card.md` under the
  headings of OSFI Guideline E-23.

- Version 2 (2026-12-21): five new feature families, a LightGBM tuned on the train part,
  a CatBoost model and a blend of the two. `tune_v2.py` chooses the model by
  cross-validation and writes `reports/v2_protocol.json`, which was committed before
  `final_v2.py` scored the test part once. The blend scored 0.790 [ROC-AUC](docs/glossary.md#roc-auc) on
  the test part, against 0.782 for the model before it. `make eval-v2` and `make score-v2`
  run the two steps. See [ADR 0006](docs/decisions/0006-lock-the-model-before-scoring-the-test-set.md).

- `history.py` and `history_check.py`: credit-history features from the bureau, previous
  application and installments tables, and an ablation on the same split. All three
  groups together raise [ROC-AUC](docs/glossary.md#roc-auc) by a small amount, and each
  group helps a little. `history_tuning.py` adds cross-validated LightGBM settings chosen on
  the train part only, and the decline rule, [expected loss](docs/glossary.md#expected-loss) and group checks are rerun on
  the history model (2026-12-20).

- A small PyTorch network as a challenger on the same split, with `make eval-torch`,
  a report and tests. It ranks about as well as the logistic regression and below
  LightGBM (2026-12-19).
- A binned ([WoE](docs/glossary.md#woe)) logistic regression scorecard as a second
  [baseline](docs/glossary.md#baseline), with points scaling, a saved points table, a
  train-versus-test [PSI](docs/glossary.md#psi) check and a comparison with LightGBM on
  the same split (2026-11-16).
- `weighting_check.py`: both models retrained without class weighting, compared with the
  weighted ones on the same split. The weighting did not help the ranking (2026-12-08).
- `split_check.py`: the pipeline repeated on five random splits, to show how far the
  results move (2026-12-08).
- 95% [bootstrap](docs/glossary.md#bootstrap) intervals on the gender and age group
  results, the gaps between groups and the [ROC-AUC](docs/glossary.md#roc-auc) cost of
  dropping `CODE_GENDER` (2026-12-08).
- `make eval-extra`, which runs the two new checks (2026-12-08).

### Changed

- Turned on mypy strict mode for `src/` and `tests/`, with annotations on every function
  (2026-11-16).
- Added tests for the modules that had none, and raised the coverage floor to 99%
  (2026-11-16).
- The model card's [ROC-AUC](docs/glossary.md#roc-auc) monitoring rule now says to investigate a dip below 0.762
  before retraining, because one of five random splits fell below it (2026-12-08).

### Fixed

- "The last loan" was a random pick when a person had two loans on the same day, so two
  builds of the full history could differ. The loan number now breaks the tie, and
  `tests/test_row_order.py` checks that the order of the rows changes nothing.

## [1.0.0] - 2026-09-26

### Added

- Retrofitted the repo to the house standard from `ds-project-standard` (2026-09-25):
  moved to a `src/credit_risk_scorecard/` package layout, `pyproject.toml` with a
  `uv.lock`, a seven-target Makefile, mypy and doc checks in CI, and a `make demo` that
  needs no download or key.
- Wrote the judgment docs the standard asks for, from the git history: the evaluation
  plan (`docs/eval_plan.md`), five decision records (`docs/decisions/`), the ranked
  weaknesses list (`docs/whats_weak.md`) and the ML Test Score self-score
  (`docs/ml_test_score.md`).
- Rewrote `README.md` to the nine-section skeleton, added the Diátaxis docs
  (`docs/tutorial.md`, `docs/how-to/`, `docs/reference.md`, `docs/explanation.md`) and
  the glossary, and traced every number in the docs to a source in `CLAIMS.md`.

### Fixed

- Centred numeric columns so the logistic regression converges.
- Added Platt and isotonic [calibration](docs/glossary.md#calibration) on a held-out split, since the class-weighted
  raw scores overstated every applicant's risk.
- Moved the operating point from a fixed score cutoff to a 20% [decline rate](docs/glossary.md#decline-rate), because
  the fixed cutoff declined far more applicants once run on the full data.
- Dropped `CODE_GENDER` as a model input (2026-09-25); kept it in the data only for
  the group check.

## History before this changelog existed

These are the earlier milestones, read from the git log rather than written down at
the time:

- 2026-07-16 (`d2d9e9c`): first working pipeline, logistic regression and LightGBM on
  a data sample, with a model-risk write-up.
- 2026-09-24 (`acc98ae`, `2bcdeb2`): first full-data run, with the train/calibration/
  test split, generated reports, and the move to a 20% decline rate.
- 2026-09-25 (`364388b` onward): full-data calibration and [SHAP](docs/glossary.md#shap) plots, the gender and
  age group check, and dropping `CODE_GENDER` from the model.

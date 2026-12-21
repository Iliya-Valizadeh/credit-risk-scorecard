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

With application data only, LightGBM scores 0.769 [ROC-AUC](docs/glossary.md#roc-auc) on the test part. With history
features and cross-validated settings it scores 0.782 (95% interval 0.775 to 0.788). That is 0.013 higher than the base model
(paired interval 0.010 to 0.016), mostly because three history tables each add a little and the
gains add up. Tuning adds a further 0.004. The tables are the applicant's credits at other
lenders, earlier applications at Home Credit, and payment behaviour on earlier loans. See
[History features](#history-features). The sections after it describe the
application-only models unless they say otherwise.

The application-only LightGBM's ROC-AUC has a 95%
[confidence interval](docs/glossary.md#confidence-interval) of 0.762 to 0.775. The
[baseline](docs/glossary.md#baseline) logistic regression scores 0.752 (0.745 to
0.759). Every number
below comes from `python -m credit_risk_scorecard.model` (about 3 minutes), which
writes [reports/results.md](reports/results.md). Running it twice gives identical
numbers.

![Raw score against calibrated probability, compared with the observed default rate](reports/figures/calibration.png)

The chart shows the raw score badly overstating risk, and the isotonic-calibrated PD
tracking the true default rate. The ranking did not need this step, but the
probabilities did. The class weighting used in training caused that, so this step mostly undoes
a side effect of a choice made in this project. Training without the weighting shows how
much of the step that was: see [Without class weighting](#without-class-weighting).

### Version 2

On the test part, the version 2 blend scored 0.790 [ROC-AUC](docs/glossary.md#roc-auc) (95% interval 0.784 to 0.796). The model before it, the tuned history model, scored 0.782 (0.775 to 0.788). The paired difference is 0.0086 (0.0062 to 0.0108), measured on the same resampled test rows.

Version 2 adds five feature families to the history model (ratios of the application columns, monthly status of other lenders' credits, past-due days on point-of-sale and cash loans, credit-card use, and the last year of instalments and earlier decisions), for 328 features. It uses a LightGBM tuned on the train part (3 seeds averaged), a CatBoost model on the same features, and a rank average of the two with weight 0.7 on LightGBM. Every choice was made by 5-fold cross-validation on the train part. The test part was scored once, after the choice was written down.

| Arm | Test ROC-AUC | 95% interval | [PR-AUC](docs/glossary.md#pr-auc) | CV ROC-AUC on the train part |
|---|---|---|---|---|
| base (application columns only) | 0.769 | 0.762 to 0.775 | 0.254 | n/a |
| current (history, tuned) | 0.782 | 0.775 to 0.788 | 0.270 | 0.7730 |
| v2 LightGBM | 0.789 | 0.783 to 0.795 | 0.285 | 0.7826 |
| v2 blend | 0.790 | 0.784 to 0.796 | 0.288 | 0.7832 |

| Paired difference on the test part | ROC-AUC | 95% interval |
|---|---|---|
| v2 blend minus current | 0.0086 | 0.0062 to 0.0108 |
| v2 blend minus base | 0.0214 | 0.0179 to 0.0248 |
| v2 LightGBM minus current | 0.0076 | 0.0051 to 0.0098 |
| v2 blend minus v2 LightGBM | 0.0010 | 0.0005 to 0.0015 |

The blend adds a second model for a gain of 0.0010 over LightGBM alone. That gain is small but its interval is above zero, and it was also positive in 4 of the 5 CV folds. LightGBM alone is the simpler choice if the extra model is not worth running.

Why it lifted. In the cross-validated ablation, dropping the credit-card features from the full set lowered CV ROC-AUC by 0.0013, and dropping the last-year features lowered it by 0.0025. Dropping the application ratios, the monthly status of other lenders' credits or the point-of-sale and cash features changed it by 0.0001, 0.0005 and 0.0001 (upward), which is within the noise of the folds. Card balances and the recent past are information that the older history tables averaged away. That is a likely reason, not a tested one.

Gain, which counts how much each feature helped the splits, tells a different story and should not be read as the lift. Of the total gain in the v2 LightGBM, the application columns hold 0.378, the application ratios 0.266 and the last-year features 0.103. The ratios hold so much because they restate the outside credit scores that the model already had. Dropping them costs nothing in CV. The 10 features with the most gain, in plain words, with their share of the total:

1. Average of the three outside credit scores, 0.056
2. Lowest of the three, 0.048
3. Highest of the three, 0.048
4. Outside credit score 2, 0.036
5. Average rough interest rate on the applicant's earlier approved applications, 0.031
6. Outside credit score 3, 0.030
7. Loan amount divided by the instalment, in months, 0.027
8. Product of the three outside credit scores, 0.024
9. Instalment divided by loan amount, 0.021
10. Days employed as a share of age, 0.017

What it means for lending decisions, at the same rule as before (decline the riskiest 20% of applicants, threshold set on the [calibration](docs/glossary.md#calibration) part). The 61,503 test applicants include 4,965 who had payment difficulties.

| Model | Share declined | Recall | Precision among declined | Default rate among approved | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|
| current | 0.198 | 0.550 | 0.224 | 0.0453 | 0.810 | 0.692 |
| v2 blend | 0.196 | 0.566 | 0.233 | 0.0435 | 0.815 | 0.701 |
| approve everyone | 0 | 0 | n/a | 0.0807 | 0.919 | n/a |

- The v2 blend declined 566 of every 1,000 applicants who went on to have payment difficulties, against 550 for current. The paired interval for the recall difference of 0.0161 is 0.0072 to 0.0249.
- Among approved loans, 43.5 in every 1,000 had payment difficulties, against 45.3. The default-rate difference of -0.0017 has a paired interval of -0.0026 to -0.0009.
- Accuracy misleads at this default rate. Approving everyone is right for 0.919 of applicants, higher than either model at 0.810 and 0.815, yet it catches no one. Recall and the default rate among approved loans say what the decline rule is for.
- The loss implied by the outcomes on approved loans, with the same assumed 45% loss given default as before, was 600,424,146 for current and 582,418,340 for the v2 blend, in the data's own currency. The difference of -18,005,806 has a paired interval of -30,394,115 to -5,582,735.
- [Calibration](docs/glossary.md#calibration), with [isotonic regression](docs/glossary.md#isotonic-regression) fitted on the train out-of-fold scores and applied to the test part: Brier 0.0664 for current and 0.0656 for the v2 blend, [ECE](docs/glossary.md#ece) 0.0014 and 0.0025. The blend is slightly worse on ECE, and its mean predicted default rate is 0.0822 against 0.0807 observed.

How the choice was locked: the model, its settings and the blend weight were written to [reports/v2_protocol.json](reports/v2_protocol.json) in commit `0e8ac7f`, before the test part was scored. See [ADR 0006](docs/decisions/0006-lock-the-model-before-scoring-the-test-set.md). The numbers above come from [reports/v2_final.json](reports/v2_final.json) and [reports/v2_decision.json](reports/v2_decision.json).

#### How much the model adds beyond the outside credit scores

The three outside credit scores and the six features built from them reach a test ROC-AUC of 0.726 (0.719 to 0.734) in a small LightGBM, and a logistic regression on their average reaches 0.722. The full v2 LightGBM adds 0.0628 on top of the small LightGBM (paired interval 0.0578 to 0.0679). Without any outside score or feature built from them, the same model still reaches 0.762 (0.755 to 0.768), so the outside scores are worth 0.0272 of the full model's ROC-AUC (0.0230 to 0.0308). These test numbers are a check made after the model was chosen, not a basis for choosing. Cross-validation on the train part, with one LightGBM seed, gives 0.7218 for the outside scores alone, 0.7161 for the logistic regression, 0.7546 without the outside scores and 0.7819 for the full model ([reports/beyond_outside_scores.json](reports/beyond_outside_scores.json)).

### Lean champion and bank benchmark

The v2 blend ranks best, but it needs two libraries and its rank average is not a probability. So I built a smaller model and measured what it gives up. It is one LightGBM on 291 features. It drops the three feature families that the ablation showed add nothing (application ratios, monthly status of other lenders' credits, point-of-sale and cash). It is monotone in the three outside credit scores, so risk never rises when a score rises. Its probabilities come from a two-parameter Platt map fitted on out-of-fold predictions. Three candidates were compared by 5-fold CV on the train part, and the choice was written to [reports/lean_protocol.json](reports/lean_protocol.json) in commit `ce453ef` before the test part was scored.

This is a second look at the same test part. The v2 blend and v2 LightGBM were already scored on it once, so these intervals are not for a fresh holdout. Run `python -m credit_risk_scorecard.lean_v2 choose`, then `score`, then `python -m credit_risk_scorecard.bank_run`.

| Model | Test ROC-AUC | 95% interval | CV ROC-AUC on the train part |
|---|---|---|---|
| Lean champion | 0.788 | 0.781 to 0.795 | 0.7807 |
| v2 blend | 0.790 | 0.784 to 0.796 | 0.7832 |
| [WoE](docs/glossary.md#woe) scorecard (30 application features) | 0.743 | 0.736 to 0.750 | n/a |

The paired difference, lean minus blend, is -0.0018 (-0.0032 to -0.0004). The lean model does not beat the blend. It lost in all 5 CV folds too. The paired gap to the scorecard is 0.0453 (0.0410 to 0.0498). About 0.026 of that gap is the model class on the same application inputs (0.769 for LightGBM against 0.743), and the rest is the history features the scorecard never sees. <!-- not-a-claim -->

| Calibration on the test part | Brier | ECE |
|---|---|---|
| Lean champion | 0.0658 | 0.0035 |
| v2 blend (isotonic) | 0.0656 | 0.0025 |
| WoE scorecard | 0.0688 | 0.0026 |

Before the Platt map the lean model's ECE was 0.2836, because class weighting inflates the raw probabilities. After it, the mean predicted default rate is 0.0827 against 0.0807 observed. The lean model is not better calibrated than the blend or the scorecard on ECE.

Which one I would choose: the lean model. This is a choice between models in a study. None of them is ready for real lending, because the age check still fails (see [MODEL_CARD.md](MODEL_CARD.md)). The rule I wrote before scoring was to prefer it if it lands within 0.002 of the blend, and it does. It is one library, its outside-score behaviour can be read and checked, its reason codes come straight from TreeSHAP, and its calibration is two parameters. The blend stays the better ranker by 0.0018, which is the price.

Test ROC-AUC sits about 0.007 above CV for every arm (v2 LightGBM: CV 0.7826, test 0.789). Each CV model trains on 4 of 5 parts of the train part and the final model on all of it, and the test interval is about 0.006 either side. I did not prove that this explains the whole gap. <!-- not-a-claim -->

#### Scorecard points

The scorecard is scaled so that 600 points mean 50 to 1 odds of a good loan against a bad one, and 20 points double the odds. Cut into 10 bands at train-score deciles, the default rate falls from each band to the next on both the train and the test part.

| Band | Points | Applicants | Default rate |
|---|---|---|---|
| 1 | 464 to 532 | 6,119 | 0.256 |
| 2 | 532 to 544 | 6,100 | 0.147 |
| 3 | 544 to 553 | 6,082 | 0.101 |
| 4 | 553 to 560 | 6,242 | 0.086 |
| 5 | 560 to 567 | 6,193 | 0.062 |
| 6 | 567 to 574 | 6,111 | 0.051 |
| 7 | 574 to 582 | 6,146 | 0.041 |
| 8 | 582 to 590 | 6,093 | 0.030 |
| 9 | 590 to 601 | 6,180 | 0.022 |
| 10 | 601 to 665 | 6,237 | 0.015 |

#### Reasons for a decline

At the 20% decline cutoff, 12,099 test applicants are declined by the lean model and 12,162 by the scorecard. Each one gets three reasons, saved in [reports/reason_codes_lightgbm.csv](reports/reason_codes_lightgbm.csv) and [reports/reason_codes_scorecard.csv](reports/reason_codes_scorecard.csv). For the lean model they are the three largest positive [SHAP](docs/glossary.md#shap) values. The text says how the applicant compares with the typical train applicant. Five declined applicants, chosen by position in the sorted list of ids declined by both models:

| Applicant | Predicted PD | Reason 1 | Reason 2 | Reason 3 |
|---|---|---|---|---|
| A | 0.3822 | Outside credit score 3 (lower than typical) | Outside credit score 1 (lower than typical) | Share of earlier applications refused (higher than typical) |
| B | 0.5342 | Outside credit score 2 (lower than typical) | Loan payment relative to loan amount (higher than typical) | Average days late in the last year (higher than typical) |
| C | 0.2979 | Outside credit score 2 (lower than typical) | Loan payment relative to loan amount (higher than typical) | Average amount granted earlier (lower than typical) |
| D | 0.2109 | Outside credit score 2 (lower than typical) | Share of instalments paid late in the last year (higher than typical) | Total credit at other lenders (lower than typical) |
| E | 0.3116 | Outside credit score 2 (lower than typical) | Average interest rate on earlier approved loans (higher than typical) | Highest interest rate on earlier approved loans (higher than typical) |

For the scorecard, the reasons are the three characteristics where the applicant lost the most points against the best bin. Applicant A, for example, lost 45.1 points on outside credit score 3, 33.7 on outside credit score 1 and 28.6 on education.

#### Stability and fairness at the cutoff

The score [PSI](docs/glossary.md#psi) between the train part and the test part is 0.0020 against out-of-fold train scores and 0.0005 against in-sample train scores. The largest CSI among the 10 inputs with the most gain is 0.0004. The scorecard's score PSI is 0.0001. All of these are far below the 0.10 watch line. Home Credit has no application dates, so this is a split-to-split check on two random parts of one table. It is not an out-of-time test and says nothing about drift after launch.

At the 20% cutoff, the lean model's approval rate, default rate and adverse impact ratio (a group's approval rate divided by the highest group's) are:

| Group | Applicants | Approval rate | Default rate | Default rate among approved | Adverse impact ratio |
|---|---|---|---|---|---|
| Women | 40,345 | 0.828 | 0.070 | 0.039 | 1.000 |
| Men | 21,158 | 0.757 | 0.102 | 0.055 | 0.914 |
| Age 20-29 | 8,975 | 0.655 | 0.115 | 0.053 | 0.706 |
| Age 30-44 | 24,664 | 0.774 | 0.090 | 0.045 | 0.834 |
| Age 45-59 | 20,778 | 0.859 | 0.067 | 0.042 | 0.926 |
| Age 60+ | 7,086 | 0.928 | 0.048 | 0.036 | 1.000 |

Applicants aged 20 to 29 fall below the usual 0.8 line, at 0.706. Their default rate is also the highest, but age is a direct input through the days-of-birth column, so a lender in Canada would have to review this before any use. Gender is not an input, and its ratio is 0.914. The scorecard gives 0.601 for the youngest band. All numbers are in [reports/bank_report.json](reports/bank_report.json).

#### Cutoff table

Decline the riskiest share of applicants, with the cutoff taken from the calibration part. [Expected loss](docs/glossary.md#expected-loss) is the calibrated PD times 45% loss given default times the credit amount, on the approved loans, in the data's own currency.

| [Decline rate](docs/glossary.md#decline-rate) | Approval rate | Recall | Default rate among approved | Expected loss |
|---|---|---|---|---|
| 5% | 0.951 | 0.228 | 0.0656 | 1,028,517,925 |
| 10% | 0.903 | 0.366 | 0.0567 | 871,232,718 |
| 15% | 0.854 | 0.476 | 0.0495 | 743,355,812 |
| 20% | 0.803 | 0.565 | 0.0437 | 632,910,646 |
| 25% | 0.754 | 0.633 | 0.0392 | 541,773,413 |
| 30% | 0.702 | 0.698 | 0.0348 | 458,225,247 |
| 35% | 0.652 | 0.744 | 0.0317 | 388,909,545 |
| 40% | 0.603 | 0.790 | 0.0281 | 327,618,666 |

At 20%, the loss implied by the observed outcomes on approved loans is 590,276,715, so the model's expected loss overstates it by about 7%. <!-- not-a-claim -->

### Ranking

| Model | ROC-AUC | 95% interval | [PR-AUC](docs/glossary.md#pr-auc) | 95% interval |
|---|---|---|---|---|
| Logistic regression | 0.752 | 0.745 to 0.759 | 0.227 | 0.216 to 0.238 |
| LightGBM | 0.769 | 0.762 to 0.775 | 0.254 | 0.242 to 0.265 |

Both models were scored on the same resampled test sets. The gap (LightGBM minus
logistic) is 0.013 to 0.020 of [ROC-AUC](docs/glossary.md#roc-auc) and 0.021 to 0.033 of
[PR-AUC](docs/glossary.md#pr-auc). Both intervals exclude zero, so LightGBM ranks
applicants better, by a small margin.

With `CODE_GENDER` as an input, LightGBM's ROC-AUC was 0.770, against 0.769 without it
([reports/gender_check.json](reports/gender_check.json)). An earlier version of this
README reported 0.736 and 0.734 from a 17,000-row sample. <!-- not-a-claim -->
The code that drew that sample was never committed, so those numbers can't be checked
again.

### History features

The base model reads one table, `application_train.csv`. Three more official Kaggle
tables describe each applicant's past: `bureau.csv` (credits at other lenders),
`previous_application.csv` (earlier Home Credit applications) and
`installments_payments.csv` (what was paid, and when). [history.py](src/credit_risk_scorecard/history.py)
turns each table into one row per applicant, with one function per table so a group can
be switched off. The bureau group has counts of active and closed credits, total and
mean debt, overdue amounts, debt to credit and days since the latest credit. The previous
group has approved and refused counts, the refusal rate, amount asked against amount
granted and days since the last decision. The installments group has mean and maximum
days late, the share paid late and the share underpaid.

`python -m credit_risk_scorecard.history_check` trains six LightGBM models on the same
rows and seed as the base model ([reports/history_check.md](reports/history_check.md)).
No feature reads `TARGET`, and each model scored the test part once. Applicants with no
rows in a table get zero for each count and the usual median fill for the rest. The
tables cover 85.7% (bureau), 94.6% (previous) and 94.8% (installments) of
applicants. Brier is on isotonic-calibrated PDs, because the raw scores are inflated by
class weighting.

The first five models use the base settings. The last row is tuned (next paragraphs).
The CV column is the mean ROC-AUC over folds of the train part, so it can be set next to
the test column. It is not a test number.

| Model | ROC-AUC | 95% interval | PR-AUC | 95% interval | Brier | 95% interval | CV ROC-AUC |
|---|---|---|---|---|---|---|---|
| base | 0.769 | 0.762 to 0.775 | 0.254 | 0.242 to 0.265 | 0.0673 | 0.0658 to 0.0690 | n/a |
| base + bureau | 0.772 | 0.765 to 0.778 | 0.261 | 0.250 to 0.274 | 0.0671 | 0.0655 to 0.0687 | n/a |
| base + previous | 0.771 | 0.765 to 0.778 | 0.258 | 0.246 to 0.270 | 0.0671 | 0.0656 to 0.0688 | n/a |
| base + installments | 0.772 | 0.765 to 0.779 | 0.257 | 0.246 to 0.269 | 0.0671 | 0.0656 to 0.0688 | n/a |
| all, untuned | 0.777 | 0.771 to 0.784 | 0.269 | 0.257 to 0.280 | 0.0666 | 0.0650 to 0.0682 | 0.7702 |
| all, tuned | 0.782 | 0.775 to 0.788 | 0.270 | 0.258 to 0.282 | 0.0665 | 0.0649 to 0.0681 | 0.7729 |

Gap to the base model, and tuned against untuned, from the same resampled test rows:

| Comparison | ROC-AUC gap | 95% interval | PR-AUC gap | 95% interval | Brier gap | 95% interval |
|---|---|---|---|---|---|---|
| base + bureau minus base | 0.0031 | 0.0014 to 0.0047 | 0.0075 | 0.0035 to 0.0115 | -0.0003 | -0.0004 to -0.0001 |
| base + previous minus base | 0.0027 | 0.0011 to 0.0045 | 0.0041 | 0.0009 to 0.0073 | -0.0002 | -0.0004 to -0.0001 |
| base + installments minus base | 0.0034 | 0.0017 to 0.0051 | 0.0034 | 0.0007 to 0.0062 | -0.0002 | -0.0003 to -0.0001 |
| all, untuned minus base | 0.0087 | 0.0061 to 0.0115 | 0.0149 | 0.0099 to 0.0201 | -0.0007 | -0.0010 to -0.0005 |
| all, tuned minus base | 0.0128 | 0.0101 to 0.0156 | 0.0161 | 0.0105 to 0.0215 | -0.0008 | -0.0011 to -0.0006 |
| all, tuned minus all, untuned | 0.0041 | 0.0027 to 0.0055 | 0.0012 | -0.0019 to 0.0043 | -0.0001 | -0.0002 to 0.0000 |

Every interval for ROC-AUC excludes zero, so each group helps a little. The three
single-group gaps add up to about the gap for all three groups, so the groups mostly
carry different information. No group alone is more than a small step. The Brier gap is
under 0.001, so the probabilities are barely better even though the ranking is.

### Tuning on the train part only

[history_tuning.py](src/credit_risk_scorecard/history_tuning.py) tries 24 random settings
(learning rate 0.02 to 0.05, number of leaves, minimum child samples, column share, row
share and L2 penalty). Each is scored by 5-fold stratified cross-validation on the train
part, with early stopping inside each fold. The test part is not read. The base settings
get the same folds: their mean CV ROC-AUC is 0.7702. The best of the 24 settings scores
0.7729. It uses learning rate 0.0331, 15 leaves,
minimum child samples 200, column share 0.78, row share 0.725 and L2 penalty
17.63. The final model was refitted on the whole train part with 940 trees, the
median of the best iteration counts across folds. Every search row is in
[reports/history_tuning.json](reports/history_tuning.json).

On the test part the tuned model gains 0.0041 ROC-AUC over the untuned one, and the paired interval
(0.0027 to 0.0055) excludes zero. The cross-validation gain is smaller than the test gain but points the
same way, so the tuning looks real and small. The PR-AUC interval includes zero, and the
Brier interval only touches it, so the tuning did not clearly improve either. The tuned model is 0.0128 ROC-AUC
above the base model (0.0101 to 0.0156).

With all three groups, [calibration](docs/glossary.md#calibration) still works. These rows are for the untuned model.
The raw score overstates risk as before, and both calibrators fix it:

| PDs on test | Mean PD | Brier | [ECE](docs/glossary.md#ece) | ROC-AUC |
|---|---|---|---|---|
| Raw (class-weighted) | 0.386 | 0.1797 | 0.3055 | 0.777 |
| [Platt scaling](docs/glossary.md#platt-scaling) | 0.080 | 0.0666 | 0.0033 | 0.777 |
| Isotonic | 0.080 | 0.0666 | 0.0021 | 0.777 |

The tuned model's isotonic ECE is 0.0020, against 0.0027 for the base model.

The top features by mean absolute [SHAP](docs/glossary.md#shap) value for the untuned model are below. Two history features reach the top
10: `PREV_GRANTED_TO_ASKED` (how much of the requested amount earlier approved applications
received) and `INST_SHARE_LATE` (the share of earlier installments paid late). The application
columns still hold 74.3% of total SHAP, the bureau group 8.0%, the previous group
10.6% and the installments group 7.1%.

1. `EXT_SOURCE_2` (0.327)
2. `EXT_SOURCE_3` (0.300)
3. `EXT_SOURCE_1` (0.170)
4. `ANNUITY_CREDIT_RATIO` (0.131)
5. `DAYS_EMPLOYED` (0.115)
6. `PREV_GRANTED_TO_ASKED` (0.110)
7. `AMT_GOODS_PRICE` (0.093)
8. `INST_SHARE_LATE` (0.082)
9. `AMT_ANNUITY` (0.081)
10. `NAME_EDUCATION_TYPE_Higher education` (0.070)

![SHAP summary with history features](reports/figures/history_shap_summary.png)

### Decisions with the history model

The tuned model has the higher cross-validated ROC-AUC, so it is the one rerun through the
20% decline rule, the expected-loss view and the group checks. The threshold comes from the
calibration part, as for the base model. The base rows match the earlier sections.

| Model | Threshold | Precision | Recall | Share declined | Brier | ECE |
|---|---|---|---|---|---|---|
| base | 0.600 | 0.220 | 0.532 | 0.195 | 0.0673 | 0.0027 |
| all, tuned | 0.597 | 0.224 | 0.550 | 0.198 | 0.0665 | 0.0020 |

| Summed over approved applicants | Raw PDs | Calibrated PDs | Implied by what happened |
|---|---|---|---|
| base | 4,312,985,709 | 642,168,648 | 633,364,511 |
| all, tuned | 4,011,558,767 | 611,306,488 | 600,424,146 |

The history model catches more defaulters at the same [decline rate](docs/glossary.md#decline-rate) and approves a loan book
with a lower loss implied by the outcomes. The amounts are in the data's own currency and rest on the same
assumed 45% loss given default as before.

Gender (the column is not a model input, as before):

| Group | n | Observed rate | Mean PD (base) | Mean PD (tuned) | Approval (base) | Approval (tuned) | Recall (base) | Recall (tuned) | FPR (base) | FPR (tuned) |
|---|---|---|---|---|---|---|---|---|---|---|
| F | 40,345 | 0.070 | 0.074 | 0.074 | 0.832 | 0.829 | 0.492 | 0.518 | 0.144 | 0.145 |
| M | 21,158 | 0.102 | 0.092 | 0.092 | 0.752 | 0.751 | 0.583 | 0.593 | 0.209 | 0.210 |

Age band:

| Group | n | Observed rate | Mean PD (base) | Mean PD (tuned) | Approval (base) | Approval (tuned) | Recall (base) | Recall (tuned) | FPR (base) | FPR (tuned) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20-29 <!-- not-a-claim --> | 8,975 | 0.115 | 0.116 | 0.115 | 0.650 | 0.658 | 0.679 | 0.682 | 0.307 | 0.298 |
| 30-44 <!-- not-a-claim --> | 24,664 | 0.090 | 0.088 | 0.088 | 0.774 | 0.771 | 0.578 | 0.593 | 0.191 | 0.193 |
| 45-59 <!-- not-a-claim --> | 20,778 | 0.066 | 0.066 | 0.066 | 0.860 | 0.855 | 0.429 | 0.453 | 0.120 | 0.123 |
| 60+ <!-- not-a-claim --> | 7,086 | 0.048 | 0.047 | 0.048 | 0.946 | 0.935 | 0.202 | 0.270 | 0.047 | 0.055 |

The group gaps barely move. Women are approved a little less and men about the same. The
recall rises for every group, most for applicants aged 60 and over. The predicted default
rates still match the observed ones in every group to within about a point. These are still one
split, with intervals for test-row noise only, so a small change in a gap is not evidence
that fairness got better or worse.

The deployed app and `models/pipeline.joblib` still use the application-only model. The
history models are an evaluation here, not a saved pipeline.

### Other random splits

The intervals above come from resampling the rows of one test part.
`python -m credit_risk_scorecard.split_check` repeats the whole pipeline on five random
splits: the headline run (seed 42) and seeds 1 to 4. The split seed and the LightGBM
seed change together ([reports/split_check.md](reports/split_check.md)).

| Seed | Logistic ROC-AUC | LightGBM ROC-AUC | Gap | LightGBM isotonic [ECE](docs/glossary.md#ece) |
|---|---|---|---|---|
| 42 | 0.752 | 0.769 | 0.016 | 0.0027 |
| 1 | 0.749 | 0.766 | 0.017 | 0.0018 |
| 2 | 0.746 | 0.766 | 0.020 | 0.0033 |
| 3 | 0.750 | 0.770 | 0.020 | 0.0030 |
| 4 | 0.740 | 0.760 | 0.020 | 0.0024 |

The gaps are computed before rounding. LightGBM's ROC-AUC ranges from 0.760 to 0.770
over the five splits (mean 0.766, standard deviation 0.004). The headline interval,
0.762 to 0.775, misses the low end: seed 4 falls below it. So resampling the test rows
understates how far a new split can move the result. LightGBM still ranks better on all
five, by 0.016 to 0.020 of ROC-AUC. The decline-rate recall stays between 0.524 and
0.541. Five splits is a small number, and all of them share the same applicants, so this
is not a test of new data.

### Binned scorecard baseline

Banks usually score with a binned logistic regression, so I built one as a second
baseline (`python -m credit_risk_scorecard.woe_scorecard`). Each input is cut into
bins on the train part only. Numeric bins are merged until the bad rate rises or falls
in one direction. Each bin gets a weight of evidence ([WoE](docs/glossary.md#woe)), and
each input gets an information value ([IV](docs/glossary.md#iv)). Inputs with an IV
under 0.02 are dropped. Inputs whose coefficient came out negative are then dropped one
at a time and the model is refit. Of 122 inputs, 73 fell below the IV cut, 19 were
dropped for sign, and 30 stayed. The points scale is 600 points at 50 to 1 good to bad
odds, and 20 points to double the odds. The full table is
[reports/scorecard_table.csv](reports/scorecard_table.csv).

| Model | ROC-AUC | 95% interval | Brier | [ECE](docs/glossary.md#ece) | Bad rate among approved |
|---|---|---|---|---|---|
| Binned scorecard | 0.743 | 0.736 to 0.750 | 0.0688 | 0.0026 | 5.09% |
| LightGBM, isotonic | 0.769 | 0.762 to 0.775 | 0.0673 | 0.0027 | 4.70% |

"Bad rate among approved" is the default rate of the applicants left after declining
the riskiest 20%. The threshold comes from the [calibration](docs/glossary.md#calibration) part. It declined 19.8% of
test applicants for the scorecard and 19.5% for LightGBM. Among all applicants the
default rate is 8.07%.

The paired gap (LightGBM minus scorecard) is 0.023 to 0.029 of ROC-AUC, so LightGBM
still ranks better. The binned scorecard also ranks below the plain logistic
regression above (0.743 against 0.752). Binning and the IV cut throw some signal away.
What the scorecard buys is a points table a reviewer can read line by line. Its
predicted rates need no calibration step, since it is fitted without class weights.

Train against test, the score's [PSI](docs/glossary.md#psi) is 0.0001. The largest
input PSI is 0.0004, on `EXT_SOURCE_2`. That is expected for a random split, and it
says nothing about drift over time.

### Convergence of the logistic regression

The first setup (features scaled but not centred, `saga` solver) hit its 1,000-
iteration cap. The current one (centred, `lbfgs`) converges in 227 iterations.
ROC-AUC is between 0.752 and 0.753 in all three runs in
[reports/logreg_convergence.md](reports/logreg_convergence.md), so the non-convergence
wasn't costing anything in ranking. The old setup also converges, in 149 iterations,
when the matrix is float32, so I can't say the missing centring was the cause.

### Calibration

A bank uses the predicted probability of default (PD) itself for provisions and
pricing, so the PD has to mean what it says. [Calibration](docs/glossary.md#calibration)
is the step that makes that true.

| LightGBM PDs on test | Mean PD | [Brier score](docs/glossary.md#brier-score) | [ECE](docs/glossary.md#ece) | ROC-AUC |
|---|---|---|---|---|
| Raw (class-weighted) | 0.395 | 0.1851 | 0.3145 | 0.769 |
| [Platt scaling](docs/glossary.md#platt-scaling) | 0.080 | 0.0673 | 0.0032 | 0.769 |
| [Isotonic regression](docs/glossary.md#isotonic-regression) | 0.080 | 0.0673 | 0.0027 | 0.768 |

The observed default rate on test is 8.07%. The Brier score is the mean squared gap
between the PD and the 0/1 outcome. ECE sorts applicants into 10 equal-sized groups by
PD and averages the gap between predicted and actual default rates. Calibration cuts
the Brier score by 64% and the ECE by 99%, and ROC-AUC barely changes. <!-- not-a-claim -->
PR-AUC does fall, from 0.254 to 0.244, because isotonic regression gives many
applicants the same PD. Decisions use the raw score, so they are not affected.

Platt and isotonic come out the same here. Isotonic is used for everything below. The
code comment says I chose it before looking at test results, because the calibration
split is large (61,502 rows). The git history can't confirm that: the choice and the
first test scoring of calibration came in the same commit
([ADR 0003](docs/decisions/0003-held-out-calibration-with-isotonic-regression.md)).

### Without class weighting

Every model above is class-weighted. `python -m credit_risk_scorecard.weighting_check`
trains the same two models on the same split with no weighting and changes nothing
else, so they are not retuned
([reports/weighting_check.md](reports/weighting_check.md)).

| LightGBM on test | ROC-AUC | PR-AUC | Mean PD | Brier | ECE |
|---|---|---|---|---|---|
| Weighted, raw | 0.769 | 0.254 | 0.395 | 0.1851 | 0.3145 |
| Unweighted, raw | 0.769 | 0.255 | 0.080 | 0.0672 | 0.0052 |
| Weighted, isotonic | 0.768 | 0.244 | 0.080 | 0.0673 | 0.0027 |
| Unweighted, isotonic | 0.768 | 0.244 | 0.080 | 0.0673 | 0.0030 |

The weighting did not help the ranking. The paired ROC-AUC difference (weighted minus
unweighted) is -0.0001 for LightGBM (95% interval -0.0014 to +0.0012) and -0.0001 for
logistic regression (-0.0007 to +0.0005). Both intervals include zero. Logistic
regression's PR-AUC is lower with weighting (-0.0019, interval -0.0030 to -0.0006).
Without weighting, the raw scores are already close to the true rates, with no
calibration step. At the 20% [decline rate](docs/glossary.md#decline-rate), the unweighted model declines 0.197 of
applicants and catches 0.530 of defaulters, against 0.195 and 0.532 for the weighted
one.

So the weighting was not needed, and it is the reason the calibration step was. The
headline models keep it because dropping it would change every number above. This is
one split, and the intervals cover test-row noise only.

### A neural network challenger

`python -m credit_risk_scorecard.torch_check` trains a small PyTorch network (two hidden
layers of 128 and 64 units, dropout 0.3) on the same features and the same split, with no
class weighting, and scores it on the same test rows
([reports/torch_challenger.md](reports/torch_challenger.md)). It needs `pip install torch`.

| On test | ROC-AUC | PR-AUC | ECE |
|---|---|---|---|
| Logistic regression, weighted | 0.7524 | 0.2267 | 0.3411 |
| LightGBM, weighted | 0.7687 | 0.2537 | 0.3145 |
| PyTorch network, raw | 0.7537 | 0.2291 | 0.0071 |
| PyTorch network, isotonic | 0.7534 | 0.2218 | 0.0020 |

The network ranks about as well as the logistic regression and worse than LightGBM. Its
ROC-AUC is 0.0150 below LightGBM's (95% paired [bootstrap](docs/glossary.md#bootstrap) interval
-0.0181 to -0.0117, 300 resamples). Its raw scores are already close to the true rates, but that comes from
leaving out the class weights, as the section above shows for LightGBM, not from the
network. On these tabular features the boosted trees stay the better choice. This is one
split and one untuned setup.

### Operating point

| Raw-score threshold | Precision | Recall | Share declined |
|---|---|---|---|
| 0.30 | 0.118 | 0.897 | 0.614 |
| 0.40 | 0.142 | 0.800 | 0.455 |
| 0.50 | 0.175 | 0.685 | 0.316 |
| 0.60 | 0.220 | 0.532 | 0.196 |
| 0.70 | 0.281 | 0.341 | 0.098 |

The illustrative policy is the [decline rate](docs/glossary.md#decline-rate): decline
the riskiest 20% of applicants. The threshold for that (0.600) is set on the
calibration split, not on test. On test it declines 19.5% of applicants and catches
53.2% of the people who later had payment difficulties. 22.0% of those declined did.

### Expected loss at that threshold (illustrative)

[Expected loss](docs/glossary.md#expected-loss) = PD x [LGD](docs/glossary.md#lgd) x
exposure. The data has no recovery amounts, so LGD (loss given default) is set to 45%
and exposure to the full credit amount. Both are assumed values; neither is estimated
from the data. The amounts are in the data's own currency, which the dataset does not
name.

| Summed over approved applicants | Loss |
|---|---|
| Using raw PDs | 4,312,985,709 |
| Using calibrated PDs | 642,168,648 |
| Implied by what actually happened | 633,364,511 |

With the raw PDs, the expected loss is almost 7 times what the outcomes imply. With
calibrated PDs it is within 2%. That shows how far off provisions would be if anyone
used the raw scores. The close match for calibrated PDs is expected rather than a
separate test: the calibrator was fitted to make PDs match default rates on data drawn
the same way as the test part.

### Gender

`CODE_GENDER` used to be a model input, and it was the 8th most important feature by
[SHAP](docs/glossary.md#shap). It is now left out of the model and kept in the data
only for this check. `python -m credit_risk_scorecard.gender_check` trains the model
with and without it on the same split and compares the decisions at each model's own
20% decline threshold ([reports/gender_check.md](reports/gender_check.md)).

| Model | ROC-AUC | Group | Approval rate | Defaulters declined (recall) | Non-defaulters declined (false-positive rate) |
|---|---|---|---|---|---|
| With gender | 0.770 | Women | 0.845 | 0.475 | 0.131 |
| With gender | 0.770 | Men | 0.723 | 0.617 | 0.239 |
| Without gender | 0.769 | Women | 0.832 | 0.492 | 0.144 |
| Without gender | 0.769 | Men | 0.752 | 0.583 | 0.209 |

Dropping the column cost 0.002 of ROC-AUC (0.7703 to 0.7687) and narrowed the gaps. <!-- not-a-claim -->
The paired 95% interval on that cost is 0.0003 to 0.0028. It is small, but it does not
include zero on this test part. The gaps between men and women have intervals too, from
1,000 resamples of the test rows with each threshold held fixed. They cover sampling
noise on this split, not a new split or a new fit.

| Gap, men minus women | Approval rate | Defaulters declined (recall) | Non-defaulters declined (false-positive rate) |
|---|---|---|---|
| With gender | -0.122 (-0.129 to -0.115) | +0.142 (+0.115 to +0.171) | +0.108 (+0.100 to +0.114) |
| Without gender | -0.079 (-0.086 to -0.073) | +0.091 (+0.063 to +0.121) | +0.066 (+0.058 to +0.072) |

The intervals for the two models do not overlap on approval rate or on the
false-positive rate, so dropping the column did narrow those two gaps. On recall they
overlap, so the narrowing there is not shown. Men were still approved less often and
declined more often by mistake than women, and no interval comes near zero.

A gap remains, and part of it comes through other inputs. From the model's remaining
inputs, a logistic regression can tell men from women with ROC-AUC 0.876. Three inputs
are among the model's 20 most important and also correlated with gender:
`EXT_SOURCE_1` (SHAP rank 3, correlation with being male -0.20), `DAYS_BIRTH` (rank 9,
+0.15, as men in this data are younger) and `FLAG_OWN_CAR` (rank 20, +0.34 for owning a
car). Men also had payment difficulties more often in this data (10.2% against 7.0%),
so some gap would show up even if the model knew nothing about gender. This check can't
separate the two.

Dropping the column also shifted calibration by group. Calibrated PDs are now above
the observed rate for women (7.4% predicted, 7.0% observed) and below it for men (9.2%
and 10.2%). With the column, both were within 0.3 points.

### Age

At the same threshold, without gender:

| Age | Applicants | Observed default rate | Mean calibrated PD | Approval rate | Recall | False-positive rate |
|---|---|---|---|---|---|---|
| 20-29 <!-- not-a-claim --> | 8,975 | 0.115 | 0.116 | 0.650 | 0.679 | 0.307 |
| 30-44 <!-- not-a-claim --> | 24,664 | 0.090 | 0.088 | 0.774 | 0.578 | 0.191 |
| 45-59 <!-- not-a-claim --> | 20,778 | 0.066 | 0.066 | 0.860 | 0.429 | 0.120 |
| 60+ | 7,086 | 0.048 | 0.047 | 0.946 | 0.202 | 0.047 |

Age enters the model directly through `DAYS_BIRTH`. Applicants aged 20 to 29 <!-- not-a-claim -->
who had no payment difficulties are declined 30.7% of the time (95% interval 29.8% to
31.9%), against 4.7% (4.2% to 5.2%) for those over 60. The gap between those two bands
is 0.261 (0.250 to 0.273), so it is not noise on this split.
In every age band, the mean calibrated PD is close to the observed default rate (see
the table). Age is also a prohibited ground of
discrimination under the Canadian Human Rights Act. I've left `DAYS_BIRTH` in and
reported its effect; whether a lender could use it is a legal question this repo
doesn't answer.

### What the model relies on

The top features by mean absolute SHAP value (2,000 test rows) are the three external
credit scores (`EXT_SOURCE_3`, `EXT_SOURCE_2`, `EXT_SOURCE_1`), then
`ANNUITY_CREDIT_RATIO` (one of three ratios added in [features.py](src/credit_risk_scorecard/features.py)),
goods price, employment length and annuity. The full list is in
[reports/results.md](reports/results.md).

![SHAP summary](reports/figures/shap_summary.png)

The chart ranks each input by how much it moves a typical prediction, on average,
across 2,000 test applicants.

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

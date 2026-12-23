# Model card, by the headings of OSFI Guideline E-23

This card covers the lean champion (one calibrated LightGBM) and the [WoE](glossary.md#woe) scorecard that
sits beside it as the bank benchmark. The v2 blend is the reference ranker. The newest model
ranks better, and its numbers are in [results in full](results_in_full.md#full-loan-history).
This card stays with the lean champion because one model is easier to explain. An older
[model card](../MODEL_CARD.md) covers the application-only models.

Every number here has a row in [CLAIMS.md](../CLAIMS.md). The row ids, such as LC4, are
in brackets. This is a portfolio project on public data. It is not a model in use at any
lender, and it follows the headings of OSFI Guideline E-23 (Model Risk Management) as an
exercise.

## 1. Purpose and use

- Purpose: Rank applicants by the chance of payment difficulties and give each one a
  probability of default (PD).
- Intended use: A decline cutoff at a chosen [decline rate](glossary.md#decline-rate), with three reasons for each
  declined applicant. The cutoff table has decline rates from 5% to 40% [LC16].
- Not for: Real lending, pricing, collections or limit setting. The applicants are
  Home Credit's, and the target is "had payment difficulties", not a formal default.
- Owner: Iliya Valizadeh. There is no second validator, which is the largest gap
  against E-23's expectation of independent review.
- Risk tier: Not assigned. A lender would set it from the size of the portfolio the
  model decides.

## 2. Data

- Kaggle Home Credit Default Risk, 307,511 applicants, 8.07% with payment difficulties
  [existing row: rows used].
- Seven tables joined per applicant. The lean model uses 291 inputs [LC8]: the
  application columns, history from other lenders, earlier applications and
  instalments, credit-card use and the last year of instalments and earlier decisions.
- One random split with a fixed seed, 60% train, 20% [calibration](glossary.md#calibration) and 20% test. The test
  part has 61,503 applicants and 4,965 of them had payment difficulties.
- No application dates exist, so no split by time is possible. Gender is kept out of
  the model and used only for the group check.
- Inputs known to carry other information: the three outside credit scores are
  third-party and their construction is unknown [rank 28 in `whats_weak.md`].

## 3. Methodology

- Champion: One LightGBM, 962 trees, seed 42, settings carried over from the v2
  tuning. The three families whose removal moved CV [ROC-AUC](glossary.md#roc-auc) by 0.0005 or less were
  dropped. Risk may not rise as any outside credit score rises (monotone constraint).
  Three candidates were compared by 5-fold CV on the train part [LC1]. The choice was
  written to `reports/lean_protocol.json` before the test part was scored [LC2].
- Calibration: [Platt scaling](glossary.md#platt-scaling) fitted on out-of-fold predictions on the train part.
  Platt and isotonic were within 0.0001 of [Brier score](glossary.md#brier-score) in CV [LC3]. <!-- not-a-claim -->
- Benchmark: A WoE logistic scorecard with 30 features [LC13], scaled to 600 points
  at 50 to 1 odds with 20 points to double the odds [LC14].
- Reason codes: TreeSHAP for the champion, and points lost against the best bin for
  the scorecard. Both give three reasons per declined applicant.
- Second look: The test part was already scored once for the v2 models, so the
  champion's test result is a second look at the same part, not a fresh holdout.

## 4. Performance

| Model | Test ROC-AUC | 95% interval |
|---|---|---|
| Lean champion [LC4] | 0.788 | 0.781 to 0.795 |
| v2 blend [LC5] | 0.790 | 0.784 to 0.796 |
| WoE scorecard [LC11] | 0.743 | 0.736 to 0.750 |

- Lean minus blend is -0.0018 (-0.0032 to -0.0004) [LC6]. Lean minus scorecard is 0.0453
  (0.0410 to 0.0498) [LC12].
- Calibration on the test part: Brier 0.0658 and [ECE](glossary.md#ece) 0.0035, mean predicted PD 0.0827
  against 0.0807 observed [LC7]. The scorecard has Brier 0.0688 and ECE 0.0026 [LC13].
- At the 20% decline rule the champion catches 0.565 of the applicants who had payment
  difficulties [LC9]. The default rate among approved is 0.0437 and the [expected loss](glossary.md#expected-loss)
  on approved loans is 632,910,646 against 590,276,715 implied by the outcomes
  [LC16, LC17]. Loss uses 45% loss given default and the full credit amount.
- Score bands for the scorecard: the default rate falls from 0.256 in band 1 to 0.015 in
  band 10 and falls at every step on the train and the test part [LC15].
- Fairness at the 20% cutoff: adverse impact ratio 0.914 for men against women, and 0.706
  for ages 20 to 29 against the best-treated age band, below the 0.8 line [LC18, LC23].
  The scorecard's ratio for ages 20 to 29 is 0.601 [LC19].

## 5. Limitations

- The split is random, not by time, so no out-of-time result exists (weakness 1, 23).
- The model leans on the outside credit scores [rank 28 in `whats_weak.md`].
- Age is a direct input, and the youngest band falls below the 0.8 line (weakness 31). The
  newest model in the README was trained again without age, marital and family status.
- The champion trails the blend by 0.0018 of ROC-AUC and has a worse ECE than the blend
  and the scorecard [LC6, LC7, LC13] (weakness 30).
- The scorecard sees no history, so its gap to the champion mixes the model class and the
  inputs (weakness 33).
- Reason codes compare an applicant with the typical applicant. They are not legal
  adverse-action wording (weakness 34). The lean model median-fills a missing outside
  score, so it cannot say "not on file".
- The full list is in [whats_weak.md](whats_weak.md).

## 6. Monitoring plan

Proposed, not run. The thresholds are common starting points and have not been validated
for this model [LC22].

| Check | Frequency | Green | Amber | Red |
|---|---|---|---|---|
| Score [PSI](glossary.md#psi) against the train out-of-fold scores | Monthly | below 0.10 | 0.10 to 0.25 | above 0.25 |
| CSI of the 10 inputs with the most gain | Monthly | below 0.10 | 0.10 to 0.25 | above 0.25 |
| Observed default rate against mean predicted PD, by score band | Quarterly | within the band's interval | outside it once | outside it twice running |
| ROC-AUC on matured loans | Quarterly | within the test interval | below it once | below it twice running |
| Adverse impact ratio by gender and age band | Quarterly | 0.8 or above | below 0.8 once | below 0.8 twice running |

On the test part the score PSI is 0.0020 and the largest CSI among the 10 top inputs is
0.0004 [LC10]. These are two random parts of one table, so they only show that the code
works. They are not evidence of stability over time. Red means the model is reviewed
before more decisions use it. Amber means a named person looks at the drivers within a
month. Refit is not triggered by PSI alone.

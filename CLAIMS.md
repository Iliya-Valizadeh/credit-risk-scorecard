# Claims

Every number in this repo's Markdown files has a row here. Each row says where the
number comes from and which command makes that file. `make check-docs` fails if a
number in the docs has no row, or if a row does not match its source.

Small whole numbers (0 to 10), years, dates and version numbers are skipped. To skip
one line by hand, add the comment `<!-- not-a-claim -->` to it.

| Claim | Value | Source | Command |
|---|---|---|---|
| Rows used, features, default rate | 307,511; 244; 8.07% | `reports/metrics.json#data` | `make eval` |
| Rows by split | 184,506 train; 61,502 [calibration](docs/glossary.md#calibration); 61,503 test | `reports/metrics.json#data` | `make eval` |
| Split shares (docstring) | 60%, 20%, 20% | `src/credit_risk_scorecard/model.py` | `make eval` |
| `DAYS_EMPLOYED` sentinel | 365243 | `src/credit_risk_scorecard/features.py` | `make eval` |
| Random seed | 42 | `src/credit_risk_scorecard/config.py` | `make eval` |
| [Bootstrap](docs/glossary.md#bootstrap) resamples and interval width | 1,000; 95% | `src/credit_risk_scorecard/evaluate.py` | `make eval` |
| Illustrative [decline rate](docs/glossary.md#decline-rate) | 20% | `src/credit_risk_scorecard/model.py` | `make eval` |
| LightGBM hyperparameters | 600 trees; 0.02 learning rate; 31 leaves | `src/credit_risk_scorecard/model.py` | `make eval` |
| Assumed [LGD](docs/glossary.md#lgd) | 45% | `src/credit_risk_scorecard/expected_loss.py` | `make eval` |
| Test coverage floor | 99% | `pyproject.toml` | `make test` |
| [ROC-AUC](docs/glossary.md#roc-auc) and [PR-AUC](docs/glossary.md#pr-auc) by model, with 95% intervals | 0.752 (0.745-0.759); 0.227 (0.216-0.238); 0.769 (0.762-0.775); 0.254 (0.242-0.265) | `reports/metrics.json` | `make eval` |
| Gap between models (bootstrap) | 0.013 to 0.020 ROC-AUC; 0.021 to 0.033 PR-AUC | `reports/metrics.json#bootstrap` | `make eval` |
| Calibration table (raw, Platt, isotonic) | 0.395; 0.1851; 0.3145; 0.080; 0.0673; 0.0032; 0.0027; 0.768; 0.769 | `reports/metrics.json#calibration` | `make eval` |
| LightGBM without class weighting (ROC-AUC, PR-AUC, mean PD, Brier, [ECE](docs/glossary.md#ece); raw, then isotonic) | 0.769; 0.255; 0.080; 0.0672; 0.0052; 0.768; 0.244; 0.080; 0.0673; 0.0030 | `reports/weighting_check.json#unweighted` | `python -m credit_risk_scorecard.weighting_check` |
| Class weighting, weighted minus unweighted (paired 95% intervals: LightGBM ROC-AUC; logistic regression ROC-AUC; logistic regression PR-AUC) | 0.0001; 0.0014; 0.0012; 0.0007; 0.0005; 0.0019; 0.0030; 0.0006 | `reports/weighting_check.json#paired_differences` | `python -m credit_risk_scorecard.weighting_check` |
| Decisions at the 20% decline rate, unweighted then weighted (share declined, recall) | 0.197; 0.530; 0.195; 0.532 | `reports/weighting_check.json` | `python -m credit_risk_scorecard.weighting_check` |
| Five random splits, per seed (logistic ROC-AUC, LightGBM ROC-AUC, gap, isotonic ECE; seeds 42, 1, 2, 3, 4) | 0.752; 0.769; 0.016; 0.0027; 0.749; 0.766; 0.017; 0.0018; 0.746; 0.766; 0.020; 0.0033; 0.750; 0.770; 0.020; 0.0030; 0.740; 0.760; 0.020; 0.0024 | `reports/split_check.json#per_seed` | `python -m credit_risk_scorecard.split_check` |
| LightGBM ROC-AUC over the five splits (mean, SD, min, max), the gap range and the recall range | 0.766; 0.004; 0.760; 0.770; 0.016; 0.020; 0.524; 0.541 | `reports/split_check.json#spread` | `python -m credit_risk_scorecard.split_check` |
| Isotonic PR-AUC after calibration | 0.244 | `reports/metrics.json#calibration.isotonic.pr_auc` | `make eval` |
| Outside-score LightGBM and logistic regression test ROC-AUC, with 95% interval for the LightGBM | 0.726; 0.719 to 0.734; 0.722 | `reports/beyond_outside_scores.json#test.arms` | `python -m credit_risk_scorecard.beyond_outside_scores` |
| Full v2 LightGBM test ROC-AUC (rounded) | 0.789 | `reports/beyond_outside_scores.json#test.arms` | `python -m credit_risk_scorecard.beyond_outside_scores` |
| Paired test ROC-AUC difference, full v2 LightGBM minus outside-score LightGBM, with 95% interval | 0.0628; 0.0578 to 0.0679 | `reports/beyond_outside_scores.json#test.differences` | `python -m credit_risk_scorecard.beyond_outside_scores` |
| Test ROC-AUC without any outside score or feature built from them, with 95% interval | 0.762; 0.755 to 0.768 | `reports/beyond_outside_scores.json#test.arms` | `python -m credit_risk_scorecard.beyond_outside_scores` |
| Paired test ROC-AUC difference, full v2 LightGBM minus the model without outside scores, with 95% interval | 0.0272; 0.0230 to 0.0308 | `reports/beyond_outside_scores.json#test.differences` | `python -m credit_risk_scorecard.beyond_outside_scores` |
| CV ROC-AUC on the train part, one seed (outside scores alone, logistic regression, without outside scores, full model) | 0.7218; 0.7161; 0.7546; 0.7819 | `reports/beyond_outside_scores.json#cv` | `python -m credit_risk_scorecard.beyond_outside_scores` |
| Observed default rate on test | 8.07%; 0.0807 | `reports/metrics.json#calibration.observed_default_rate_test` | `make eval` |
| Operating point (threshold, precision, recall, flag rate) | 0.600; 22.0%; 0.2197; 53.2%; 0.5317; 19.5%; 0.1954 | `reports/metrics.json#operating_point` | `make eval` |
| Threshold table | 0.30; 0.40; 0.50; 0.60; 0.70; 0.118; 0.897; 0.142; 0.800; 0.175; 0.685; 0.220; 0.532; 0.281; 0.341; 0.614; 0.455; 0.316; 0.196; 0.098 | `reports/metrics.json#threshold_table` | `make eval` |
| [Expected loss](docs/glossary.md#expected-loss) (raw, calibrated, implied) | 4,312,985,709; 642,168,648; 633,364,511 | `reports/metrics.json#expected_loss` | `make eval` |
| With/without gender LightGBM ROC-AUC | 0.770; 0.769; 0.7703; 0.7687 | `reports/gender_check.json` | `python -m credit_risk_scorecard.gender_check` |
| Gender group decisions (approval, recall, false-positive rate) | 0.845; 0.723; 0.475; 0.617; 0.131; 0.239; 0.832; 0.752; 0.492; 0.583; 0.144; 0.209 | `reports/gender_check.json` | `python -m credit_risk_scorecard.gender_check` |
| Gender predictability from remaining inputs | 0.876 | `reports/gender_check.json#gender_predictability_auc` | `python -m credit_risk_scorecard.gender_check` |
| Gender-correlated top inputs ([SHAP](docs/glossary.md#shap) rank, correlation) | 3; -0.20; 9; 0.15; 20; 0.34 | `reports/gender_check.json#proxies` | `python -m credit_risk_scorecard.gender_check` |
| Observed default rate by gender | 10.2%; 7.0% | `reports/gender_check.json` | `python -m credit_risk_scorecard.gender_check` |
| Calibrated PD by gender | 7.4%; 7.0%; 9.2%; 10.2% | `reports/gender_check.json` | `python -m credit_risk_scorecard.gender_check` |
| ROC-AUC cost of dropping `CODE_GENDER` (paired 95% interval) | 0.0015; 0.0003; 0.0028 | `reports/gender_check.json#intervals.roc_auc_with_minus_without` | `python -m credit_risk_scorecard.gender_check` |
| Gap in decisions, men minus women, with 95% intervals (approval rate, recall, false-positive rate; with gender, then without) | 0.122; 0.129; 0.115; 0.142; 0.115; 0.171; 0.108; 0.100; 0.114; 0.079; 0.086; 0.073; 0.091; 0.063; 0.121; 0.066; 0.058; 0.072 | `reports/gender_check.json#intervals` | `python -m credit_risk_scorecard.gender_check` |
| Age-band decisions (n, observed rate, mean PD, approval, recall, false-positive rate) | 8,975; 24,664; 20,778; 7,086; 0.115; 0.090; 0.066; 0.048; 0.116; 0.088; 0.650; 0.774; 0.860; 0.946; 0.679; 0.578; 0.429; 0.202; 0.307; 0.191; 0.120; 0.047 | `reports/metrics.json#fairness.age_band` | `make eval` |
| Decline rate by age, 20-29 vs 60+ | 30.7%; 4.7% | `reports/metrics.json#fairness.age_band` | `make eval` |
| Age gap in non-defaulters declined, 20-29 minus 60+, with 95% interval | 0.261; 0.250; 0.273 | `reports/gender_check.json#intervals.without_gender.age_gap_20_29_minus_60plus` | `python -m credit_risk_scorecard.gender_check` |
| 95% intervals on the false-positive rate, 20-29 and 60+ | 29.8%; 31.9%; 4.2%; 5.2% | `reports/gender_check.json#intervals.without_gender.age_band` | `python -m credit_risk_scorecard.gender_check` |
| SHAP sample size | 2,000 | `src/credit_risk_scorecard/model.py` | `make eval` |
| Logistic regression convergence (iterations, ROC-AUC) | 1,000; 149; 227; 0.7533; 0.7524; 0.752; 0.753 | `reports/logreg_convergence.md` | `python -m credit_risk_scorecard.logreg_check` |
| PyTorch challenger on test (ROC-AUC, PR-AUC, [ECE](docs/glossary.md#ece): logistic regression, LightGBM, network raw, network isotonic) | 0.7524; 0.2267; 0.3411; 0.7687; 0.2537; 0.3145; 0.7537; 0.2291; 0.0071; 0.7534; 0.2218; 0.0020 | `reports/torch_challenger.md` | `python -m credit_risk_scorecard.torch_check` |
| PyTorch network minus LightGBM, ROC-AUC (paired bootstrap interval, resamples) | 0.0150; -0.0181 to -0.0117; 300 | `reports/torch_challenger.md` | `python -m credit_risk_scorecard.torch_check` |
| PyTorch network layers and dropout | 128; 64; 0.3 | `src/credit_risk_scorecard/torch_check.py` | `python -m credit_risk_scorecard.torch_check` |
| Retrain trigger (lower bound of test interval) | 0.762 | `reports/metrics.json#bootstrap.roc_auc.lightgbm.lo` | `make eval` |
| Binned scorecard inputs (candidates, dropped for low [IV](docs/glossary.md#iv), dropped for sign, kept; IV cut) | 122; 73; 19; 30; 0.02 | `reports/woe_metrics.json` | `python -m credit_risk_scorecard.woe_scorecard` |
| Binned scorecard points scale (points at odds, points to double odds) | 600; 50; 20 | `reports/woe_metrics.json#points` | `python -m credit_risk_scorecard.woe_scorecard` |
| Binned scorecard ROC-AUC by model, with 95% intervals | 0.743 (0.736-0.750); 0.769 (0.762-0.775) | `reports/woe_metrics.json#roc_auc` | `python -m credit_risk_scorecard.woe_scorecard` |
| Gap, LightGBM minus binned scorecard (bootstrap) | 0.023 to 0.029 ROC-AUC | `reports/woe_metrics.json#roc_auc.gap_lightgbm_minus_scorecard_ci` | `python -m credit_risk_scorecard.woe_scorecard` |
| Binned scorecard and isotonic LightGBM calibration (Brier, [ECE](docs/glossary.md#ece)) | 0.0688; 0.0026; 0.0673; 0.0027 | `reports/woe_metrics.json#calibration` | `python -m credit_risk_scorecard.woe_scorecard` |
| Bad rate among approved at about a 20% decline rate (scorecard, LightGBM; share declined; all applicants) | 5.09%; 4.70%; 19.8%; 19.5%; 8.07% | `reports/woe_metrics.json#approved_bad_rate_at_20pct_decline` | `python -m credit_risk_scorecard.woe_scorecard` |
| Train-vs-test [PSI](docs/glossary.md#psi) (score, largest input) | 0.0001; 0.0004 | `reports/woe_metrics.json#psi_train_vs_test` | `python -m credit_risk_scorecard.woe_scorecard` |
| History ablation (per model: ROC-AUC, interval, PR-AUC, interval, Brier, interval; CV ROC-AUC for the last two) | 0.769; 0.762 to 0.775; 0.254; 0.242 to 0.265; 0.0673; 0.0658 to 0.0690; 0.772; 0.765 to 0.778; 0.261; 0.250 to 0.274; 0.0671; 0.0655 to 0.0687; 0.771; 0.765 to 0.778; 0.258; 0.246 to 0.270; 0.0671; 0.0656 to 0.0688; 0.772; 0.765 to 0.779; 0.257; 0.246 to 0.269; 0.0671; 0.0656 to 0.0688; 0.777; 0.771 to 0.784; 0.269; 0.257 to 0.280; 0.0666; 0.0650 to 0.0682; 0.7702; 0.782; 0.775 to 0.788; 0.270; 0.258 to 0.282; 0.0665; 0.0649 to 0.0681; 0.7729 | `reports/history_check.json#arms` | `python -m credit_risk_scorecard.history_check` |
| History ablation gaps (per comparison: ROC-AUC, interval, PR-AUC, interval, Brier, interval; tuned minus base, tuned minus untuned) | 0.0031; 0.0014 to 0.0047; 0.0075; 0.0035 to 0.0115; -0.0003; -0.0004 to -0.0001; 0.0027; 0.0011 to 0.0045; 0.0041; 0.0009 to 0.0073; -0.0002; -0.0004 to -0.0001; 0.0034; 0.0017 to 0.0051; 0.0034; 0.0007 to 0.0062; -0.0002; -0.0003 to -0.0001; 0.0087; 0.0061 to 0.0115; 0.0149; 0.0099 to 0.0201; -0.0007; -0.0010 to -0.0005; 0.0128; 0.0101 to 0.0156; 0.0161; 0.0105 to 0.0215; -0.0008; -0.0011 to -0.0006; 0.0041; 0.0027 to 0.0055; 0.0012; -0.0019 to 0.0043; -0.0001; -0.0002 to 0.0000 | `reports/history_check.json#arms` | `python -m credit_risk_scorecard.history_check` |
| Headline ROC-AUC gaps (all, untuned minus base; tuned minus untuned; tuned minus base, with intervals) | 0.009; 0.004; 0.013; 0.010 to 0.016 | `reports/history_check.json#arms` | `python -m credit_risk_scorecard.history_check` |
| Tuning search (configs; CV ROC-AUC untuned, best; best settings: learning rate, leaves, min child samples, column share, row share, L2, trees) | 24; 0.7702; 0.7729; 0.0331; 15; 200; 0.78; 0.725; 17.63; 940 | `reports/history_tuning.json` | `python -m credit_risk_scorecard.history_tuning` |
| Tuning search space (learning rate range, early-stopping rounds, maximum trees) | 0.02; 0.05; 100; 2,000 | `src/credit_risk_scorecard/history_tuning.py` | `python -m credit_risk_scorecard.history_tuning` |
| Tuned minus untuned ROC-AUC on test | 0.0041 | `reports/history_check.json#arms` | `python -m credit_risk_scorecard.history_check` |
| Calibration with history features, untuned (raw, Platt, isotonic: mean PD, Brier, ECE, ROC-AUC) | 0.386; 0.1797; 0.3055; 0.777; 0.080; 0.0666; 0.0033; 0.777; 0.080; 0.0666; 0.0021; 0.777 | `reports/history_check.json#calibration_all` | `python -m credit_risk_scorecard.history_check` |
| Isotonic ECE, tuned history model and base model | 0.0020; 0.0027 | `reports/history_check.json#decision` | `python -m credit_risk_scorecard.history_check` |
| Top 10 SHAP features with history features, untuned | 0.327; 0.300; 0.170; 0.131; 0.115; 0.110; 0.093; 0.082; 0.081; 0.070 | `reports/history_check.json#shap_top10_all` | `python -m credit_risk_scorecard.history_check` |
| Share of SHAP by group (application, bureau, previous, installments) | 74.3%; 8.0%; 10.6%; 7.1% | `reports/history_check.json#shap_group_share_all` | `python -m credit_risk_scorecard.history_check` |
| Share of applicants with rows in each history table (bureau, previous, installments) | 85.7%; 94.6%; 94.8% | `reports/history_check.json#history_coverage` | `python -m credit_risk_scorecard.history_check` |
| Decline rule, base then tuned history model (threshold, precision, recall, share declined, Brier, ECE) | 0.600; 0.220; 0.532; 0.195; 0.0673; 0.0027; 0.597; 0.224; 0.550; 0.198; 0.0665; 0.0020 | `reports/history_check.json#decision` | `python -m credit_risk_scorecard.history_check` |
| Expected loss, base then tuned history model (raw PDs, calibrated PDs, implied by outcomes) | 4,312,985,709; 642,168,648; 633,364,511; 4,011,558,767; 611,306,488; 600,424,146 | `reports/history_check.json#decision` | `python -m credit_risk_scorecard.history_check` |
| Group tables, base against tuned history model (gender, then age band: n, observed rate, mean PD, approval rate, recall, FPR) | 40,345; 0.070; 0.074; 0.074; 0.832; 0.829; 0.492; 0.518; 0.144; 0.145; 21,158; 0.102; 0.092; 0.092; 0.752; 0.751; 0.583; 0.593; 0.209; 0.210; 8,975; 0.115; 0.116; 0.115; 0.650; 0.658; 0.679; 0.682; 0.307; 0.298; 24,664; 0.090; 0.088; 0.088; 0.774; 0.771; 0.578; 0.593; 0.191; 0.193; 20,778; 0.066; 0.066; 0.066; 0.860; 0.855; 0.429; 0.453; 0.120; 0.123; 7,086; 0.048; 0.047; 0.048; 0.946; 0.935; 0.202; 0.270; 0.047; 0.055 | `reports/history_check.json#decision` | `python -m credit_risk_scorecard.history_check` |
| Version 2 test ROC-AUC with 95% interval (base, current, v2 LightGBM, v2 blend) | 0.769; 0.762 to 0.775; 0.782; 0.775 to 0.788; 0.789; 0.783 to 0.795; 0.790; 0.784 to 0.796 | `reports/v2_final.json#arms` | `python -m credit_risk_scorecard.final_v2` |
| Version 2 test PR-AUC (base, current, v2 LightGBM, v2 blend) | 0.254; 0.270; 0.285; 0.288 | `reports/v2_final.json#arms` | `python -m credit_risk_scorecard.final_v2` |
| Version 2 paired ROC-AUC differences on the test part, with 95% intervals (blend minus current, blend minus base, LightGBM minus current, blend minus LightGBM) | 0.0086; 0.0062 to 0.0108; 0.0214; 0.0179 to 0.0248; 0.0076; 0.0051 to 0.0098; 0.0010; 0.0005 to 0.0015 | `reports/v2_final.json#differences` | `python -m credit_risk_scorecard.final_v2` |
| Test rows, defaulters in them, bootstrap resamples | 61,503; 4,965; 1,000 | `reports/v2_decision.json` | `python -m credit_risk_scorecard.final_v2` |
| Features with any gain in the v2 LightGBM, of 328 | 283; 328 | `reports/v2_final.json#importance` | `python -m credit_risk_scorecard.final_v2` |
| CV ROC-AUC on the train part (current, v2 LightGBM, blend) | 0.7730; 0.7826; 0.7832 | `reports/v2_tuning.json#cv` | `python -m credit_risk_scorecard.tune_v2` |
| Blend weight on LightGBM, CatBoost learning rate | 0.7; 0.05 | `reports/v2_protocol.json` | `python -m credit_risk_scorecard.tune_v2` |
| CV ROC-AUC change when one family is dropped from the full set (credit card, last year, application ratios, other lenders' monthly status, point-of-sale and cash) | -0.0013; -0.0025; 0.0001; 0.0005; 0.0001 | `reports/v2_feature_ablation.json#leave_one_family_out` | `python -m credit_risk_scorecard.ablation_v2` |
| Share of v2 LightGBM gain by family (application, application ratios, last year) | 0.378; 0.266; 0.103 | `reports/v2_final.json#importance.family_gain_share` | `python -m credit_risk_scorecard.final_v2` |
| Top 10 v2 LightGBM features by share of gain | 0.056; 0.048; 0.048; 0.036; 0.031; 0.030; 0.027; 0.024; 0.021; 0.017 | `reports/v2_final.json#importance.top10` | `python -m credit_risk_scorecard.final_v2` |
| Decision metrics at the 20% decline rule, current then v2 blend (share declined, recall, precision among declined, default rate among approved, accuracy, balanced accuracy), and accuracy of approving everyone | 0.198; 0.550; 0.224; 0.0453; 0.810; 0.692; 0.196; 0.566; 0.233; 0.0435; 0.815; 0.701; 0.0807; 0.919 | `reports/v2_decision.json#arms` | `python -m credit_risk_scorecard.final_v2` |
| Defaulters caught per 1,000 and defaults per 1,000 approved loans, current then v2 blend | 550; 566; 45.3; 43.5 | `reports/v2_decision.json` | `python -m credit_risk_scorecard.final_v2` |
| Decision differences, v2 blend minus current, with paired 95% intervals (recall; default rate among approved; loss on approved loans) | 0.0161; 0.0072 to 0.0249; -0.0017; -0.0026 to -0.0009; -18,005,806; -30,394,115 to -5,582,735 | `reports/v2_decision.json#v2 blend minus current` | `python -m credit_risk_scorecard.final_v2` |
| Loss implied by outcomes on approved loans, LGD 45%, current then v2 blend | 600,424,146; 582,418,340 | `reports/v2_decision.json#realised_loss_on_approved` | `python -m credit_risk_scorecard.final_v2` |
| Calibration on the test part, isotonic fitted on train out-of-fold scores (current then v2 blend: Brier, ECE; v2 blend mean predicted PD, observed rate) | 0.0664; 0.0014; 0.0656; 0.0025; 0.0822; 0.0807 | `reports/v2_final.json#calibration_isotonic_fitted_on_train_oof` | `python -m credit_risk_scorecard.final_v2` |
| LC1. CV ROC-AUC of the three lean candidates (unconstrained, monotone, monotone with colsample 0.2) | 0.7800; 0.7800; 0.7807 | `reports/lean_protocol.json#selection.candidates` | `python -m credit_risk_scorecard.lean_v2 choose` |
| LC2. Lean CV ROC-AUC, v2 blend CV ROC-AUC, mean paired fold difference (lean minus blend), tolerance for preferring a monotone model | 0.7807; 0.7832; -0.0025; 0.0005 | `reports/lean_protocol.json#cv_vs_v2_blend` | `python -m credit_risk_scorecard.lean_v2 choose` |
| LC3. Mean [Brier score](docs/glossary.md#brier-score) on held-out folds of the out-of-fold scores, Platt then isotonic | 0.0665; 0.0665 | `reports/lean_protocol.json#calibration.mean_brier_by_calibrator` | `python -m credit_risk_scorecard.lean_v2 choose` |
| LC4. Lean champion test ROC-AUC with 95% interval | 0.788 (0.781 to 0.795) | `reports/lean_final.json#roc_auc` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC5. v2 blend test ROC-AUC with 95% interval, as scored again in the lean run | 0.790 (0.784 to 0.796) | `reports/lean_final.json#v2_blend_roc_auc` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC6. Paired difference, lean minus blend, with 95% interval | -0.0018 (-0.0032 to -0.0004) | `reports/lean_final.json#difference_lean_minus_blend` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC7. Lean champion calibration on the test part (Brier, ECE, ECE before the Platt map, mean predicted PD, observed rate) | 0.0658; 0.0035; 0.2836; 0.0827; 0.0807 | `reports/lean_final.json#calibration` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC8. Lean champion feature count, declined applicants with reasons | 291; 12,099 | `reports/lean_final.json` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC8b. Trees in the lean champion | 962 | `reports/lean_final.json` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC9. Lean champion decision at the 20% decline rule (recall) | 0.565 | `reports/lean_final.json#decision` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC10. Score PSI train out-of-fold against test, train in-sample against test, largest CSI among the 10 top inputs | 0.0020; 0.0005; 0.0004 | `reports/lean_final.json#stability` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC11. [WoE](docs/glossary.md#woe) scorecard test ROC-AUC with interval, and LightGBM on the same application inputs | 0.743 (0.736 to 0.750); 0.769 | `reports/woe_metrics.json#roc_auc` | `python -m credit_risk_scorecard.woe_scorecard` |
| LC12. Champion minus scorecard, paired difference with 95% interval | 0.0453 (0.0410 to 0.0498) | `reports/bank_report.json#gap_champion_minus_scorecard` | `python -m credit_risk_scorecard.bank_run` |
| LC13. Scorecard Brier and ECE on the test part; scorecard features; scorecard declined with reasons; scorecard score PSI | 0.0688; 0.0026; 30; 12,162; 0.0001 | `reports/bank_report.json` | `python -m credit_risk_scorecard.bank_run` |
| LC14. Scorecard scaling (points at the base odds, good to bad odds at the base, points to double the odds) | 600; 50; 20 | `reports/bank_report.json#scaling` | `python -m credit_risk_scorecard.bank_run` |
| LC15. Scorecard bands: points from and to, applicants on the test part, default rate on the test part (bands 1 to 10) | 464 to 532; 6,119; 0.256; 532 to 544; 6,100; 0.147; 544 to 553; 6,082; 0.101; 553 to 560; 6,242; 0.086; 560 to 567; 6,193; 0.062; 567 to 574; 6,111; 0.051; 574 to 582; 6,146; 0.041; 582 to 590; 6,093; 0.030; 590 to 601; 6,180; 0.022; 601 to 665; 6,237; 0.015 | `reports/bank_report.json#score_bands` | `python -m credit_risk_scorecard.bank_run` |
| LC16. Champion cutoff table: approval rate, recall, default rate among approved, expected loss for decline rates 5% to 40% | 5%; 10%; 15%; 20%; 25%; 30%; 35%; 40%; 0.951; 0.228; 0.0656; 1,028,517,925; 0.903; 0.366; 0.0567; 871,232,718; 0.854; 0.476; 0.0495; 743,355,812; 0.803; 0.565; 0.0437; 632,910,646; 0.754; 0.633; 0.0392; 541,773,413; 0.702; 0.698; 0.0348; 458,225,247; 0.652; 0.744; 0.0317; 388,909,545; 0.603; 0.790; 0.0281; 327,618,666 | `reports/bank_report.json#cutoff.champion` | `python -m credit_risk_scorecard.bank_run` |
| LC17. Loss implied by outcomes on approved loans at the 20% decline rule, champion | 590,276,715 | `reports/bank_report.json#cutoff.champion` | `python -m credit_risk_scorecard.bank_run` |
| LC18. Champion fairness at the 20% cutoff by gender and age band (applicants, approval rate, default rate, default rate among approved, adverse impact ratio) | 40,345; 0.828; 0.070; 0.039; 1.000; 21,158; 0.757; 0.102; 0.055; 0.914; 8,975; 0.655; 0.115; 0.053; 0.706; 24,664; 0.774; 0.090; 0.045; 0.834; 20,778; 0.859; 0.067; 0.042; 0.926; 7,086; 0.928; 0.048; 0.036 | `reports/bank_report.json#fairness.champion` | `python -m credit_risk_scorecard.bank_run` |
| LC19. Scorecard adverse impact ratio for ages 20 to 29 | 0.601 | `reports/bank_report.json#fairness.scorecard` | `python -m credit_risk_scorecard.bank_run` |
| LC20. Predicted PD of five example declined applicants, champion | 0.3822; 0.5342; 0.2979; 0.2109; 0.3116 | `reports/reason_codes_lightgbm.csv` | `python -m credit_risk_scorecard.lean_v2 score` |
| LC21. Points lost by example applicant A, scorecard | 45.1; 33.7; 28.6 | `reports/reason_codes_scorecard.csv` | `python -m credit_risk_scorecard.bank_run` |
| LC22. PSI thresholds (watch, act) used in the monitoring plan | 0.10; 0.25 | `src/credit_risk_scorecard/stability.py` | none, set in code |
| LC23. Adverse impact ratio flag line | 0.8 | `src/credit_risk_scorecard/bank_report.py` | none, set in code |
| LC24. Rule for preferring the lean model: within this much test ROC-AUC of the blend | 0.002 | `src/credit_risk_scorecard/lean_v2.py` | none, set in code |
| LC25. Upper ages of the middle age bands | 44; 59 | `src/credit_risk_scorecard/fairness.py` | none, set in code |
| Ranks of the version 2 weaknesses in `docs/whats_weak.md` | 23; 25; 26; 27; 28; 29; 30; 31; 32; 33; 34 | `docs/whats_weak.md` | none, written by hand |
| Full-history test ROC-AUC with 95% interval (scorecard, version 2, full history) | 0.743; 0.736 to 0.750; 0.790; 0.784 to 0.796; 0.802; 0.796 to 0.808 | `reports/full_final.json#arms` | `make score-full` |
| Full history minus version 2, paired ROC-AUC difference on the test part | 0.0119; 0.0094 to 0.0144 | `reports/full_final.json#differences` | `make score-full` |
| Full history then version 2 at the 20% decline rule: share of later trouble found, trouble among approved loans | 59.7%; 56.6%; 4.06%; 4.35% | `reports/full_final.json#decision` | `make score-full` |
| Full history average predicted risk and real rate | 8.1%; 8.1% | `reports/full_final.json#calibration` | `make score-full` |
| Full-history feature count | 877 | `reports/full_final.json#n_features` | `make score-full` |
| Practice ROC-AUC of the full-history blend and the version 2 blend | 0.7972; 0.7832 | `reports/full_protocol.json#cv_vs_v2_blend` | `make score-full` |
| Quick check against full runs: groups, times faster | 7; 31 | `reports/feature_search.json#against_full_runs` | `make feature-search` |
| Full history, each model alone and the blend: test ROC-AUC with 95% interval (LightGBM, random splits, XGBoost, network, blend) | 0.8015; 0.7952 to 0.8071; 0.8009; 0.7947 to 0.8067; 0.8017; 0.7953 to 0.8073; 0.7945; 0.7878 to 0.8005; 0.8021; 0.7958 to 0.8077 | `reports/full_final.json#arms` | `make score-full` |
| Full history blend weights (LightGBM, random splits, XGBoost, network) | 40%; 10%; 30%; 20% | `reports/full_protocol.json#blend` | `make score-full` |
| Full history blend minus one LightGBM, then one LightGBM minus version 2, on the test part | 0.0005; 0.0000 to 0.0011; 0.0113 | `reports/full_final.json#differences` | `make score-full` |
| Full history calibration on the test part (Brier, ECE) | 0.0647; 0.0038 | `reports/full_final.json#calibration` | `make score-full` |
| One LightGBM with and without this loan's rate, payment and length: test ROC-AUC with 95% interval | 0.802; 0.795 to 0.807; 0.799; 0.792 to 0.804 | `reports/rate_leak.json#without_rate` | `python -m credit_risk_scorecard.rate_leak` |
| Drop in ROC-AUC without them, paired 95% interval | 0.0027; 0.0015 to 0.0039 | `reports/rate_leak.json#without_rate` | `python -m credit_risk_scorecard.rate_leak` |
| Brier score of the final model, and of the same guess for everyone | 0.0647; 0.0742 | `reports/rate_leak.json#calibration` | `python -m credit_risk_scorecard.rate_leak` |
| Columns that show this loan's rate, payment or length | 17 | `reports/rate_leak.json#without_rate.columns_removed` | `python -m credit_risk_scorecard.rate_leak` |
| Full history approval ratios at the 20% cutoff: men against women, ages 20 to 29 against the best-treated band, scorecard for the same ages | 0.907; 0.726 (73%); 0.601 | `reports/full_bank_report.json#fairness` | `make score-full` |
| Controls in total, passed at first, failed at first, fixed, passed now | 15; 8; 6; 5; 13 | `reports/control_summary.json` | `make pack` |
| Inputs that hold age, marital or family status, before and after | 42; 0 | `reports/control_tests.json` | `python -m credit_risk_scorecard.control_tests` |
| Approval of ages 20 to 29 against the best-treated band, before and after the fixes | 73%; 81% | `reports/control_tests.json` | `python -m credit_risk_scorecard.control_tests` |
| Declined people with a coded reason, and with a reason from age or family status, before the fixes | 9,468; 1,679 | `reports/control_tests.json` | `python -m credit_risk_scorecard.control_tests` |
| Largest gap between predicted and real risk in any tenth, before and after | 1.1; 0.8 points | `reports/control_tests.json` | `python -m credit_risk_scorecard.control_tests` |
| Decline rate before and after the age fix | 20%; 12% | `reports/age_fix.json#rules` | `python -m credit_risk_scorecard.age_fix` |
| Approved loans that go bad with one LightGBM, before and after the age fix | 4.11%; 5.17% | `reports/age_fix.json#rules` | `python -m credit_risk_scorecard.age_fix` |
| Approval ratio of ages 20 to 29 with one LightGBM: as built, without age and family status, and with fewer declines | 0.725; 0.709; 0.806 | `reports/age_fix.json#rules` | `python -m credit_risk_scorecard.age_fix` |
| Its 95% interval after the fix | 0.796 to 0.816 | `reports/age_fix.json#rules` | `python -m credit_risk_scorecard.age_fix` |
| Test ROC-AUC without age and family status, and the paired 95% interval of the drop | 0.799; 0.0016 to 0.0034 | `reports/age_fix.json` | `python -m credit_risk_scorecard.age_fix` |
| Inputs taken out: open age, hidden age, family | 12; 6; 24 | `reports/age_fix.json#columns_removed` | `python -m credit_risk_scorecard.age_fix` |

Numbers not traced above are marked `<!-- not-a-claim -->` in place, for one of three
reasons:

- They are historical figures quoted from git history that can't be regenerated (an
  old README's 17,000-row sample, and an old 0.40 fixed cutoff, both replaced long
  ago).
- They are policy suggestions the model card calls "common starting points, not
  values validated for this model" (the [PSI](docs/glossary.md#psi) monitoring thresholds).
- They are a plain-language difference between two numbers this file already traces
  (a percentage-point gap, or a percent reduction), and the checker matches numbers
  literally rather than doing arithmetic. Each such line names both numbers it was
  computed from, so it can still be checked by hand.

Example row, for the format only:
`| Test AUC | 0.58 (0.55 to 0.61) | reports/metrics.json#auc | make eval |`

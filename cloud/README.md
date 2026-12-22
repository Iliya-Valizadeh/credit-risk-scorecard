# Training on a free Kaggle machine

The full model needs more memory than my laptop has, so the heavy steps run in private
Kaggle notebooks.

1. `python cloud/send.py tables` builds every column and saves them with the outcomes of
   the train part only.
2. The settings and the blend are chosen on the train part and written to
   `reports/full_protocol.json`. That file is committed before anything else happens.
3. `python cloud/send.py refit --device cpu --models lgbm lgbm_et` and
   `python cloud/send.py refit --device cuda --models xgboost network` fit the locked
   models and give back one score per person.
4. `python cloud/collect.py` downloads the scores and joins them into one file.
5. `make score-full` checks that the scores belong to these people and that the saved model
   gives the same scores here. Only then does it read the test outcomes, once.

See [ADR 0007](../docs/decisions/0007-check-features-fast-and-train-elsewhere.md) for why.

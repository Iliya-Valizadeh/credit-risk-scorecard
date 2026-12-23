# Training on a free Kaggle machine

The full model needs more memory than my laptop has, so the heavy steps run in private
Kaggle notebooks.

1. `python cloud/send.py tables` builds every column and saves them with the outcomes of
   the train part only.
2. `python cloud/send.py practice` trains the candidates in `models.json` on five practice
   folds of the train part. `python cloud/lock.py` picks the blend from those scores and
   writes `reports/full_protocol.json`. That file is committed before anything else happens.
3. `python cloud/send.py refit --device cpu --models lgbm lgbm_et` and
   `python cloud/send.py refit --device cuda --models xgboost network` fit the locked
   models and give back one score per person.
4. `python cloud/collect.py` downloads the scores and joins them into one file.
5. `make score-full` checks that the scores belong to these people and that the saved model
   gives the same scores here. Only then does it read the test outcomes, once.

Two later checks use the same machine. `python cloud/send.py refit --models lgbm --without-age
--without-family` trains the model again without those inputs. `python cloud/send.py reasons`
gives back the reasons for each declined person.

See [ADR 0007](../docs/decisions/0007-check-features-fast-and-train-elsewhere.md) for why.

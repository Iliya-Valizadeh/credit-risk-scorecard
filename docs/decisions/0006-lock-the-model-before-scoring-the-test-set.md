# 0006: Lock the model before scoring the test set

Date: 2026-12-21. Status: accepted.

## Context

The test part has been scored many times in this repo, so earlier choices (the decline
rate, the calibrator, the tuned settings) were made after test numbers were in view.
[ADR 0004](0004-operating-point-is-a-20-percent-decline-rate.md) says so for the decline
rate, and rank 4 in [what's weak](../whats_weak.md) says so for the whole project.

Version 2 adds new feature families, a tuned LightGBM, a CatBoost model and a blend of
the two. Each of those is a place where a choice could drift toward whatever the test
part says. A reader cannot tell from the final numbers whether it did.

## Options

- Pick the final model, score the test part, and report. Quick, but the choice and the
  test score are not separated in the record.
- Pick the model on the [calibration](../glossary.md#calibration) part. This keeps the test part clean, but the
  calibration part is also needed for the decline threshold, and it is small next to
  the train part.
- Pick the model by 5-fold cross-validation on the train part alone, write the choice
  to a file, commit it, and only then score the test part.

## Decision

The third option. `tune_v2.py` chooses the LightGBM settings, the CatBoost settings and
the blend weight using the same 5 folds of the train part, and writes
`reports/v2_protocol.json` with the status "test set not yet scored", the chosen
settings, the cross-validated results, a hash of the ordered feature names and a hash of
each out-of-fold file. That file went into its own commit, `0e8ac7f`, before
`final_v2.py` was run.

`final_v2.py` refuses to start unless that file is intact and `reports/v2_final.json`
does not exist yet. So the test part is scored once per arm, from the locked choice.

Base and current are scored by the same run as a gate. If either did not reproduce its
earlier test [ROC-AUC](../glossary.md#roc-auc) to 3 decimals, the run stopped before any version 2 arm was scored.

## Consequences

- The git history shows the choice before the test result. A reader can check the order
  with `git log`.
- The first three runs of `final_v2.py` stopped at the gate, because "current" was
  being rebuilt with a different column order. No version 2 arm was scored in those
  runs. Fixing that meant refitting "current" with the code in `history_check.py`, and the
  fourth run passed the gate and wrote the report. This is recorded in
  [what's weak](../whats_weak.md).
- The lock covers version 2 only. The [decline rate](../glossary.md#decline-rate), the calibrator and the earlier
  tuning were still chosen before this record, and the test part has been seen by
  earlier work.
- A new idea after the test score means a new protocol file and a new test run, and the
  test part would no longer be untouched. Doing that is allowed, and has to be said in
  the README.

# 0007: Check new features fast, then train the big models elsewhere

Date: 2026-12-22. Status: accepted.

## Context

My laptop has 4 cores and 7 GB of memory. With all the loan history in the model, testing
one idea for a new feature took several minutes per group, and a full round of tuning took
hours. Most ideas do not work, so most of that time went to finding out that nothing
happened.

## Options

- Keep training everything on the laptop. Simple, but only a few ideas a day.
- Rent a server. Fast, but it costs money and nobody can repeat the work for free.
- Split the job. Screen ideas on the laptop with a rough test, and send only the good ones
  to a free Kaggle machine for the full test.

## Decision

The third option. `quick_check.py` trains one base model and saves its practice scores.
Each new group of columns then only has to improve on those scores, so a check takes
seconds. The same columns with their rows shuffled are checked next to it, which shows how
much of a gain is luck. The idea of boosting only the new columns comes from the
[OpenFE paper](https://arxiv.org/abs/2211.12507).

I compared it with the slow way on the groups I had already trained in full. The two put
the groups in the same order, and the quick check was many times faster. The numbers are in
[reports/feature_search.json](../../reports/feature_search.json).

Two rules came out of using it:

- Columns built from past outcomes need a stricter check. Shuffled rows cannot catch a
  column that has quietly seen the answer. `check_outcome_group` rebuilds such columns for
  every fold without that fold's outcomes. One group looked useful in the normal check and
  added nothing in the strict one, so it was dropped.
- A small gain depends on the starting model. The tool says "confirm with a full run"
  instead of calling it a win.

`finalists.py` runs the same training code on any machine. The Kaggle machine never gets
the [calibration](../glossary.md#calibration) or test outcomes. It sends back scores and one
saved model, and the final step here checks that the people match and that the saved model
gives the same scores on this machine before it reads a single test outcome.

## Consequences

- An idea costs seconds to reject, so more ideas get a fair try.
- Anyone with a free Kaggle account can repeat the training.
- There is one more place where things can go wrong, which is why the check on the returned
  scores stops the run if anything differs.

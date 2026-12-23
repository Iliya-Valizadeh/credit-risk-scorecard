# Risk assessment of the credit model

What could go wrong if this model decided real loans, what guards against it, and what is left.

I rated each risk twice. The first rating is the harm it could do with no checks. The second is
what is left with the checks that exist today. I did this on December 23, 2026 for the final
model. I also built the model, so someone independent should rate it again.

| # | Risk | No checks | What guards against it | Left today | Why |
|---|---|---|---|---|---|
| 1 | A group is treated unfairly because of age, gender, marital or family status | High | Controls F1, F2, F3 and M4 | Medium | People aged 20 to 29 are approved at 81% of the best group's rate. The line is 80%, so a small change could cross it. |
| 2 | A declined person can't understand why | High | Controls R1, R2 and R3 | Low | Everyone declined gets reasons in plain words. The program stops if one is missing. |
| 3 | The predicted risk is wrong, so good people are declined or bad loans approved | High | Controls M1 to M4 | Low | Every gap between predicted and real risk is under one point. |
| 4 | The model stops working when people or the economy change | High | The monitoring limits in the [model card](model_card.md). Control S1 can't be run | High | The data has no dates, so the model was never tested on later applicants. |
| 5 | A mistake stays hidden, because one person built and tested the model | High | Control G2, which fails | High | Nobody independent has reviewed it. |
| 6 | Wrong or missing data goes in | Medium | Controls D1 and D2 | Low | Every applicant has one score and the fake job lengths are gone. |
| 7 | The result looks better than it is, because the test data shaped the model | Medium | Control G1 | Low | Each choice was saved before the test part was scored. |
| 8 | Someone uses the model for a job it wasn't built for | High | The [model policy](model_policy.md) and the model record both say study only | Medium | It is a written rule. Nothing enforces it. |

## The answer

The model as a whole stays rated high. It should not decide real loans until risks 4 and 5 come
down. That takes two things:

- A reviewer who had no part in building it.
- Newer applicants with dates, to test the model on people who applied later.

The issue log gives those two issues a medium severity, because the model isn't in use. In real
use they would be high.

## Where the evidence is

- The 15 controls, with their limits and both rounds of results: `reports/control_tests.csv`.
- The seven issues, each with its cause, fix, retest, owner and status: the Issues sheet of
  `reports/control_pack.xlsx`.
- The full list of limits: [whats_weak.md](whats_weak.md).

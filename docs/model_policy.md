# Policy for the credit model

The rules for changing, testing and using this model. I wrote them for my own study, from OSFI
Guideline E-23. They are not a bank's policy.

## Who does what

Banks split risk work into three lines of defense, so that nobody checks only their own work.

| Line | Its job | Who does it here |
|---|---|---|
| First | Builds the model, runs the controls and fixes what fails | Iliya Valizadeh |
| Second | Challenges the first line, repeats the tests and can say no | Nobody yet |
| Third, internal audit | Checks that the first two did their jobs | Nobody yet |

## The rules

1. Write down the choice and commit it before the test data is scored.
2. No input may hold age, gender, marital or family status.
3. Run all 15 controls before a new version is published. A failed control of high severity
   blocks the version.
4. Every failed control becomes an issue with a cause, a severity, an owner and a status. It
   closes only after the same test passes.
5. If the model is ever used, check it against the green, amber and red limits in the
   [model card](model_card.md). At amber, find the cause within a month. At red, tell the second
   line and stop using the model until it has been reviewed.
6. Nobody approves their own model. Until a second line exists, the model is for study only.
7. An exception needs a written reason, an owner and an end date.
8. Rate the risks again each year, and after any change to the product, the data or the law.

## The record

Anyone can check whether these rules were followed. The [git](https://git-scm.com/) history dates
every choice, the control results are in `reports/control_tests.csv`, and the
[risk assessment](risk_assessment.md) says what is left.

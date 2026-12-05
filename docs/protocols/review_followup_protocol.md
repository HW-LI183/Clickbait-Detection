# Completed Reviews and Feature Validation Follow-Up

Recorded on December 4, 2026, before the new feature-validation fitting.
The local delivery directory is `D:\clickbait detection`.

## Completed Reviews

Preserve both submitted CSV files. Verify their 80 unique sample IDs,
distinct reviewer identities, complete allowed responses and rationales,
unchanged source text, and the sampling-key hash. The user's completion
statement supplies the assertion of independent human review; CSV files
alone cannot establish independence.

Summarize each category's observed agreement and Cohen's kappa, retaining
`uncertain` as a separate response. Report positive counts for each reviewer,
joint positives, and disagreements, overall and within each of the four
20-post diagnostic strata. Calculate agreement with the original binary
label separately for each reviewer's determinate responses and for the
subset where both reviewers agree on a determinate label.

These are descriptive sample counts. Equal sampling across error strata
does not estimate corpus-wide prevalence. Agreement is not adjudication,
and disagreement with the original label does not prove that label wrong.
Generate a separate private table with blank adjudication fields for every
disputed category. Do not fill those fields automatically, relabel training
data, or change the frozen test predictions.

## Feature Validation

Candidates are fixed from the completed training-only comparison:
the original C word representation, C plus seven writing counts, and C
plus all 15 numeric features. This choice does not use the new human review
categories or rationales. Compare both LR and linear SVM.

- Retain the frozen 13,506 training posts and 2,894 validation posts.
  No test post enters feature fitting, selection, or evaluation.
- Keep the historical word configuration, numeric definitions and scaling
  from the continuation protocol. Reuse its matrix-building functions.
- Select C from `(0.1, 1, 10)` and decision thresholds from
  `(0, -0.25, 0.25, -0.5, 0.5)` using mean training-fold Macro-F1.
  Use four stratified group folds with seed 20261204, the same folds for
  every candidate/model. Ties retain the first grid entry. Fit each encoder
  and numeric scaler inside its fitting partition.
- Both classifiers use the existing factory seed 20261121 and
  `max_iter=20000`. Fail on convergence warnings.
- Save all training-fold grid scores, assignments, and chosen settings
  before evaluating validation. Refit on all training rows; transform and
  score validation once per candidate/model with the selected threshold.
- Report Macro-F1, AP, clickbait precision/recall/F1, confusion matrices,
  and paired metric changes against each model's newly tuned C reference.
  This matched-budget reference can differ from the published C model,
  which was selected directly on validation with a larger C grid.
- Validation has already been inspected. This is an exploratory
  cross-split check, not an unused confirmation set or a new test result.
  Do not select a replacement primary model, adjust this grid after seeing
  validation, or compare training-fold scores directly with validation scores.
- Record input, source/dependency-script, protocol and prior-result hashes,
  seeds, environment, and thread limits before fitting. Use fresh private
  and public destinations; refuse to replace results.

No new body-only, article-only, swap or other body-mechanism experiment is
included. Transfer and Transformer benchmarking still require the separately
specified data, checkpoint, environment and length-policy prerequisites.

# Approved Exploratory Continuation

## Scope and frozen evidence

Approved on 2026-12-04 (Asia/Shanghai). Do not conduct the proposed body-only,
article-only, new body swaps, or other body-mechanism experiments. Existing
published results remain unchanged.

The active work is documentation and reproduction checks, feature ablation,
structured error-review preparation, and follow-up planning. No new model is
selected using the frozen test set. Validation results have already been
inspected and are exploratory, not an unused confirmation set.

## Training-only feature experiments

- Input: the frozen `records.jsonl` and `split_manifest.jsonl`, checked against
  their audit and `output/primary_evaluation.json`. Only `train` rows enter
  feature extraction, fitting, selection, or scoring.
- Seed: 20261204. Four outer and three inner stratified group folds. Inner
  seeds are seed + 100 + outer-fold index. Save every assignment.
- The historical word configuration is fixed: field vocabulary caps
  5,000/5,000/15,000, word 1-2 grams, `min_df=2`, sublinear TF, and equal
  relative field weights with existing block normalization.
- This configuration was previously selected using the full training split.
  The new folds therefore assess feature additions conditional on that fixed
  representation; they are not an unbiased re-evaluation of the original
  representation-selection procedure.
- Compare A, B, C; C plus body cosine; C plus two lexical overlaps; C plus
  body length ratio; C plus all four body relations; C plus seven writing
  features; and C plus all 15 numeric features. Also compare A/B/C with one
  additional teaser-only character TF-IDF block.
- Character settings are fixed before the new run: `analyzer="char"`, character
  3-5 grams, 25,000 terms, `min_df=2`, sublinear TF, L2 normalization,
  relative added-block weight 0.5. Do not silently substitute `char_wb`.
- Numeric features use the definitions in `engineered_features_protocol.md`.
  Fit a fresh shared relation vocabulary inside each fitting fold. Recompute
  cosine features; do not reuse full-training-fitted sidecar cosines.
  Fit `StandardScaler` inside the fitting fold and multiply an included
  numeric block by `1 / sqrt(number of included numeric columns)`. The
  four-relation block thus has the previously used scale 0.5.
- For both LR and linear SVM and every variant, the identical inner grid is
  C = 0.1, 1, 10 and decision thresholds = 0, -0.25, 0.25, -0.5, 0.5.
  Select by mean inner-fold Macro-F1; ties retain the earlier grid entry.
  Solvers use seed 20261121 as in the existing model factory and
  `max_iter=20000`; record convergence warnings and fail rather than score
  an unconverged fit.
- Refit encoders, scalers, and the selected model on the outer training
  partition, then evaluate the untouched outer partition.
- Primary exploratory summaries: four fold scores, mean and sample standard
  deviation of Macro-F1, AP, clickbait precision/recall/F1, and paired changes
  against the matching A/B/C baseline. Report the number of positive fold
  changes for both Macro-F1 and AP. Do not pool uncalibrated scores across
  separately fitted fold models to claim a single AP, or interpret four
  dependent training folds as a new independent test or significance test.
- Cache only aggregate-per-fold scores and selected settings in exclusive
  checkpoints. Resume only against identical input, code, protocol, grid,
  and runtime fingerprints. Published summaries refuse replacement.

## Reproduction checks

Use CPython 3.11.9 and the existing recorded NumPy 2.4.6, SciPy 1.17.1,
scikit-learn 1.9.1, joblib 1.6.0, and threadpoolctl 3.8.0 dependencies.
Thread limits are one. When the system interpreter is unavailable, a local
official Python 3.11.9 Windows embeddable runtime may use those dependencies.
Record its executable, version, and archive SHA-256 in the run manifest.

Run the repository unit tests, including new sensitivity-script tests.
Reproduce the existing validation sensitivity JSON in a fresh output and
compare it with the published artifact; do not overwrite the publication.

## Structured error review

Use the existing frozen LR A/C test predictions only; do not fit new models
or create new test predictions. With seed 20261204, sample up to 20 records
per disjoint stratum: corrected, introduced, persistent false positive,
persistent false negative. This is a balanced diagnostic sample, not a
prevalence estimate for all posts or all errors.

Create two identical-order blank text-review packets without gold labels,
model predictions, or sampling strata, plus a separate private key.
Reviewers assess extraction noise, vague/ironic teasers, charged wording,
possible truncation, label ambiguity, and other issues. Each category takes
0, 1, or uncertain, plus a proposed label and a rationale. Possible truncation
is not evidence that excluded text would change the prediction.

Require two distinct identified human reviewers and complete packets before
summarizing category agreement and Cohen's kappa. Save disagreements for
adjudication. No AI-generated labels will be reported as independent human
review. Without completed packets, report review preparation only.

## Later extensions and prerequisites

- Transfer: requires an identified, independently labeled newer or
  unseen-outlet corpus with usable teaser, title, and body fields, overlap
  checks against existing development/evaluation material, and a frozen
  evaluation protocol. No external transfer score exists yet.
- Transformer A/B/C benchmark: requires a pinned checkpoint and library
  environment, compute budget, and explicit handling of tokenizer lengths
  versus the current 1,000-word body cap. Do not compare a short truncated
  Transformer input with the full C input without disclosing the difference.
  The current continuation does not claim this benchmark has been trained.
- Neither extension is a reason to replace or retune the published primary
  results.

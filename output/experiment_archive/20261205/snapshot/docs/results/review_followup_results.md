# Human Review and Feature Validation Follow-Up

Date: December 4, 2026 (Asia/Shanghai).

Seven writing cues improved Macro-F1 and AP for both classifiers in the
exploratory validation follow-up. All 15 numeric features offered no further
Macro-F1 or AP gain there. The two completed human reviews identify extraction-quality
concerns and disagreements subsequently resolved through human adjudication.
See the [final adjudication results](adjudication_results.md); the first-round
statistics below are preserved. The frozen primary models,
predictions, and labels are unchanged.

## What Was Reviewed

The same 80 posts were independently reviewed in shuffled order: 20 corrected
LR A-to-C errors, 20 newly introduced errors, 20 persistent false positives,
and 20 persistent false negatives. Both submitted files passed checks for
exact unique IDs, complete allowed responses and rationales, distinct reviewer
identities, unchanged source text, and the original sampling-key hash.

The user's completion statement supplies the assertion of human independence.
The CSV contents cannot independently establish it. Original completed packets
remain private and unchanged in `data/error_review/`.

## Agreement and Observed Problems

| Category | A Positive | B Positive | Both Positive | Agreement | Cohen's Kappa |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extraction noise | 53 | 45 | 41 | 80.0% | 0.583 |
| Vague or ironic teaser | 36 | 20 | 17 | 72.5% | 0.421 |
| Charged wording | 24 | 3 | 3 | 73.8% | 0.167 |
| Possible truncation | 21 | 26 | 21 | 93.8% | 0.850 |
| Ambiguous label | 22 | 7 | 3 | 71.2% | 0.085 |
| Other issue | 26 | 9 | 7 | 73.8% | 0.280 |
| Proposed clickbait label | -- | -- | -- | 72.5% | 0.469 |

Kappa adjusts observed agreement for agreement expected from the reviewers'
response frequencies. Charged wording illustrates why both measures matter:
56 of 80 posts were jointly marked absent, yet the positive counts were 24
versus 3 and kappa was only 0.167. Label ambiguity also needs clearer shared
interpretation before adjudication: 22 versus 7 positives, with just 3 jointly
positive posts.

Extraction noise was jointly observed in 41 of the 80 selected posts. It
appeared in every diagnostic stratum: 14 corrected, 8 introduced, 11 persistent
FP and 8 persistent FN posts, each out of 20. This supports retaining
extraction quality as a concrete limitation. It does not assign a cause to
individual model errors or show the corpus-wide prevalence of noise.

Possible truncation had the closest agreement, with 21 jointly positive
posts. This is a judgment about the visible text, not proof that the
1,000-word cap caused an error or that adding excluded text would fix it.
No new truncation or body-mechanism experiment was conducted.

The [complete table](../../output/error_review/summary.md) and
[JSON record](../../output/error_review/summary.json) retain all diagnostic
strata, per-reviewer counts and source hashes. Categories can overlap.

## Label Disagreement and Adjudication

The reviewers proposed the same determinate label for 58 posts. In 37 cases
that label matched the corpus, and in 21 it differed. Reviewer A matched the
original label on 44 of 77 determinate responses; reviewer B on 51 of 80.
These are comparisons within a deliberately selected diagnostic sample,
not new accuracy estimates or proof that the corpus label is wrong.

There are 22 proposed-label disagreements. Across the six flags and label,
130 disputed cells involve 59 posts. The private
`data/error_review/adjudication.csv` contains those cells, both original
rationales and source text. Its adjudicator, final value and decision rationale
columns were initially blank and have now all been completed by the human
review process under the [review instructions](error_review_instructions.md).
The separate final report covers 76 determinate labels and four uncertain
labels; no AI-generated decision is presented as an adjudication.

The preparation-time manifest remains a historical record. The newer
[agreement summary](../../output/error_review_summary.json) records the
completed-review hashes and statistics. Neither model labels nor published
test predictions were edited.

## Feature Validation

The [follow-up protocol](../protocols/review_followup_protocol.md) fixes C,
C plus seven writing cues, and C plus all 15 numeric features from the prior
training-only results. All regularization and threshold selection uses four
training-group folds, followed by exploratory evaluation on the already-used
validation split. Human review observations are not used to select these
candidates or tune their parameters.

The run used 13,506 training posts and 2,894 validation posts. Each of the six
candidate/model combinations received the same C and threshold grid. All
three LR variants selected C = 1 and threshold = -0.5; all three SVM variants
selected C = 0.1 and threshold = -0.25. In this run those settings also match
the published C settings, and the new C reference reproduced its validation
Macro-F1 for both models.

| Input Features | LR Macro-F1 | SVM Macro-F1 | LR AP | SVM AP |
| --- | ---: | ---: | ---: | ---: |
| C word baseline | 0.7690 | 0.7723 | 0.6946 | 0.6976 |
| C plus seven writing cues | 0.7808 | 0.7848 | 0.7104 | 0.7145 |
| C plus all 15 numeric features | 0.7801 | 0.7848 | 0.7054 | 0.7089 |

Writing cues improved Macro-F1 by 1.18 points for LR and 1.25 for SVM, where
one point is 0.01. AP rose by 1.58 and 1.70 points. The improvements therefore
include ranking quality, not just the chosen classification threshold.

The full block had been slightly ahead in mean training-fold Macro-F1, but
that advantage did not carry into validation. LR's writing-only addition had
a slightly higher Macro-F1; the two SVM scores were essentially tied
(0.784804 versus 0.784769). Writing cues had higher AP for both classifiers
than the full block. This supports the seven cues as the compact candidate
for further independent evaluation, without declaring a new primary winner.
The full block did have higher SVM recall than the writing-only addition:
0.6953 versus 0.6853, with lower precision of 0.6585 versus 0.6653. That
trade-off should remain visible when comparing the two additions.

### Fewer Misses, More False Alarms

| Model | False Positives, C to Writing | False Negatives, C to Writing |
| --- | ---: | ---: |
| LR | 182 to 214 | 283 to 244 |
| SVM | 216 to 241 | 257 to 220 |

LR clickbait recall rose from 0.5951 to 0.6509, while precision fell from
0.6957 to 0.6801. SVM recall rose from 0.6323 to 0.6853, while precision fell
from 0.6717 to 0.6653. The gain is useful when finding more clickbait matters,
but it comes with additional false alarms. Do not describe the added features
as reducing every kind of error.

See the [complete validation table](../../output/feature_validation/summary.md)
and [JSON results](../../output/feature_validation/summary.json) for settings,
confusion matrices and source hashes. Training choices and all 90 grid cells
are preserved privately under `data/reproductions/feature_validation/`.
This validation split has already been used in previous analyses; the new
scores are exploratory, not independent confirmation or new test scores.

## Reproducibility and Remaining Work

All 60 unit tests passed before the follow-up run. The protocol and scripts
were saved to `D:\clickbait detection` before fitting. Original review-file
hashes are retained in the public aggregate records; source text and completed
adjudication remain ignored by Git.
The seven agreement/kappa calculations and stratum totals were independently
recalculated. Four training-fold assignments and all selected settings were
checked against the saved grid before validation scoring.

Human adjudication is complete in the [separate report](adjudication_results.md),
without changing these first-round counts or feature-validation results.
The later [Transformer benchmark](transformer_benchmark_results.md) and
[additional official holdout](official_holdout_results.md) are complete.
The latter is same-benchmark, same-period evidence; genuinely independent
newer/source transfer still requires suitable data. These secondary
evaluations leave the primary results and excluded body-mechanism scope unchanged.

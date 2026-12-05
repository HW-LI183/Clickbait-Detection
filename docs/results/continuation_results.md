# Exploratory Continuation Results

Run date: December 4, 2026 (Asia/Shanghai).

Seven simple writing cues produced consistent gains for both classifiers in
the training-only comparison. Using all 15 numeric features gave only a small
additional Macro-F1 gain over those seven cues. Character features also
helped, while length ratio alone contributed little. These are exploratory
training-fold findings; the primary test results remain unchanged.

## Scope

This continuation covers reproducibility checks, training-only feature
comparisons, and preparation for independent human error review. The published
primary A/B/C test comparison remains frozen. No new body-only, article-only,
body-swap, or other body-mechanism experiments were conducted.

The procedure was recorded before fitting in the
[continuation protocol](../protocols/continuation_protocol.md).

## Reproduction Checks

- All 54 repository unit tests passed, including fold separation, fitting-only
  encoders and scaling, matched tuning grids, no-overwrite guards, and error
  review preparation/summarization tests.
- A fresh run of the published validation sensitivity analysis reproduced the
  complete JSON object exactly. File bytes also matched after normalizing
  checkout CRLF line endings to LF.
- The six frozen models passed per-record score and decision verification on
  all 2,894 test posts each. The resulting primary table matched the published
  table after line-ending normalization. This was verification of existing
  predictions, not new test-based model selection.
- The verification invocation used zero warmups and two timing repetitions;
  these measurements are not presented as a new inference benchmark.

The public [verification record](../../output/continuation_reproduction.json)
records the environment, runtime archive digest, and comparison outcomes.
Local verification outputs are under ignored `data/reproductions/`.

The run used CPython 3.11.9 with the pinned
[exploratory dependencies](../../requirements-exploratory.txt), including
NumPy 2.4.6, SciPy 1.17.1, and scikit-learn 1.9.1. BLAS and OpenMP thread
limits were both one. This environment is recorded separately from the
historical primary-freeze environment.

## Training-Only Feature Comparisons

The experiment uses only the 13,506 frozen training posts, four outer
group-preserving folds, and three inner group-preserving folds to choose
regularization and decision thresholds. Both LR and SVM receive the same
search grid for all 12 input variants. Word, shared-relation, and character
encoders and numeric scaling are fitted inside each fitting partition.

The compared additions are body cosine, lexical overlap, length ratio, all
four body relations, seven teaser writing counts, all 15 numeric features,
and a teaser-only character 3-5-gram block added separately to A, B, and C.
The complete table and per-fold results are saved in
[the feature summary](../../output/exploratory_features/summary.md) and
[its JSON record](../../output/exploratory_features/summary.json).

### Results and Interpretation

The table reports mean outer-fold Macro-F1. Parentheses give the paired mean
change against the same model's C baseline, in absolute F1 points
(one point = 0.01).

| C Variant | LR Macro-F1 (Change) | SVM Macro-F1 (Change) |
| --- | ---: | ---: |
| Word TF-IDF baseline | 0.7382 | 0.7475 |
| Plus body cosine | 0.7533 (+1.51) | 0.7577 (+1.01) |
| Plus two lexical overlaps | 0.7447 (+0.65) | 0.7568 (+0.92) |
| Plus body length ratio | 0.7399 (+0.16) | 0.7481 (+0.06) |
| Plus all four body relations | 0.7486 (+1.04) | 0.7597 (+1.21) |
| Plus seven writing cues | 0.7642 (+2.60) | 0.7663 (+1.87) |
| Plus all 15 numeric features | 0.7650 (+2.67) | 0.7673 (+1.98) |
| Plus teaser character 3-5 grams | 0.7440 (+0.57) | 0.7561 (+0.86) |

**Writing cues were the strongest compact addition in this comparison.**
Both classifiers improved Macro-F1 and AP in all four outer folds. LR AP
increased from 0.6543 to 0.6898, and SVM AP from 0.6685 to 0.6925.
The seven cues count teaser words, question marks, exclamation marks,
digit-containing tokens, second-person pronouns, demonstratives, and
interrogatives. They are inexpensive, interpretable additions, although this
group experiment does not identify which individual cue contributes most.

The full numeric block had the highest mean C score, but its incremental
Macro-F1 advantage over writing cues was small: approximately 0.07 points
for LR and 0.11 points for SVM, calculated from unrounded means. Full-block
AP was 0.6976 and 0.6996. Its precision/recall trade-off also matters: for
SVM, mean clickbait recall increased from about 0.571 to 0.651 relative
to C, while precision decreased slightly. These observations support further
validation of compact writing cues and the full block, not automatic
replacement of the primary models.

**Relations helped unevenly.** Cosine and the four-relation block improved
Macro-F1 and AP for both classifiers in every outer fold. Length ratio alone
improved Macro-F1 in only three LR folds and two SVM folds, with very small
mean changes. Adding all four relations was not consistently better than
cosine alone across classifier families.

**Character features were useful for the shorter inputs too.** Against their
own word baselines, A gained 1.08 LR / 1.45 SVM F1 points, and B gained
1.81 / 1.92 points. Those Macro-F1 gains appeared in all four folds.
For C, the smaller gains appeared in three LR folds and all four SVM folds.
The character block's mean AP increased in every condition/model comparison;
individual AP folds were not uniformly positive for LR A and C.

The earlier [validation relation experiment](validation_sensitivities.md)
reported higher Macro-F1 but lower AP with four relations. Here both mean
metrics improved. The experiments differ in evaluation posts, fitting sizes,
and parameter selection: the earlier run reused the primary settings and
thresholds, whereas this run tunes each variant inside training folds.
These results do not isolate which difference explains the changed AP
pattern. Report both experiments with their own scope.

The historical word TF-IDF configuration was selected on the full training
split before these new folds were constructed. The new comparison therefore
measures exploratory stability conditional on that representation. It does
not independently re-evaluate the original representation selection, and its
scores must not be directly compared with published full-training-fitted
validation or test scores.
Four outer-fold changes are descriptive stability checks, not four independent
replications or a significance test. Numeric block scaling and character
settings were fixed in advance; this run does not establish global optima.

## Human Error Review

Both independent human review packets were subsequently completed. Their
source text, IDs, response completeness and distinct reviewer identities
passed validation. See the
[follow-up report](review_followup_results.md) for detailed statistics.

Using seed 20261204 and the existing frozen LR A/C predictions, the script
sampled 20 posts from each of four disjoint diagnostic strata:

| Stratum | Available Posts | Sampled Posts |
| --- | ---: | ---: |
| Teaser-only error corrected by C | 158 | 20 |
| New error introduced by C | 103 | 20 |
| Persistent false positive | 122 | 20 |
| Persistent false negative | 236 | 20 |

The two initially blank packets contained the same 80 posts in shuffled order.
Reviewers saw the teaser, headline, and capped body, but not gold labels,
model predictions, or sampling strata. Each reviewer supplied six diagnostic
flags, a proposed label, and a rationale.

Packets and the separate key are private, ignored files in
`data/error_review/`. The
[public preparation record](../../output/error_review_preparation.json)
preserves the historical preparation status and counts without article text.
This balanced sample supports error diagnosis, not population-wide
error-frequency estimates.

Proposed-label agreement was 72.5%, with Cohen's kappa 0.469. The reviewers
jointly flagged extraction noise in 41 posts and possible truncation in 21.
There were 130 disputed category/label cells across 59 posts. Human
adjudication is now complete in the [final report](adjudication_results.md):
final extraction-noise flags cover 53 posts, and 30 of 76 determinate labels
differ from the corpus, with four labels uncertain. The first-round agreement
above is unchanged. No disputed cell was automatically decided and no
original label changed. The [review instructions](error_review_instructions.md)
describe the completed workflow.

## Remaining Extensions

External transfer testing requires an independently labeled newer or
unseen-outlet corpus with the needed text fields and checked overlap.
The [three-seed DistilBERT benchmark](transformer_benchmark_results.md)
was subsequently completed on December 5 with a pinned checkpoint and
length-matched LR/SVM controls. Its positive mean article gains have
intervals including zero. The [additional official holdout](official_holdout_results.md)
also completed, retaining the classical C>A>B ordering on 17,450 posts.
It covers the same historical period and does not fulfill the independent
external-transfer requirement.

The current work does not replace the published primary models, select a
new winner from the frozen test set, or expand the excluded body-mechanism
experiments.

## Local Workspace and Synchronization

The user confirmed on December 4 that `D:\clickbait detection` is the local
delivery directory. Subsequent experiments must save or synchronize their
scripts, protocols, results, and private review packets there, even when work
starts in a separate Git worktree. Preserve existing local edits and keep
datasets, runtime files, review packets, and checkpoints under ignored `data/`.
This is a delivery requirement, not an automatic commit or push instruction.

The continuation files and their required earlier report assets are
synchronized from the PR-conflict worktree. Original local README and Q&A
copies are backed up under `data/sync_backups/` before integration.
Copied experiment artifacts retain the original run paths and hashes as
provenance; synchronization does not constitute a new experiment. A run from
a relocated interpreter must use fresh destinations if its runtime fingerprint
differs from the saved checkpoints.

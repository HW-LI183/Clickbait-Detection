# Human Adjudication Summary

Recorded on December 4, 2026 (Asia/Shanghai), before computing the final
summary. The user supplied the completed private adjudication table.
Deliver scripts, documentation, and results to `D:\clickbait detection`.

## Inputs and Validation

Preserve both original 80-post review packets and the completed
`data/error_review/adjudication.csv`. Verify the original review hashes
against the first-round agreement summary, the sampling-key hash against
the preparation manifest, and the frozen processed inputs and predictions.
Validate source text against the frozen records.

Reconstruct the exact set of disputed `(id, category)` pairs from the
original packets. Require exactly one completed adjudication per pair,
with unchanged source text, stratum, reviewer values, and reviewer rationales.
Require a nonempty human adjudicator and decision rationale. Accept `0`,
`1`, or `uncertain` for flags and `clickbait`, `no-clickbait`, or `uncertain`
for the proposed label. Surrounding whitespace in decision values may be
trimmed in memory, but input files must not be rewritten.

## Merge and Reporting

For every sampled post and category, retain the original response where
the reviewers agreed; otherwise use the supplied human adjudication.
`uncertain` remains a valid final response and is never converted to zero
or silently excluded. A completed adjudication may retain uncertainty.

Save the merged 80-post table privately as
`data/error_review/resolved_review.csv`, including the original corpus
label, final responses, and which categories required adjudication.
Do not overwrite existing outputs; reproductions must use fresh paths.

Publish aggregate JSON and Markdown under `output/error_adjudication/`:

- Positive, negative, and uncertain counts for each flag, overall and
  within the four original diagnostic strata.
- For each category, counts of adjudications matching A, matching B,
  or selecting a third value.
- Final proposed-label counts, determinate agreement/difference with the
  corpus label, uncertain cases, and directions of label differences.
- Unchanged first-round agreement and kappa, clearly separated from the
  final decisions. Do not calculate a post-discussion kappa or describe
  final decisions as independent reviewer agreement.
- Input, script/dependency, protocol, output-table, and frozen-artifact
  hashes, execution environment, and execution time.

This summary is deterministic: it performs no sampling, optimization, or
model training and introduces no random seed. The historical sample seed
is retained from its preparation manifest.

## Interpretation and Boundaries

The sample contains 20 corrected errors, 20 introduced errors, 20 persistent
false positives, and 20 persistent false negatives under the original
frozen LR A/C predictions. Strata retain their original label-based
definitions even where the final human label differs.

These diagnostic counts are not corpus-wide prevalence estimates. Human
judgments concern the supplied teaser, title, and capped body. Label
differences indicate a need for annotation review, not established corpus
annotation errors. Observed text issues are not demonstrated causes of
model errors; possible truncation does not establish an effect of the
1,000-word cap.

Do not revise original labels, splits, test predictions, primary metrics,
feature choices, or thresholds from these test-error observations. Do not
compute a new headline accuracy on the deliberately selected sample.
No new model fitting, body-mechanism study, transfer evaluation, or
Transformer benchmark is part of this adjudication follow-up.

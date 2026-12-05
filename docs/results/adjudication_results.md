# Completed Human Adjudication

Date: December 4, 2026 (Asia/Shanghai).

Human adjudication is complete for all 130 disputed category/label cells
across 59 posts. Combining those decisions with the first-round agreements
gives 80 final diagnostic records. Extraction noise is the most frequently
flagged issue (53 posts). Final proposed labels differ from the corpus
label for 30 of 76 determinate cases, with four cases left uncertain.
These findings strengthen the documented extraction-quality and label-
interpretation limitations within this selected sample. The frozen primary
results remain unchanged.

## What Was Completed

The completed adjudication table passed exact checks for the expected
disputed `(id, category)` pairs, original source text, diagnostic strata,
reviewer values, and original rationales. Every disputed cell has a human
adjudicator, an allowed decision, and a nonempty rationale. Decisions and
first-round CSVs were not rewritten.

For categories on which the two initial reviewers agreed, the shared value
was retained. Other categories use the submitted adjudication. The final
private table is `data/error_review/resolved_review.csv`; original
adjudication remains in `data/error_review/adjudication.csv`.

The procedure is documented in the
[adjudication protocol](../protocols/adjudication_protocol.md).
The [aggregate table](../../output/error_adjudication/summary.md) and
[JSON record](../../output/error_adjudication/summary.json) include final
counts, decision accounting, historical agreement, and source hashes.

## Diagnostic Findings

| Final observation | Positive | Negative | Uncertain |
| --- | ---: | ---: | ---: |
| Article extraction noise | 53 | 27 | 0 |
| Vague or ironic teaser | 30 | 50 | 0 |
| Charged wording | 23 | 57 | 0 |
| Possible truncation | 21 | 59 | 0 |
| Ambiguous label | 17 | 63 | 0 |
| Other issue | 28 | 52 | 0 |

Each row has 80 posts; categories can overlap. The previous report's
41 extraction-noise cases were joint positives in the independent round.
The final count of 53 includes 12 additional positives decided during
adjudication. These counts measure different stages of the same review.

Extraction noise appears in 17 corrected-error posts, 13 introduced-error
posts, 13 persistent false positives, and 10 persistent false negatives,
each group containing 20 posts. It therefore occurs both where adding the
body helped and where models still failed. It is a concrete text-quality
limitation, but this review cannot establish its effect on a prediction.

Possible truncation remains positive for 21 posts. This concerns the
visible body and does not show that the 1,000-word cap caused a mistake.
The 17 ambiguous-label flags and four uncertain final labels answer
different questions: a difficult case can still receive a determinate
decision after discussion.

## Final Labels and Corpus Differences

Final proposed labels are 31 clickbait, 45 no-clickbait, and four uncertain.
Of the 76 determinate decisions, 46 match the original corpus label and 30
differ. The differences comprise 20 original clickbait labels judged
no-clickbait and 10 original no-clickbait labels judged clickbait.

| Original diagnostic group | N | Matches corpus | Differs | Uncertain |
| --- | ---: | ---: | ---: | ---: |
| Teaser-only error corrected by C | 20 | 15 | 5 | 0 |
| New error introduced by C | 20 | 12 | 7 | 1 |
| Persistent false positive | 20 | 10 | 8 | 2 |
| Persistent false negative | 20 | 9 | 10 | 1 |

Group membership remains defined by the original labels and frozen LR A/C
predictions. The human decisions do not redefine those groups.

The earlier count of 21 label differences concerned only the 58 posts
where the reviewers independently agreed on a determinate label. The new
count of 30 concerns all 76 determinate final labels, including adjudicated
disagreements. It is an expanded summary, not a change to first-round
agreement.

These 30 cases are annotation-review candidates. They are not established
annotation mistakes: the review uses the supplied teaser, headline, and
capped body, and the sample was deliberately selected from error-transition
groups. Neither 30/76 nor any diagnostic-category fraction estimates a
corpus-wide error rate. No sample-based replacement accuracy was calculated.

## Independent Agreement

The first-round label agreement remains 72.5%, with Cohen's kappa 0.469.
All six first-round category agreement and kappa values are preserved in
the aggregate JSON. Final adjudication decisions are separate from those
independent judgments; no post-discussion kappa is reported.

## Reproducibility and Research Status

All 69 unit tests passed, including nine new tests for complete pair
coverage, unchanged review context, valid human decisions, uncertainty
handling, label denominators, CSV shape, and no-overwrite behavior.
The run verified the original review hashes, sampling key, processed
records/splits, and all five artifacts listed in the primary freeze
manifest. Text artifacts may differ only by checkout CRLF/LF normalization.

This follow-up adds no model training, random sampling, or parameter
selection. Input review files, original labels, split, primary model bundle,
predictions, and published scores remain unchanged. Public outputs contain
aggregates; identities, rationales, source text, and merged case records
remain Git-ignored.

The human-review phase is complete with four explicitly uncertain label
decisions. No further mandatory human form is outstanding. A future dataset
revision would need a separately agreed annotation process rather than
automatically replacing labels from this diagnostic review.

The compact writing-feature candidate remains supported by the separate
[exploratory validation results](review_followup_results.md). Adjudication
does not change feature selection or nominate a new primary model.
The later [pinned Transformer comparison](transformer_benchmark_results.md)
and [additional official holdout](official_holdout_results.md) are complete.
Independent newer/source transfer remains pending suitable data; the official
holdout covers the same benchmark period. No new body-mechanism experiment
was conducted.

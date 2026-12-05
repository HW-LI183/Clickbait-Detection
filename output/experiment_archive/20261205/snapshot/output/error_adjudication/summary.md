# Completed Human Adjudication

All 130 disputed cells across 59 posts have a human decision and rationale.
The merged diagnostic table contains 80 posts. Final labels are determinate for 76 and uncertain for 4.

## Final Diagnostic Flags

| Category | Positive | Negative | Uncertain | Adjudicated cells |
| --- | ---: | ---: | ---: | ---: |
| extraction_noise | 53 | 27 | 0 | 16 |
| vague_or_ironic_teaser | 30 | 50 | 0 | 22 |
| charged_wording | 23 | 57 | 0 | 21 |
| possible_truncation | 21 | 59 | 0 | 5 |
| label_ambiguous | 17 | 63 | 0 | 23 |
| other_issue | 28 | 52 | 0 | 21 |

Counts include retained first-round agreements and supplied adjudications.
Categories can overlap. All flag denominators are the full diagnostic sample.

## Final Proposed Labels

- Clickbait: 31.
- No-clickbait: 45.
- Uncertain: 4.
- Matches the original corpus label: 46 of 76 determinate decisions.
- Differs from the original label: 30 of 76 determinate decisions.
- Original clickbait judged no-clickbait: 20.
- Original no-clickbait judged clickbait: 10.

Label differences are annotation-review candidates, not proven corpus errors.
The decisions concern the visible teaser, headline, and capped article body.

## Diagnostic Strata

| Original stratum | N | Determinate labels | Matches original | Differs | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| corrected | 20 | 20 | 15 | 5 | 0 |
| introduced | 20 | 19 | 12 | 7 | 1 |
| persistent_fp | 20 | 18 | 10 | 8 | 2 |
| persistent_fn | 20 | 19 | 9 | 10 | 1 |

Strata retain their definitions from original labels and frozen LR A/C predictions.

| Final positive category | Corrected | Introduced | Persistent FP | Persistent FN |
| --- | ---: | ---: | ---: | ---: |
| extraction_noise | 17 | 13 | 13 | 10 |
| vague_or_ironic_teaser | 15 | 2 | 5 | 8 |
| charged_wording | 7 | 2 | 8 | 6 |
| possible_truncation | 2 | 5 | 7 | 7 |
| label_ambiguous | 3 | 3 | 7 | 4 |
| other_issue | 6 | 6 | 8 | 8 |

## Decisions on Disputed Cells

| Category | Matches A | Matches B | Third value | Final uncertain |
| --- | ---: | ---: | ---: | ---: |
| extraction_noise | 12 | 4 | 0 | 0 |
| vague_or_ironic_teaser | 16 | 6 | 0 | 0 |
| charged_wording | 20 | 1 | 0 | 0 |
| possible_truncation | 5 | 0 | 0 | 0 |
| label_ambiguous | 14 | 9 | 0 | 0 |
| other_issue | 19 | 2 | 0 | 0 |
| proposed_label | 15 | 6 | 1 | 4 |

## Independent Agreement and Interpretation

First-round label agreement remains 72.5%, with Cohen's kappa 0.469. Discussion does not revise that statistic.
No post-adjudication kappa is calculated.

The equally sampled error strata support diagnosis, not corpus prevalence.
Observed issues are not demonstrated causes of prediction errors.
Possible truncation does not establish an effect of the 1,000-word cap.
Original review packets, labels, splits, models, and test predictions are unchanged.
No new accuracy, feature selection, or training uses the adjudicated labels.

The JSON record retains per-category decisions, first-round agreement,
input/output hashes, execution environment, and frozen-artifact verification.
Identities, rationales, article text, and the merged case table remain private.

# Independent Human Error Review

Two completed 80-post review packets; disagreements have not been adjudicated.
The diagnostic sample has 20 posts in each of four error-transition strata.

| Category | A positive | B positive | Both positive | Agreement | Kappa |
| --- | ---: | ---: | ---: | ---: | ---: |
| extraction_noise | 53 | 45 | 41 | 80.0% | 0.583 |
| vague_or_ironic_teaser | 36 | 20 | 17 | 72.5% | 0.421 |
| charged_wording | 24 | 3 | 3 | 73.8% | 0.167 |
| possible_truncation | 21 | 26 | 21 | 93.8% | 0.850 |
| label_ambiguous | 22 | 7 | 3 | 71.2% | 0.085 |
| other_issue | 26 | 9 | 7 | 73.8% | 0.280 |

Proposed-label agreement: 72.5%; kappa 0.469.
Disputed category/label cells: 130; posts with any disagreement: 59.
The reviewers agreed on a determinate label for 58 posts. That label matched the original corpus label in 37 cases and differed in 21.

## Joint Positive Counts by Diagnostic Stratum

| Category | Corrected | Introduced | Persistent FP | Persistent FN |
| --- | ---: | ---: | ---: | ---: |
| extraction_noise | 14 | 8 | 11 | 8 |
| vague_or_ironic_teaser | 12 | 0 | 2 | 3 |
| charged_wording | 1 | 0 | 2 | 0 |
| possible_truncation | 2 | 5 | 7 | 7 |
| label_ambiguous | 2 | 0 | 0 | 1 |
| other_issue | 2 | 2 | 1 | 2 |

Each stratum denominator is 20 in this run. Categories can overlap.
Joint positives mean two matching observations, not an adjudicated cause of an error.
The equal-stratum sample does not estimate prevalence in the corpus.
Do not use these test-error observations to retune or relabel the primary experiment.

A private adjudication table contains each disputed cell with both rationales;
its adjudicator, final value, and adjudication rationale fields are blank.

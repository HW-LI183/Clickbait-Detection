# Rating Disagreement Subgroups

| Validation group | Posts | Clickbait | Clickbait prevalence | Model | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| split_3_to_2 | 801 | 329 | 0.4107 | LR | 0.6275 |
| split_3_to_2 | 801 | 329 | 0.4107 | SVM | 0.6383 |
| agreement_4_or_5 | 2093 | 370 | 0.1768 | LR | 0.8407 |
| agreement_4_or_5 | 2093 | 370 | 0.1768 | SVM | 0.8377 |

Rating halves split at 0.5. Groups differ in clickbait prevalence, so the score gap cannot be attributed solely to disagreement. Primary test quartile groups use a different definition and are retained in the archived error summary.

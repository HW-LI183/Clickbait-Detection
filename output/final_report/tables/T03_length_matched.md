# Length-Matched Secondary Test

| Input | Model | Macro-F1 | Seed SD | AP |
| --- | --- | --- | --- | --- |
| A | LR | 0.7409 | n/a | 0.6489 |
| A | SVM | 0.7462 | n/a | 0.6504 |
| A | DistilBERT (3 seeds) | 0.7956 | 0.0019 | 0.7653 |
| B | LR | 0.7266 | n/a | 0.6140 |
| B | SVM | 0.7384 | n/a | 0.6527 |
| B | DistilBERT (3 seeds) | 0.7985 | 0.0016 | 0.7514 |
| C | LR | 0.7373 | n/a | 0.6499 |
| C | SVM | 0.7487 | n/a | 0.6829 |
| C | DistilBERT (3 seeds) | 0.8036 | 0.0035 | 0.7636 |

Same 2,894 test posts previously inspected. All models see identical field strings under the 512-subword policy. SD is seed variability, not a confidence interval. No seven-cue writing block is included in these linear controls.

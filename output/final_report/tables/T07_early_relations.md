# Earlier Fixed-Settings Relationship Check

| Features | Model | Macro-F1 | AP |
| --- | --- | --- | --- |
| Original C | LR | 0.7690 | 0.6946 |
| C plus four relations | LR | 0.7724 | 0.6862 |
| Original C | SVM | 0.7723 | 0.6976 |
| C plus four relations | SVM | 0.7837 | 0.6928 |

Exploratory validation; original classifier settings and thresholds reused. F1 rises but AP falls for both classifiers. Unlike the later nested experiment, each variant was not separately tuned. Preserve this negative AP result.

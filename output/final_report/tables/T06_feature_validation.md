# Feature Validation and Error Trade-Off

| Features | Model | Macro-F1 | AP | Precision | Recall | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Word baseline | LR | 0.7690 | 0.6946 | 0.6957 | 0.5951 | 182 | 283 |
| Word baseline | SVM | 0.7723 | 0.6976 | 0.6717 | 0.6323 | 216 | 257 |
| Seven writing cues | LR | 0.7808 | 0.7104 | 0.6801 | 0.6509 | 214 | 244 |
| Seven writing cues | SVM | 0.7848 | 0.7145 | 0.6653 | 0.6853 | 241 | 220 |
| All 15 numeric features | LR | 0.7801 | 0.7054 | 0.6781 | 0.6509 | 216 | 244 |
| All 15 numeric features | SVM | 0.7848 | 0.7089 | 0.6585 | 0.6953 | 252 | 213 |

Exploratory results on the already-used 2,894-post validation set. Parameters and thresholds selected within training folds. Seven cues improve F1/AP but increase false alarms while reducing misses.

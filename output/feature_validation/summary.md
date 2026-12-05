# Training-Selected Feature Validation

Exploratory evaluation on the already-used validation split, not a new test.
All regularization and threshold selection used four training-only group folds.

| Variant | Model | Macro-F1 | Delta vs C | AP | AP delta | Clickbait precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | LR | 0.7690 | +0.0000 | 0.6946 | +0.0000 | 0.6957 | 0.5951 |
| C | SVM | 0.7723 | +0.0000 | 0.6976 | +0.0000 | 0.6717 | 0.6323 |
| C_writing | LR | 0.7808 | +0.0118 | 0.7104 | +0.0158 | 0.6801 | 0.6509 |
| C_writing | SVM | 0.7848 | +0.0125 | 0.7145 | +0.0170 | 0.6653 | 0.6853 |
| C_all_numeric | LR | 0.7801 | +0.0111 | 0.7054 | +0.0107 | 0.6781 | 0.6509 |
| C_all_numeric | SVM | 0.7848 | +0.0124 | 0.7089 | +0.0113 | 0.6585 | 0.6953 |

The reference C was tuned using the same training grid as each addition.
It is not necessarily the published C model, whose settings were chosen on validation.
No frozen primary model, prediction, or test result was replaced.

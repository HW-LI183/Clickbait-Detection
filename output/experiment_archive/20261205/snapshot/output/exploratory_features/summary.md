# Training-Only Nested Feature Ablations

Exploratory stability analysis conditional on the previously selected word representation.
Four outer group folds; three inner group folds for regularization and threshold selection.
No validation or test rows were fitted or scored. AP is averaged within folds, not pooled.

| Variant | Model | Macro-F1 mean (SD) | Delta vs matching baseline | Positive folds | AP mean | AP delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | LR | 0.7119 (0.0104) | +0.0000 | 0/4 | 0.6054 | +0.0000 |
| A | SVM | 0.7205 (0.0170) | +0.0000 | 0/4 | 0.6160 | +0.0000 |
| B | LR | 0.7058 (0.0150) | +0.0000 | 0/4 | 0.5912 | +0.0000 |
| B | SVM | 0.7099 (0.0161) | +0.0000 | 0/4 | 0.6015 | +0.0000 |
| C | LR | 0.7382 (0.0091) | +0.0000 | 0/4 | 0.6543 | +0.0000 |
| C | SVM | 0.7475 (0.0065) | +0.0000 | 0/4 | 0.6685 | +0.0000 |
| C_cosine | LR | 0.7533 (0.0078) | +0.0151 | 4/4 | 0.6770 | +0.0227 |
| C_cosine | SVM | 0.7577 (0.0080) | +0.0101 | 4/4 | 0.6821 | +0.0136 |
| C_overlap | LR | 0.7447 (0.0102) | +0.0065 | 3/4 | 0.6665 | +0.0123 |
| C_overlap | SVM | 0.7568 (0.0087) | +0.0092 | 4/4 | 0.6796 | +0.0111 |
| C_length | LR | 0.7399 (0.0086) | +0.0016 | 3/4 | 0.6605 | +0.0062 |
| C_length | SVM | 0.7481 (0.0062) | +0.0006 | 2/4 | 0.6692 | +0.0007 |
| C_relations | LR | 0.7486 (0.0140) | +0.0104 | 4/4 | 0.6736 | +0.0194 |
| C_relations | SVM | 0.7597 (0.0056) | +0.0121 | 4/4 | 0.6830 | +0.0145 |
| C_writing | LR | 0.7642 (0.0038) | +0.0260 | 4/4 | 0.6898 | +0.0355 |
| C_writing | SVM | 0.7663 (0.0037) | +0.0187 | 4/4 | 0.6925 | +0.0240 |
| C_all_numeric | LR | 0.7650 (0.0038) | +0.0267 | 4/4 | 0.6976 | +0.0433 |
| C_all_numeric | SVM | 0.7673 (0.0015) | +0.0198 | 4/4 | 0.6996 | +0.0311 |
| A_char | LR | 0.7227 (0.0100) | +0.0108 | 4/4 | 0.6200 | +0.0145 |
| A_char | SVM | 0.7350 (0.0154) | +0.0145 | 4/4 | 0.6339 | +0.0179 |
| B_char | LR | 0.7239 (0.0131) | +0.0181 | 4/4 | 0.6132 | +0.0220 |
| B_char | SVM | 0.7291 (0.0145) | +0.0192 | 4/4 | 0.6266 | +0.0251 |
| C_char | LR | 0.7440 (0.0043) | +0.0057 | 3/4 | 0.6693 | +0.0150 |
| C_char | SVM | 0.7561 (0.0085) | +0.0086 | 4/4 | 0.6800 | +0.0115 |

Deltas use A for A_char, B for B_char, and C for all C additions.
Fold changes are descriptive, not independent significance tests. Do not compare these
training-fold scores directly with full-training-fitted validation or published test scores.
The JSON retains precision, recall, positive-class F1, every fold score, and chosen settings.

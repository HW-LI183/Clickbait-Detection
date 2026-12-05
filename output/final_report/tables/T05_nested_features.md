# Training-Only Feature Comparisons

| Variant | Model | Mean F1 | Fold SD | F1 gain (points) | Positive folds / 4 | Mean AP | AP gain (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | SVM | 0.7205 | 0.0170 | 0.0000 | 0 | 0.6160 | 0.0000 |
| A | LR | 0.7119 | 0.0104 | 0.0000 | 0 | 0.6054 | 0.0000 |
| A_char | SVM | 0.7350 | 0.0154 | 1.4494 | 4 | 0.6339 | 1.7892 |
| A_char | LR | 0.7227 | 0.0100 | 1.0760 | 4 | 0.6200 | 1.4549 |
| B | SVM | 0.7099 | 0.0161 | 0.0000 | 0 | 0.6015 | 0.0000 |
| B | LR | 0.7058 | 0.0150 | 0.0000 | 0 | 0.5912 | 0.0000 |
| B_char | SVM | 0.7291 | 0.0145 | 1.9159 | 4 | 0.6266 | 2.5128 |
| B_char | LR | 0.7239 | 0.0131 | 1.8082 | 4 | 0.6132 | 2.2046 |
| C | SVM | 0.7475 | 0.0065 | 0.0000 | 0 | 0.6685 | 0.0000 |
| C | LR | 0.7382 | 0.0091 | 0.0000 | 0 | 0.6543 | 0.0000 |
| C_all_numeric | SVM | 0.7673 | 0.0015 | 1.9785 | 4 | 0.6996 | 3.1061 |
| C_all_numeric | LR | 0.7650 | 0.0038 | 2.6715 | 4 | 0.6976 | 4.3302 |
| C_char | SVM | 0.7561 | 0.0085 | 0.8568 | 4 | 0.6800 | 1.1534 |
| C_char | LR | 0.7440 | 0.0043 | 0.5750 | 3 | 0.6693 | 1.5022 |
| C_cosine | SVM | 0.7577 | 0.0080 | 1.0144 | 4 | 0.6821 | 1.3614 |
| C_cosine | LR | 0.7533 | 0.0078 | 1.5079 | 4 | 0.6770 | 2.2724 |
| C_length | SVM | 0.7481 | 0.0062 | 0.0586 | 2 | 0.6692 | 0.0667 |
| C_length | LR | 0.7399 | 0.0086 | 0.1618 | 3 | 0.6605 | 0.6193 |
| C_overlap | SVM | 0.7568 | 0.0087 | 0.9245 | 4 | 0.6796 | 1.1098 |
| C_overlap | LR | 0.7447 | 0.0102 | 0.6455 | 3 | 0.6665 | 1.2260 |
| C_relations | SVM | 0.7597 | 0.0056 | 1.2121 | 4 | 0.6830 | 1.4493 |
| C_relations | LR | 0.7486 | 0.0140 | 1.0403 | 4 | 0.6736 | 1.9357 |
| C_writing | SVM | 0.7663 | 0.0037 | 1.8731 | 4 | 0.6925 | 2.4008 |
| C_writing | LR | 0.7642 | 0.0038 | 2.5990 | 4 | 0.6898 | 3.5474 |

13,506 training posts; four outer / three inner group folds. Changes use each variant's own A/B/C baseline. Word configuration was selected earlier on full training data. Fold SD and four-fold agreement are not independent replication or confidence intervals.

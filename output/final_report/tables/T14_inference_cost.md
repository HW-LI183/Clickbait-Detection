# Frozen Classical Inference Cost

| Input | Model | Median batch ms | Median ms / post |
| --- | --- | --- | --- |
| A | LR | 31.6771 | 0.0109 |
| A | SVM | 32.3683 | 0.0112 |
| B | LR | 62.1680 | 0.0215 |
| B | SVM | 62.4901 | 0.0216 |
| C | LR | 1212.4336 | 0.4189 |
| C | SVM | 1188.7946 | 0.4108 |

Historical machine-specific benchmark: 2 warmups, 10 repeats, 2,894-post batch. Includes TF-IDF and inference, excludes loading, network retrieval and extraction. No matched Transformer latency was measured.

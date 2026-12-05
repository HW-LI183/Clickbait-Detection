# Additional Official Holdout

| Input | Model | Macro-F1 | AP | Precision | Recall | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | LR | 0.7356 | 0.6268 | 0.6379 | 0.5353 | 1209 | 1849 |
| A | SVM | 0.7420 | 0.6291 | 0.6204 | 0.5763 | 1403 | 1686 |
| B | LR | 0.7222 | 0.5884 | 0.5704 | 0.5720 | 1714 | 1703 |
| B | SVM | 0.7361 | 0.6264 | 0.6216 | 0.5544 | 1343 | 1773 |
| C | LR | 0.7565 | 0.6783 | 0.6756 | 0.5642 | 1078 | 1734 |
| C | SVM | 0.7616 | 0.6812 | 0.6576 | 0.5994 | 1242 | 1594 |

Frozen inference on 17,450 de-overlapped posts. Same benchmark and period, not temporal or cross-source transfer.

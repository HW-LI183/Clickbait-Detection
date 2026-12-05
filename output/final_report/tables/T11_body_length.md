# Body Length Sensitivity

| Body cap (words) | Model | Macro-F1 | AP |
| --- | --- | --- | --- |
| 200 | LR | 0.7403 | 0.6501 |
| 200 | SVM | 0.7490 | 0.6528 |
| 500 | LR | 0.7548 | 0.6864 |
| 500 | SVM | 0.7656 | 0.6901 |
| 1000 | LR | 0.7690 | 0.6946 |
| 1000 | SVM | 0.7723 | 0.6976 |
| 1500 | LR | 0.7689 | 0.6971 |
| 1500 | SVM | 0.7737 | 0.6996 |

Exploratory validation, separately fitted vocabularies. Gains taper after 1,000 words in this pipeline; this does not establish a universal optimal cap.

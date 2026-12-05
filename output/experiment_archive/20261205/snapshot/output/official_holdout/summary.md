# Additional Official Webis Holdout

Additional same-benchmark, same-period evaluation; not temporal or cross-source transfer.
Retained 17450 posts after complete-text and overlap checks.

## Frozen-Model Results

| Input | LR Macro-F1 | SVM Macro-F1 | LR AP | SVM AP |
| --- | ---: | ---: | ---: | ---: |
| A | 0.7356 | 0.7420 | 0.6268 | 0.6291 |
| B | 0.7222 | 0.7361 | 0.5884 | 0.6264 |
| C | 0.7565 | 0.7616 | 0.6783 | 0.6812 |

## Group Bootstrap Contrasts

- logistic_regression, C-A: delta 0.0209; 95% interval [0.0139, 0.0278].
- logistic_regression, C-B: delta 0.0343; 95% interval [0.0269, 0.0417].
- linear_svm, C-A: delta 0.0196; 95% interval [0.0126, 0.0263].
- linear_svm, C-B: delta 0.0255; 95% interval [0.0196, 0.0315].

## Sample Accounting

- Raw extra archive: 18979.
- Missing required text or body shorter than 20 words: 224.
- Complete rows sharing original raw IDs: 0.
- Further complete rows in groups connected to original study records: 1305.
- Final extra posts: 17450, in 16992 groups.
- Final labels: {"clickbait": 3979, "no-clickbait": 13471}.

No model, vocabulary, or threshold was fitted or selected on these posts.
Near-duplicate checks use the original candidate heuristic, not exhaustive semantic matching.
Frozen primary artifacts are unchanged. Complete metrics and provenance are in the JSON.

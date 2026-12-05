# Article Gains and Uncertainty

| Evaluation | Model | Contrast | Difference | 95% lower | 95% upper |
| --- | --- | --- | --- | --- | --- |
| Original test | LR | C-A | 0.0267 | 0.0101 | 0.0448 |
| Original test | LR | C-B | 0.0406 | 0.0240 | 0.0586 |
| Official holdout | LR | C-A | 0.0209 | 0.0139 | 0.0278 |
| Official holdout | LR | C-B | 0.0343 | 0.0269 | 0.0417 |
| Official holdout | SVM | C-A | 0.0196 | 0.0126 | 0.0263 |
| Official holdout | SVM | C-B | 0.0255 | 0.0196 | 0.0315 |
| Secondary test | DistilBERT mean | C-A | 0.0079 | -0.0008 | 0.0168 |
| Secondary test | DistilBERT mean | C-B | 0.0051 | -0.0033 | 0.0133 |

Absolute Macro-F1 differences, not relative percentages. All intervals resample duplicate groups, conditional on fitted models. DistilBERT contrasts average three fixed seeds. Different samples and length budgets must not be pooled. Only LR primary intervals are available in the primary result.

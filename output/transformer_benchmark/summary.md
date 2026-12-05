# Secondary Length-Matched Transformer Benchmark

Same original group split; validation and test have been inspected previously.
All choices were locked before this secondary test scoring.

## Transformer Test Results

| Input | Macro-F1 mean | Seed SD | AP mean | Precision mean | Recall mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.7956 | 0.0019 | 0.7653 | 0.7038 | 0.6738 |
| B | 0.7985 | 0.0016 | 0.7514 | 0.7144 | 0.6710 |
| C | 0.8036 | 0.0035 | 0.7636 | 0.7038 | 0.6996 |

## Length-Matched Linear Test Controls

| Input | LR Macro-F1 | SVM Macro-F1 | LR AP | SVM AP |
| --- | ---: | ---: | ---: | ---: |
| A | 0.7409 | 0.7462 | 0.6489 | 0.6504 |
| B | 0.7266 | 0.7384 | 0.6140 | 0.6527 |
| C | 0.7373 | 0.7487 | 0.6499 | 0.6829 |

## Mean-Seed Group Bootstrap Contrasts

- C-A: delta 0.0079, 95% group-bootstrap interval [-0.0008, 0.0168]; positive in 3 of 3 seeds.
- C-B: delta 0.0051, 95% group-bootstrap interval [-0.0033, 0.0133]; positive in 3 of 3 seeds.

The Transformer reads at most 512 subwords, not the full 1,000-word body.
Matched linear controls receive exactly the same token-offset-trimmed field text.
The original full-length primary models are not length-matched controls.
Three seeds describe optimization variability, not independent data replication.
No best seed, new primary winner, or independent confirmation is claimed.
The complete JSON retains every run, selected settings, confusion matrices,
length coverage, environment, and source/selection hashes.

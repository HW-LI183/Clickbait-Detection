# Secondary Length-Matched Transformer Benchmark

Run date: December 5, 2026 (Asia/Shanghai).

The completed three-seed DistilBERT benchmark scores above length-matched
word-TF-IDF controls for all three inputs. C has the highest mean Macro-F1
(0.8036), but its advantages over A and B have group-bootstrap intervals
that include zero. Article text therefore has a smaller, uncertain benefit
in this fixed Transformer setting than in the classical primary study.

## Test Results

| Input | Macro-F1 mean | Seed SD | AP mean | Clickbait precision mean | Clickbait recall mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: teaser | 0.7956 | 0.0019 | 0.7653 | 0.7038 | 0.6738 |
| B: teaser and headline | 0.7985 | 0.0016 | 0.7514 | 0.7144 | 0.6710 |
| C: teaser, headline, and body | 0.8036 | 0.0035 | 0.7636 | 0.7038 | 0.6996 |

SD is the sample standard deviation across three training seeds. AP is
average precision, a score-ranking metric that does not use the selected
classification threshold. Precision and recall refer to the clickbait class.

| Length-matched input | LR Macro-F1 | SVM Macro-F1 | LR AP | SVM AP |
| --- | ---: | ---: | ---: | ---: |
| A | 0.7409 | 0.7462 | 0.6489 | 0.6504 |
| B | 0.7266 | 0.7384 | 0.6140 | 0.6527 |
| C | 0.7373 | 0.7487 | 0.6499 | 0.6829 |

Compared with these controls, DistilBERT has higher mean Macro-F1 and AP
for A, B, and C; every individual seed also exceeds both matched controls.
These controls contain word features only, without the separate seven-cue
writing-feature addition. The comparison evaluates the whole pretrained
pipeline, not pretraining or architecture in isolation.

| Transformer contrast | Mean Macro-F1 difference | 95% group-bootstrap interval | Positive seeds |
| --- | ---: | --- | ---: |
| C-A | +0.0079 | [-0.0008, 0.0168] | 3/3 |
| C-B | +0.0051 | [-0.0033, 0.0133] | 3/3 |

The average C-A gain is 0.79 Macro-F1 points and C-B is 0.51 points.
Both are positive in all three seeds, but both intervals include zero.
The 2,000 resamples draw whole duplicate groups and average the paired
contrast over the same three fitted seeds; they do not resample training
runs. Seed SD and these intervals describe different sources of variation.
C's mean AP (0.7636) is slightly below A's (0.7653), so the article addition
does not improve every metric. B also no longer shows the primary linear
models' Macro-F1 decline relative to A.

### Every Training Seed

| Input | Seed | Selected epoch | Selected threshold | Test Macro-F1 | Test AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 20261205 | 2 | 0.25 | 0.7935 | 0.7714 |
| A | 20261206 | 1 | -0.25 | 0.7971 | 0.7611 |
| A | 20261207 | 1 | 0.25 | 0.7963 | 0.7634 |
| B | 20261205 | 2 | 0 | 0.7997 | 0.7486 |
| B | 20261206 | 2 | -0.5 | 0.7992 | 0.7502 |
| B | 20261207 | 2 | 0 | 0.7967 | 0.7553 |
| C | 20261205 | 2 | -0.25 | 0.8057 | 0.7754 |
| C | 20261206 | 2 | -0.5 | 0.7995 | 0.7544 |
| C | 20261207 | 2 | -0.5 | 0.8055 | 0.7611 |

All epoch and threshold choices were made using validation Macro-F1,
locked together with the six linear selections before new test scoring.
No best seed is chosen for the headline result.

## Comparison and Scope

This extension compares one fixed DistilBERT checkpoint on the original
13,506 training, 2,894 validation, and 2,894 test posts. A contains the
teaser, B adds the headline, and C adds article text. All original labels
and duplicate-group assignments are retained. Human adjudication supplies
no training or selection labels.

Every input runs at seeds 20261205, 20261206, and 20261207, starting from
the same immutable pretrained backbone. The benchmark retains all three
seeds and reports mean/sample SD rather than selecting the best seed.
The [protocol](../protocols/transformer_benchmark_protocol.md) fixes two
epochs, learning rate, optimizer, batching, length policy, and thresholds
before fitting. Checkpoint and threshold choices use validation only.
Each run uses AdamW at `2e-5`, weight decay 0.01, 6% warmup, BF16,
physical batch 8 and accumulation 2. Linear controls use the original
five-value regularization and five-value threshold grids; their vocabularies
and IDF fit training only.

This is a secondary benchmark on a previously inspected split. It is not
a new independent confirmation set, a new primary model, or a globally
tuned comparison of Transformer families.

## Length Fairness

The model sees at most 512 WordPiece subwords including special tokens.
The teaser has a cap of 128 subwords and the headline a cap of 64; C uses
the remaining space for leading body text. Separate LR/SVM word-TF-IDF
controls are fitted on exactly the same token-offset-trimmed field strings.
Their encoders fit training only, and each model uses the original
validation regularization/threshold grid.

On the original test set, no teaser is truncated and four headlines are
truncated. The body is truncated in 1,684 of 2,894 cases (58.2%). Its
visible length averages 392.5 subwords, versus 647.8 before this additional
token cap. Across test posts, 60.6% of body subwords are retained. These
are subword counts, not English word counts.

Consequently, original primary C scores using up to 1,000 body words
must remain separate from the length-matched architecture comparison.
The matched controls isolate a concrete difference in available text,
but do not equate pretraining, parameter count, or tuning budget.

## Reproducibility

The local model revision is
`12040accade4e8a0f71eabdb258fecc2e7e948be`. Training uses CPython 3.11.9,
PyTorch 2.11.0+cu128, Transformers 5.13.1, CUDA 12.8 and an RTX 4060 Laptop
GPU. GPU Torch is installed in an isolated project directory; the system
CPU Torch and original experiment dependencies remain unchanged.

Private `data/reproductions/transformer/` retains the pre-fit manifest,
token-length audit, linear selections and fitted encoders/models, per-run
validation grids, best safe checkpoints, selection lock
and secondary predictions. Model assets are under `data/models/`.
Original primary artifacts are verified before and after the experiment.

Public [complete JSON](../../output/transformer_benchmark/summary.json) and
[readable tables](../../output/transformer_benchmark/summary.md) retain scores,
selected settings, length coverage, environment, and provenance. All 80
project unit tests passed in the GPU environment. Separate checks reproduced
the 15 secondary confusion matrices, Macro-F1 and ranking-based AP values
from private predictions, checked selected grids and seed aggregates, and
verified selection-lock ordering, hashes and unchanged primary artifacts.
The matched A controls exactly reproduce the original A Macro-F1 scores.

The pre-fit protocol SHA-256 is
`10fa496c2810c9001440ecec80c1da78b3d3444e6e9c719e2e24b9199ddeeec6`;
the producer script SHA-256 is
`60f7a9c53ed503a1b89a6f76e2ffcb2e7b280a46ed35e5a5d05b25f8c718a977`.
Neither was edited after fitting to describe the outcome.

## Research Implication

The [additional official holdout](official_holdout_results.md) replicates
the classical models' C>A>B ordering on 17,450 same-period posts.
Together, the experiments support a useful article addition in this
classical pipeline, but do not establish an architecture-independent gain.
This single DistilBERT checkpoint has a fixed two-epoch budget and shorter
body visibility. Its stronger teaser-only result and small C-A gain are
observations; no body-mechanism experiment was conducted to explain them.

Original primary scores remain frozen. A genuinely newer or independently
sourced labeled corpus with all three text fields is still needed to
evaluate transfer beyond this historical benchmark.

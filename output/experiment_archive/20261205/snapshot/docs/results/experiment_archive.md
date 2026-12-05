# Completed Experiments: Evaluation and Archive

Checkpoint: December 5, 2026 (Asia/Shanghai).

The completed evidence supports article gains in the classical pipeline,
including a second official same-period sample. DistilBERT has stronger
overall secondary scores but uncertain article increments. Seven writing
cues are the best-supported compact exploratory addition. Diagnostic
review highlights extraction quality and subjective labels in selected
cases. All primary scores, labels and split assignments remain frozen.

## Completed Evaluation Inventory

| Work | Evaluation status and conclusion | Evidence scope | Report use |
| --- | --- | --- | --- |
| Preprocessing, optional metadata and numeric sidecars | Complete preparation/audits; required empty text and short bodies excluded, duplicate groups preserved. Optional metadata is not a completed model experiment. | Frozen 19,294-post sample; separate sidecars | Methods |
| TF-IDF pre-experiment | Complete. Selected 5k/5k/15k, word 1-2 grams, equal weights under the 0.005 simplicity rule. Mean pilot F1 0.694241 vs best-grid 0.696655; not a global optimum. | Training-only four-fold pilot, fixed classifier C | Methods/appendix |
| Primary A/B/C | Complete and frozen. LR 0.7409/0.7270/0.7676; SVM 0.7462/0.7394/0.7727. LR C-A/C-B intervals above zero. | Original 2,894-post test | T01, F01, F03 |
| Frozen error transitions | Complete descriptive evaluation. LR C-A corrects 158 and introduces 103 errors; net 55 fewer. Charged/factual-looking examples are interpretations, not established causes. | Original frozen test predictions | T08, F06 |
| Inference timing | Complete historical benchmark. LR C median 0.419 ms/post, vs A 0.0109; TF-IDF dominates. No matched neural latency or online extraction cost. | Historical machine, 10 measured repeats | T14 appendix |
| Body-length sensitivity | Complete. 200 to 1,000 words improves F1; 1,500 gives little further change. | Reused validation | T11, F07 appendix |
| Earlier four-relation check | Complete. F1 rises, AP declines for LR/SVM under reused settings. Preserve both outcomes. | Reused validation, fixed original parameters/thresholds | T07 appendix |
| Rating-disagreement subgroups | Complete descriptive evaluation. Lower scores with stronger disagreement; definitions and class prevalence differ across groups. | Separate frozen-test and validation analyses | T12, F08 appendix |
| Historical body swaps/topic review | Complete, inconclusive for semantic matching. Broad swaps lower scores; strict same-host/topic subset has only 14 posts and no aggregate score difference. Topic review was AI-assisted. | Exploratory validation; no new swaps authorized or run | T13 appendix |
| Nested feature ablations | Complete. Writing cues improve F1/AP across all four outer folds. Cosine/relations help, length ratio contributes little; characters help A/B/C. | Training-only 4 outer / 3 inner group folds, conditional on prior word configuration | T05, F04 |
| Selected feature validation | Complete. Seven cues raise LR 0.7690 to 0.7808 and SVM 0.7723 to 0.7848; all 15 offer no further F1/AP gain. More false alarms, fewer misses. | Already-used validation; settings selected in training | T06, F05 |
| Independent human review/adjudication | Complete with four uncertain labels. Initial agreement 72.5%, kappa 0.469; final 53 extraction-noise flags, 30/76 determinate labels differ from corpus. Not corpus-wide error rates. | 80 deliberately selected diagnostic cases | T09/T10, F06 |
| Additional official holdout | Complete. 17,450 retained posts; C>A>B in LR/SVM, all four C-A/C-B intervals above zero. Same December 2016-April 2017 period, not external transfer. | Additional de-overlapped official partition, no fitting | T02, F01/F03 |
| DistilBERT and matched controls | Complete. Three-seed F1 0.7956/0.7985/0.8036; above matched word controls. C-A/C-B intervals include zero; C mean AP below A. | Secondary previously inspected test; 512-subword policy, fixed two epochs | T03, F02/F03 |

All completed experiment families have an interpretation and stated scope.
Preparation artifacts are not counted as trained model comparisons. The
original report documents remain the detailed sources for each family.
The [report package](../../output/final_report/README.md) links every table,
figure, caption and recommendation for final-report placement.

## Unperformed Work

Genuinely newer/independently sourced transfer, separate B-plus-title-relations
models, optional-metadata classifiers, `char_wb`, independently held-out
test confirmation of the writing-feature candidate, and matched Transformer
timing have not been performed. Do not describe prepared features or these
future comparisons as completed experiments. The three-seed DistilBERT
benchmark does not cover other Transformer families or global tuning.

## What Is Sealed

Under [the archive protocol](../protocols/report_archive_protocol.md),
`output/experiment_archive/20261205/` preserves exact public evidence,
source scripts, protocols and evaluation documents, plus a SHA-256 manifest
and its seal. Generated report assets are also hashed. Private data, human
rationales, models and secondary predictions remain under ignored `data/`;
the manifest inventories their hashes without publishing content.

The new report builder independently reconciles key metrics and denominators
but does not repeat training or perform a new experiment. Historical
reproduction checks and unit-test outcomes remain documented with their
original runs. This checkpoint adds focused tests of extraction, tamper
detection and overwrite refusal.

Verify the preserved snapshot and report assets with:

```powershell
python scripts/seal_report.py --verify
```

Add `--check-live --check-private` in the complete local delivery directory
to compare current working files and private artifacts as well. New work
must use a new archive/report destination. No commit or push is implied.

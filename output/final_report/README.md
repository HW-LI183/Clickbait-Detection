# Final Report Results

Sealed on December 5, 2026 (Asia/Shanghai). No fitting, threshold selection, relabeling or new test scoring is performed by this report build.

## Main Findings

1. The classical primary C>A>B ordering repeats in the additional official same-period holdout; all four additional C-A/C-B intervals are above zero.
2. DistilBERT scores above matched word-TF-IDF controls, but C-A/C-B intervals include zero and mean AP does not exceed A.
3. Seven writing cues are the strongest compact exploratory addition. They improve validation F1/AP with fewer misses but more false alarms.
4. Error transitions show corrections and introduced errors; human review documents selected-sample extraction and label-interpretation concerns.

## Recommended Figures

| Figure | Placement | Main message |
| --- | --- | --- |
| [F01_classical_replication](figures/F01_classical_replication.svg) | Main: primary result and replication | Article gains repeat in the classical pipeline |
| [F02_length_matched_models](figures/F02_length_matched_models.svg) | Main: secondary model benchmark | DistilBERT scores above length-matched word controls |
| [F03_article_gain_intervals](figures/F03_article_gain_intervals.svg) | Main: uncertainty summary | Classical gains are clearer than the neural article increment |
| [F04_feature_gains](figures/F04_feature_gains.svg) | Main or appendix: feature comparison | Seven writing cues are the strongest compact addition |
| [F05_feature_validation](figures/F05_feature_validation.svg) | Main: compact feature validation | More numeric features do not improve on seven writing cues |
| [F06_errors_and_review](figures/F06_errors_and_review.svg) | Main: error analysis | Article context fixes errors but does not remove data-quality concerns |
| [F07_body_length](figures/F07_body_length.svg) | Appendix: body-length sensitivity | Body-length gains taper after 1,000 words |
| [F08_rating_disagreement](figures/F08_rating_disagreement.svg) | Appendix: rating disagreement | Models score lower on posts with divided human ratings |

SVG figures are vector graphics; PNG copies use 220 dpi. Use the following full captions when inserting figures.

### F01_classical_replication

C ranks above A and B for both models on both samples. The additional official archive covers the same December 2016-April 2017 period. This is not temporal or cross-source transfer. Both C conditions use at most 1,000 body words.

### F02_length_matched_models

Secondary evaluation on the original, previously inspected test split. Linear models read exactly the same field strings as DistilBERT under the 512-subword policy. Small points are three seeds; whiskers are sample SD, not confidence intervals. Body text is further truncated in 58.2% of test posts.

### F03_article_gain_intervals

Points show C-A/C-B; whiskers show 95% duplicate-group bootstrap intervals. Original LR uses 2,894 test posts; official LR/SVM use 17,450 additional posts. DistilBERT averages three fixed seeds on the original secondary test, with a shorter input budget. Rows are separate estimates, not pooled evidence.

### F04_feature_gains

Training-only nested group evaluation: four outer, three inner folds. Large markers are mean paired gains; small points show the four outer-fold changes, not confidence intervals. Results are conditional on the historically selected word representation. See T05 for AP and every A/B/C character comparison.

### F05_feature_validation

Already-used validation split (n=2,894); parameters selected in training folds. Both Macro-F1 and AP improve with writing cues. All 15 add no further gain. For LR, writing cues reduce misses from 283 to 244 but increase false alarms from 182 to 214. These are exploratory results, not new primary test scores.

### F06_errors_and_review

Left: corrected and introduced errors in frozen test predictions; C-A adds headline and body. Right: final human-adjudicated flags in 80 deliberately selected cases. Categories overlap and are not population rates. Final labels match the corpus in 46 cases, differ in 30, and remain uncertain in four; no original label or primary result was changed.

### F07_body_length

Exploratory validation on the same 2,894 posts, with vocabularies fitted on training rows for each body cap. The 1,000-word condition reproduces primary C validation. This supports the chosen cap in this pipeline, not a universal optimum.

### F08_rating_disagreement

Panels use different samples and disagreement definitions. Left uses primary test rating-standard-deviation quartiles with ties retained. Right uses validation rating halves at 0.5; clickbait prevalence is 41.1% versus 17.7%. Descriptive subgroup gaps do not isolate a causal effect of disagreement.

## Tables

All values are extracted from saved JSON, not transcribed from rounded prose. `table_data.json` preserves numeric precision and source paths.

- [T01_primary: Frozen Primary Test](tables/T01_primary.md)
- [T02_official_holdout: Additional Official Holdout](tables/T02_official_holdout.md)
- [T03_length_matched: Length-Matched Secondary Test](tables/T03_length_matched.md)
- [T04_contrasts: Article Gains and Uncertainty](tables/T04_contrasts.md)
- [T05_nested_features: Training-Only Feature Comparisons](tables/T05_nested_features.md)
- [T06_feature_validation: Feature Validation and Error Trade-Off](tables/T06_feature_validation.md)
- [T07_early_relations: Earlier Fixed-Settings Relationship Check](tables/T07_early_relations.md)
- [T08_error_transitions: Frozen Test Error Changes](tables/T08_error_transitions.md)
- [T09_human_diagnostics: Final Human Diagnostic Review](tables/T09_human_diagnostics.md)
- [T10_human_labels: Human Review Labels and Agreement](tables/T10_human_labels.md)
- [T11_body_length: Body Length Sensitivity](tables/T11_body_length.md)
- [T12_rating_disagreement: Rating Disagreement Subgroups](tables/T12_rating_disagreement.md)
- [T13_historical_swaps: Historical Body Replacement Checks](tables/T13_historical_swaps.md)
- [T14_inference_cost: Frozen Classical Inference Cost](tables/T14_inference_cost.md)

## Evidence Boundaries

- Primary test, reused validation, training-only folds, same-period holdout, secondary neural test and selected human review are different evidence sources.
- Do not combine their scores into one winner ranking or pool their intervals.
- The initial relation-feature AP decline and the later writing-feature false-alarm trade-off must remain visible.
- T13 preserves historical body swaps as appendix evidence with weak mechanism identification. No new swaps were run.
- True newer/source transfer, a separate title-relation ablation, optional metadata model evaluation and independent test confirmation of new numeric features remain unperformed.
- Historical latency is machine-specific and has no matched neural latency.

## Archive

See [experiment evaluation and inventory](../../docs/results/experiment_archive.md). The sibling `output/experiment_archive/20261205` contains exact public-source snapshots, a file-hash manifest and its seal. Private evidence is listed by hash only and remains under ignored `data/`.

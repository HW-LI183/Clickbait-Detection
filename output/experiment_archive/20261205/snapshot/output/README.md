# Output index

All final evaluation, poster, and report files are under this directory.

## Final report and archive

The [final report index](final_report/README.md) contains 14 Markdown tables,
eight figures in both SVG and PNG, complete captions and placement suggestions.
`final_report/table_data.json` retains full-precision numeric rows and source
paths; `figure_captions.json`, `build_checks.json` and `environment.json`
record interpretation, reconciliations and the plotting environment.

`experiment_archive/20261205/snapshot/` preserves exact public evidence,
scripts, protocols and evaluations at the checkpoint. Its `manifest.json`
hashes snapshots, report assets and private evidence (hashes only), and
`seal.json` anchors that manifest. These are additions; existing results
below remain unchanged. See the [evaluation inventory](../docs/results/experiment_archive.md)
and [archive protocol](../docs/protocols/report_archive_protocol.md).

## Frozen primary evidence

`frozen_primary/` contains the model bundle and the complete machine-readable
test evidence. These files define the frozen primary result and must not be
edited by hand.

| File | Contents |
| --- | --- |
| `frozen_primary/freeze_manifest.json` | Frozen settings, source hashes, environment, and artifact hashes. |
| `frozen_primary/frozen_models.joblib` | Six fitted classifiers, three fitted TF-IDF vectorizers, and thresholds. |
| `frozen_primary/reproduced_metrics.json` | Reproduced aggregate scores for all six models. |
| `frozen_primary/test_predictions.jsonl` | Prediction, score, threshold, and correctness for every test record. |
| `frozen_primary/error_analysis_summary.json` | Error and prediction-change counts. |
| `frozen_primary/error_case_candidates.jsonl` | Selected examples for manual error analysis. |

## Poster and report assets

`report_assets/` contains the files intended for direct use in the poster and
written report.

| File | Contents |
| --- | --- |
| `report_assets/primary_results.csv` | Complete main result table for spreadsheet or plotting software. |
| `report_assets/primary_results.md` | Main result table formatted for the report. |
| `report_assets/primary_results_table.svg` | Vector result table for the poster. |
| `report_assets/primary_macro_f1.svg` | Vector comparison of test Macro-F1. |
| `report_assets/primary_error_counts.svg` | Vector comparison of false positives and false negatives. |
| `report_assets/inference_time.json` | Full timing protocol, environment, and raw repeat measurements. |
| `report_assets/inference_time.csv` | Compact timing table for further analysis. |
| `report_assets/inference_time.md` | Human-readable timing table and measurement definition. |
| `report_assets/inference_latency.svg` | Vector inference-latency chart for the poster. |
| `report_assets/primary_error_analysis.md` | Qualitative and quantitative frozen error analysis. |
| `report_assets/report_assets_manifest.json` | Source and artifact hashes for this report-asset set. |

SVG is a vector format, so the figures can be resized for a poster without
becoming blurry. The CSV files retain unrounded numeric values.

`primary_evaluation.json` is the original published evaluation result used by
the freeze step.

## Exploratory follow-ups

| File | Contents |
| --- | --- |
| `report_validation_sensitivities.json` | Published validation length, relation-feature, and rating-agreement analyses. |
| `continuation_reproduction.json` | Checks of published validation outputs and frozen primary result tables in the continuation environment. |
| `exploratory_features/summary.json` | Training-only nested feature scores, chosen settings, fold changes, and provenance. |
| `exploratory_features/summary.md` | Readable feature comparison table; not a replacement for the primary test result. |
| `error_review_preparation.json` | Historical preparation-time sampling counts and hashes, before the human reviews were completed. |
| `error_review_summary.json` | Agreement and Cohen's kappa from the two completed original review packets. |
| `error_review/summary.json` | Per-reviewer and joint observations, diagnostic-stratum counts, label comparisons, and provenance. |
| `error_review/summary.md` | Historical first-round human-review tables, before adjudication. |
| `error_adjudication/summary.json` | Final human-adjudicated diagnostic counts, corpus-label comparisons, preserved first-round agreement, and source hashes. |
| `error_adjudication/summary.md` | Readable final review summary, retaining four uncertain labels. |
| `feature_validation/summary.json` | Training-selected settings and matched-budget scores on the already-used validation split. |
| `feature_validation/summary.md` | Compact exploratory comparison of C, writing cues, and all 15 numeric features. |
| `external_source_audit.json` | Initial official-ZIP member inspection, before text extraction. |
| `external_extraction.json` | Official archive/member metadata and extracted-text hashes; no image download. |
| `official_holdout/summary.json` | Six frozen-model scores on 17,450 de-overlapped additional same-period posts. |
| `official_holdout/summary.md` | Readable official holdout comparison and group-bootstrap intervals. |
| `transformer_benchmark/summary.json` | Nine DistilBERT runs, six length-matched linear controls, selections, seed aggregates, bootstrap contrasts, token coverage, and hashes. |
| `transformer_benchmark/summary.md` | Completed three-seed A/B/C comparison; positive mean article gains with intervals including zero. |

See `docs/results/continuation_results.md` from the repository root for
interpretation and `docs/results/review_followup_results.md` for the completed
review follow-up. `docs/results/adjudication_results.md` explains the completed
human adjudication. Original review packets, completed adjudication, source
text, merged final case records, and cross-validation selection records
remain under ignored `data/`. Human adjudication is complete with uncertainty
retained. The additional official holdout is complete but does not supply
newer or cross-source transfer evidence. The completed secondary Transformer
experiment is interpreted in `docs/results/transformer_benchmark_results.md`.

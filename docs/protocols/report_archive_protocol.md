# Completed Experiment Archive and Final Report Assets

Recorded December 5, 2026 (Asia/Shanghai).

## Purpose

Close the evaluation of all completed experiments at this checkpoint and
extract report tables and static scientific figures. This operation performs
no model fitting, threshold search, relabeling, new test scoring or new
body-mechanism experiment. Existing primary and secondary evidence stays intact.

## Evidence and Boundaries

Use original saved JSON as the numeric source; never transcribe rounded prose.
Keep primary test, reused validation, training-only nested folds, additional
same-period official holdout, secondary neural test, and selected human
review separate. Preserve negative AP changes, error trade-offs, uncertainty
and unperformed extensions. Do not create new confidence intervals from
fold SD or three-seed SD.

The evaluation inventory is `docs/results/experiment_archive.md`.
The report package contains 14 Markdown tables, eight figures in SVG/PNG,
full-precision table data, captions, source paths, build checks and environment.
Main-report and appendix placement are recommendations, not new selection rules.

## Sealing

`scripts/seal_report.py` refuses to replace either a report directory or an
archive directory. It first reconciles confusion matrices and Macro-F1,
nested fold means/SD, neural seed means/SD, error changes and human-review
denominators. It checks original processed inputs and frozen artifacts,
and the recorded producers/protocols for five recent experiments.

Copy the current public output files, scripts, protocols, result documents,
requirements, plan and README into an exact-byte archive snapshot. Record
SHA-256 and size for every copied file and generated report artifact. Record
hashes only for private processed data, reviews, model assets, fitted models,
selections and secondary predictions. Do not copy their contents into public
outputs. Dataset/runtime downloads and sync backups are not part of this
private-evidence inventory.

The manifest is anchored by `seal.json`. This is a tamper-evident checkpoint,
not a digital signature or filesystem-level write protection. Keep its seal
in version control when committing; no automatic commit/push is requested.
Future experiments must use fresh destinations rather than edit this snapshot.

## Commands

Install the report-only requirements into isolated `data/runtime/report_deps`
for the same Python interpreter. Do not replace experimental dependencies.

```powershell
python -m pip install -r requirements-report.txt --target data/runtime/report_deps
python scripts/seal_report.py
python scripts/seal_report.py --verify
python scripts/seal_report.py --verify --check-live --check-private
```

Default locations are `output/final_report/` and
`output/experiment_archive/20261205/`. Use fresh `--report-dir` and
`--archive-dir` paths when building another checkpoint. `--verify` requires
only public snapshots and report assets; `--check-private` additionally
requires the original local private evidence. `--check-live` detects edits to
the corresponding working files without invalidating the preserved snapshot.

Inspect all eight rendered figures for labels, nonblank content, axis units,
legends and uncertainty meanings before delivery. Synchronize public evidence
and documentation to both the local project and worktree; large/private
artifacts stay in the local ignored `data/` directory.

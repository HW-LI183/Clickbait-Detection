# Webis-Clickbait-17 data

The [primary A/B/C evaluation](output/primary_evaluation.json) compares teaser,
teaser + headline, and teaser + headline + body on the frozen test split.
The [matched wrong-body experiment](docs/results/matched_body_validation.md)
uses the validation split to compare the original body with a different article
of similar topic and length from the same archived news host.
Three [validation analyses](docs/results/validation_sensitivities.md) examine
how many body words help, what lexical overlap adds, and where annotators disagree.

The proposal uses the publicly labeled `clickbait17-train-170630.zip` from
Webis-Clickbait-17, Zenodo record 5530410. It does not require the much larger
web-page archive files in the same record.

Run with Python 3 (standard library only):

```powershell
python scripts/download_data.py --extract
```

This downloads about 937 MB into `data/`, verifies the archive against the
size and MD5 published by Zenodo, and extracts `instances.jsonl` and
`truth.jsonl`. A failed transfer leaves a `.part` file for the next run to
resume. Use `--dry-run` to inspect the current Zenodo metadata without a
download, or `--output-dir PATH` to choose a different location. Repeated
runs verify and reuse existing files; a mismatched file is never overwritten.

The files under `data/` are third-party research data, not generated code.

## Document index

The research documents are organized below. Paths in the protocols are
interpreted from the repository root unless they name a sibling protocol.

| Document | Purpose |
| --- | --- |
| [README.md](README.md) | Data access, commands, current configuration, and later ablation ideas. |
| [Group_Proposal.pdf](Group_Proposal.pdf) | Original group proposal and research motivation. |
| [plan.md](plan.md) | Revised study design, A/B/C contrasts, metrics, and schedule. |
| [Poster presentation Q&A](docs/presentation_qa.md) | Rubric-aligned English answers to 14 questions, with short spoken responses, project evidence, and follow-up notes. |
| [Preprocessing protocol](docs/protocols/protocol.md) | Frozen source hashes, cleaning, grouping, split, seed, and environment. |
| [Optional-feature protocol](docs/protocols/optional_features_protocol.md) | Cleaning and duplicate audit for captions, keywords, and description. |
| [TF-IDF pre-experiment protocol](docs/protocols/tfidf_preexperiment_protocol.md) | Training-only candidate grid and selection rule. |
| [Engineered-feature protocol](docs/protocols/engineered_features_protocol.md) | Definitions and train-only fitting for interpretable writing/relationship features. |
| [TF-IDF pre-experiment results](docs/results/tfidf_preexperiment_results.md) | Selected settings, pilot scores, and integrity checks. |
| [Output index](output/README.md) | Frozen evidence, poster tables and figures, inference timing, and error analysis. |
| [Completed experiment archive](docs/results/experiment_archive.md) | Evaluation of every completed experiment family, evidence boundaries, and unperformed extensions. |
| [Report archive protocol](docs/protocols/report_archive_protocol.md) | Exact-byte snapshots, private hash inventory, report extraction, and verification commands. |
| [Final report tables and figures](output/final_report/README.md) | Fourteen tables, eight SVG/PNG figures, captions, and main-report/appendix recommendations. |
| [Frozen primary error analysis](output/report_assets/primary_error_analysis.md) | Test errors, prediction changes, representative cases, and annotator-disagreement results. |
| [Validation sensitivity analyses](docs/results/validation_sensitivities.md) | Body length, teaser–body lexical features, and annotator agreement for both classifiers, with reproduction instructions. |
| [Continuation protocol](docs/protocols/continuation_protocol.md) | Approved training-only nested feature experiments, human-review sampling, and excluded body-mechanism work. |
| [Continuation results](docs/results/continuation_results.md) | Reproduction checks, feature comparisons, and honest completion status of follow-ups. |
| [Human error-review instructions](docs/results/error_review_instructions.md) | Independent blank review packets, category definitions, and agreement/adjudication commands. |
| [Review and feature-validation protocol](docs/protocols/review_followup_protocol.md) | Completed-review checks, descriptive summaries, and training-only selection for the exploratory validation follow-up. |
| [Review and feature-validation results](docs/results/review_followup_results.md) | First-round human agreement, disputed labels, and the matched-budget feature comparison. |
| [Adjudication protocol](docs/protocols/adjudication_protocol.md) | Completed human-decision validation, private merging, aggregate reporting, and unchanged primary results. |
| [Adjudication results](docs/results/adjudication_results.md) | Final diagnostic counts, corpus-label differences, retained uncertainty, and interpretation. |
| [Official holdout protocol](docs/protocols/official_holdout_protocol.md) | Additional same-period data, original-study overlap exclusions, and frozen-model evaluation. |
| [Official holdout results](docs/results/official_holdout_results.md) | Six frozen classifiers on 17,450 additional posts; not external-domain transfer. |
| [Transformer benchmark protocol](docs/protocols/transformer_benchmark_protocol.md) | Fixed DistilBERT revision, three seeds, 512-subword policy, length-matched controls, and selection lock. |
| [Transformer benchmark results](docs/results/transformer_benchmark_results.md) | Completed three-seed scores, length-matched controls, token coverage, and uncertain article gains. |

Machine-readable audits and detailed scores are under
`data/processed/`, `data/processed/optional/`,
`data/processed/tfidf_preexperiment/`, and
`data/processed/engineered/`. They are generated locally and excluded
from Git. Final evaluation files that belong in the poster or report are
indexed in `output/README.md`.

## Preprocessing

The frozen environment, input hashes, seed, text rules, duplicate-grouping
method, and split procedure are documented in
`docs/protocols/protocol.md`. From the
project root, run:

```powershell
python scripts/preprocess_data.py
python -m unittest discover -s scripts -p "test_*.py" -v
```

Preprocessing verifies the raw SHA-256 hashes before reading the files.
It audits missing and blank values in the required text fields and label.
It excludes records with an empty required teaser/title/body or fewer than
20 normalized body words, then saves the full body plus its first 1,000
words. Duplicate article
and teaser groups are kept intact in a seeded 70/15/15 split.

The validated outputs are `data/processed/records.jsonl`,
`data/processed/split_manifest.jsonl`, and `data/processed/audit.json`.
The first file contains only model-text inputs and IDs; labels and split
assignments are in the separate manifest. A rerun verifies identical
output bytes and refuses to overwrite different records or splits. A
documented protocol-only audit change requires an explicit existing-audit
hash with `--refresh-audit-if-sha256`. The earlier
diagnostic output, produced before the documented short-body rule, is
preserved in `data/processed-v1-diagnostic/` and must not be used for
modeling.

## Optional article metadata

`targetCaptions`, `targetKeywords`, and `targetDescription` are processed
separately under `docs/protocols/optional_features_protocol.md`. Run:

```powershell
python scripts/preprocess_optional_features.py
```

The sidecar in `data/processed/optional/` contains one cleaned row per
retained primary ID, duplicate-group IDs, and a field-level audit.
Missing optional text becomes an empty string and never changes the
frozen A/B/C sample or split. The audit reports repeated optional text
that spans train/validation/test; review that risk before using these
fields in a separate exploratory model. The primary results must not
be reselected based on this sidecar.

## Training-only TF-IDF pre-experiment

The candidate grid, group-aware four-fold procedure, pilot models, and
selection rule are fixed in
`docs/protocols/tfidf_preexperiment_protocol.md`. Install
`numpy`, `scipy`, `scikit-learn`, and `joblib` for the same Python interpreter.
For a local installation in `.python_deps`, run from the project root:

```powershell
py -3.11 -m pip install --target .python_deps numpy scipy scikit-learn joblib
$env:PYTHONPATH = (Resolve-Path .python_deps).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
py -3.11 scripts/tfidf_preexperiment.py
```

The script verifies the frozen processed-file hashes and uses only training
rows. It writes fold assignments, all pilot Macro-F1 scores, the selected
configuration, and fitted training-only vectorizers under
`data/processed/tfidf_preexperiment/`. Validation/test rows are not
vectorized or evaluated here. Only load the saved `joblib` artifact from
this trusted local run. If scoring completed but finalization was interrupted,
`--finalize-existing` verifies that every saved fold/condition/model score
is present before refitting the selected vectorizers.
The selected configuration and its training-only scores are summarized in
`docs/results/tfidf_preexperiment_results.md`.

This is the best **under the pre-registered selection rule**, not a global
optimum: only 24 vocabulary/ngram/weight candidates were considered, with
fixed-C pilot LR and linear SVM and four grouped training folds. The
six-cell mean Macro-F1 was 0.694241 for the frozen 5k/5k/15k, word
1-2 gram, 1:1:1 setting. Another candidate scored 0.696655, but its
0.002415 advantage was inside the pre-specified 0.005 complexity
tolerance. No validation/test evidence favors this choice, and its
ranking need not transfer to other models, corpora, preprocessing, or
additional features. Do not reinterpret pilot scores as final results.

## Interpretable feature sidecar

The definitions and train-only shared TF-IDF fitting rule are in
`docs/protocols/engineered_features_protocol.md`. With the local dependencies above:

```powershell
py -3.11 scripts/engineer_features.py
```

This writes 15 numeric writing/relationship features per retained ID to
`data/processed/engineered/features.jsonl`, with a hash audit and a
separate shared-space relation encoder. It includes no label and does
not fit a classifier. The main A/B/C TF-IDF vectorizers and frozen
comparison remain unchanged; any future feature scaling must be fitted
on training rows only, in a separately stated ablation.

## Data for exploratory ablations

Join sidecars by `id`, never by row position. Keep the same retained IDs
and the group-preserving assignments in `data/processed/split_manifest.jsonl`
for every comparable run. The following inputs are already available:

| Source | Available content | Intended use |
| --- | --- | --- |
| `data/processed/records.jsonl` | `post_text`, `title`, `body_1000`, `body_full` | Frozen A/B/C text; `body_full` can supply alternative body caps. |
| `data/processed/tfidf_preexperiment/vectorizers.joblib` | Three train-fitted, field-specific word TF-IDF encoders | Reproduce the frozen word-feature baseline; load only this trusted local artifact. |
| `data/processed/engineered/features.jsonl` | Seven post writing counts; post-title and post-body cosine, overlap recall, Jaccard, and length ratio (15 columns total) | Separate, interpretable feature ablations. Definitions and zero-vector audit are in `docs/protocols/engineered_features_protocol.md` and `data/processed/engineered/audit.json`. |
| `data/processed/engineered/relation_vectorizer.joblib` | Shared-space TF-IDF encoder fitted on training text only | Reproduce the two cross-field cosine columns; **not** a replacement for the main field-specific encoders. |
| `data/processed/optional/optional_features.jsonl` | Cleaned captions, keywords, and description, with empty strings for missing values | Exploratory metadata ablations only; consult the optional audit and duplicate groups first. |

Completed validation comparisons and remaining experiments:

1. **Writing cues:** The continuation compares C against C plus the seven
   writing counts using nested training-group folds. See
   `output/exploratory_features/summary.md`. This does not replace A or
   the published primary results.
2. **Text alignment:** The [validation results](docs/results/validation_sensitivities.md)
   compare C against C plus the four `post_body_*` relation features.
   The continuation separates cosine, lexical overlaps, and length ratio,
   then compares all four relations and all 15 numeric features.
   A B-plus-title-relations comparison remains a separate future experiment.
   Never give A a title/body relation feature it cannot observe.
3. **Character n-grams:** Add a new **post-only** character TF-IDF block
   with `analyzer="char"` and `ngram_range=(3, 5)` to each of A/B/C,
   keeping the original word blocks and the same character settings in
   all three conditions. The continuation fits this block separately
   inside every fold with a fixed 25,000-term cap and weight 0.5, then
   compares it against each condition's word baseline. A
   `char_wb` variant is a *separate* experiment, not an implicit swap.
4. **Body length:** The [validation results](docs/results/validation_sensitivities.md)
   compare 200, 500, 1,000, and 1,500 words from `body_full`. Each body
   vocabulary was fitted on training rows. The separate [wrong-body
   control](docs/results/matched_body_validation.md) swaps bodies between matched posts.
   No new swaps, body-only models, or article-only models are included
   in the approved continuation.
5. **Optional metadata:** Append captions, keywords, and description
   one field at a time to C, with explicit missingness indicators. These
   are not part of the main comparison. The optional audit reports
   cross-split duplicate groups; review and disclose that risk before
   interpreting any apparent gain. Do not resplit or select the primary
   result based on these fields.

For numeric sidecars, fit scaling on training rows only and apply it
unchanged to validation/test; choose its relative scale against sparse
TF-IDF before inspecting test results. Any new character vocabulary,
body-cap vocabulary, IDF, or learned feature selection likewise fits on
train only. Keep classifier family, records, split, metric, and tuning
budget matched within each ablation; record feature settings and paired
Macro-F1 differences. Use validation for predeclared ablation decisions,
reserve test for the final evaluation, and label additional comparisons
exploratory rather than using them to revise the primary C-A/C-B claims.

## Exploratory continuation

Completed training-only comparisons favor the seven writing cues as a compact
addition: mean Macro-F1 improved by 2.60 points for LR and 1.87 for SVM,
with Macro-F1 and AP gains in all four outer folds. All 15 numeric features
gave slightly higher mean Macro-F1. See the
[continuation results](docs/results/continuation_results.md) for the complete
interpretation, including weaker additions and the difference from the earlier
validation findings. These results do not change the primary test comparison.

Use CPython 3.11.9 with `requirements-exploratory.txt` for the December 4
continuation. This matches the recorded validation sensitivity environment;
it is separate from the historical freeze environment in
`requirements-freeze.txt`.

```powershell
python -m pip install -r requirements-exploratory.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python scripts/evaluate_feature_ablations.py
python scripts/review_errors.py prepare
```

Feature ablations use only the 13,506 training rows, with four outer and
three inner group folds. Encoders and numeric scalers are fitted inside
each fitting partition. All variants use the same regularization and
threshold grid. Summaries retain Macro-F1, AP, clickbait precision and
recall, fold dispersion, and paired changes against the matching baseline.
Because the word configuration was historically selected on the full
training split, this is an exploratory stability analysis conditional on
that configuration, not a new independent test.

If processed data is held in another checkout, pass `--processed-dir PATH`.
For validation reproduction, `evaluate_report_sensitivities.py` also accepts
`--truth-path PATH`. Use fresh output paths: published summaries refuse
replacement. `evaluate_feature_ablations.py --resume` can reuse complete
fold checkpoints only when input, code, protocol, and runtime fingerprints
match.

Both 80-post human review packets have now been completed and checked against
the frozen source text. Proposed-label agreement was 72.5% (kappa 0.469).
The 130 disputed category/label cells span 59 posts and have now all received
human adjudication. The merged private `data/error_review/resolved_review.csv`
has 80 final records: 46 labels match the corpus, 30 differ, and four remain
uncertain. Final extraction-noise flags cover 53 posts. The balanced diagnostic
sample does not estimate corpus-wide label-error or noise rates. Original
reviews and corpus labels remain unchanged. See the
[adjudication results](docs/results/adjudication_results.md) for interpretation.

The completed follow-up compares C, C plus seven writing cues, and C plus all
15 numeric features on the already-used validation split, with all
regularization and threshold choices made in training folds. Seven writing
cues improved LR Macro-F1 from 0.7690 to 0.7808 and SVM from 0.7723 to 0.7848;
AP also improved. All 15 features offered no further Macro-F1 or AP gain there.
Recall increased while precision decreased. Its commands are:

```powershell
python scripts/review_errors.py summarize --reviewer-a data/error_review/reviewer_a.csv --reviewer-b data/error_review/reviewer_b.csv --confirm-independent-human-review
python scripts/analyze_error_reviews.py
python scripts/validate_selected_features.py
python scripts/summarize_adjudication.py
```

These outputs already exist after a completed run; use fresh output and private
destinations when reproducing rather than replacing them. No human review
feedback is used to select features or change the frozen test labels.
An additional official holdout evaluation is complete; genuinely newer or
independently sourced transfer data remain unavailable for the specified
three-field task. See the secondary benchmarks below.

## Secondary benchmarks

The [official holdout](docs/results/official_holdout_results.md) uses 17,450
additional labeled posts after complete-text checks and original-study
duplicate exclusions. Frozen C scored 0.7565 LR / 0.7616 SVM Macro-F1,
above A and B for both models. Both archives cover December 2016 through
April 2017: this is same-benchmark stability evidence, not temporal or
cross-source transfer. Models, vocabularies, and thresholds were not refitted.

The completed [DistilBERT benchmark](docs/results/transformer_benchmark_results.md)
reports mean Macro-F1 of 0.7956 / 0.7985 / 0.8036 for A/B/C across three seeds.
All inputs outperform separate word-TF-IDF LR/SVM controls reading exactly
the same trimmed text. C-A and C-B improve by 0.79 and 0.51 points, but both
group-bootstrap intervals include zero; C's mean AP is slightly below A's.
The 512-subword limit clips 58.2% of original test bodies; original 1,000-word
primary C scores remain context rather than length-matched controls.
This is a fixed two-epoch secondary benchmark on previously inspected splits,
not independent confirmation or a replacement primary model.

These scripts run from the local delivery directory:

```powershell
python scripts/audit_external_source.py --output output/external_extraction.json --extract-dir data/external/webis17-official-test
python scripts/evaluate_official_holdout.py
py -3.11 scripts/benchmark_transformer.py
```

On a fresh environment, install the pinned
[Transformer dependencies](requirements-transformer.txt) into the isolated
`data/runtime/transformer_deps` target. The benchmark imports that directory
before the existing linear dependencies and never replaces system packages.
Prepare the local model files with Hugging Face `snapshot_download` for
`distilbert/distilbert-base-uncased`, revision
`12040accade4e8a0f71eabdb258fecc2e7e948be`, allowing `config.json`,
`model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`,
`README.md`, and `LICENSE`; use local directory
`data/models/distilbert-base-uncased-12040acc`. Training loads these files
offline and records their hashes.

Completed public/private destinations refuse replacement. Use fresh
`--output-dir` and `--private-dir` paths for reproductions. The source-audit
script uses `--output` and requires a fresh extraction directory. An interrupted
Transformer run can use `--resume` only with identical inputs, protocol,
code, environment, and completed checkpoint hashes.

## Formal frozen evaluation

The December 5 checkpoint seals all completed primary and exploratory
evidence without retraining. See the
[completed experiment inventory](docs/results/experiment_archive.md) and
[final report assets](output/final_report/README.md). Verify public snapshots
and report files with `python scripts/seal_report.py --verify`. In the full
local project, add `--check-live --check-private` to verify corresponding
working files and private models/reviews as well. Future experiments must
use fresh destinations; neither the old outputs nor this snapshot should
be overwritten. Figure production uses isolated `requirements-report.txt`,
not the model-training environment.

Use CPython 3.11.9. Install the recorded environment for that interpreter:

```powershell
py -3.11 -m pip install -r requirements-freeze.txt
```

After downloading and preprocessing the data, run the formal evaluation from
the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
py -3.11 scripts/report_primary.py --warmups 2 --repeats 10
```

This command loads the frozen model bundle, reconstructs the complete test
input, and verifies every score and class decision against
`output/frozen_primary/test_predictions.jsonl`. It then measures all six
models and writes the main result tables, poster-ready SVG figures, complete
timing records, and an artifact manifest to `output/report_assets/`.

The timing report separates one-time model and data loading from repeated
inference. End-to-end inference includes TF-IDF transformation, sparse block
assembly, classifier scoring, and thresholding. The JSON file retains every
repeat and the machine environment because inference time depends on the
computer used.

See `output/README.md` for a complete output index. Use the SVG files in a
poster because they remain sharp when resized; use the CSV or Markdown tables
in the written report.

## Rebuild the published freeze

The primary test result in `output/primary_evaluation.json` is frozen. Do not
use its test scores to retune a classifier, threshold, vectorizer, sample
rule, or split. The following command rebuilds the six published models from
their already selected settings, verifies every aggregate metric and changed
decision against the published result, and only then writes the frozen model
bundle and per-record test predictions:

```powershell
py -3.11 scripts/freeze_primary.py
```

The preprocessing protocol records CPython 3.11.9, and the deterministic tie
ordering in the frozen group split is not byte-identical under Python 3.13.
The command checks the processed-file hashes and stops rather than freezing a
different split.

The command refuses to overwrite `output/frozen_primary/`. Its outputs are:

| File | Purpose |
| --- | --- |
| `freeze_manifest.json` | Freeze policy, input and artifact hashes, environment, selected settings, and reproduced scores. |
| `frozen_models.joblib` | Train-fitted vectorizers, six classifiers, and frozen thresholds. Load only this trusted local artifact. |
| `test_predictions.jsonl` | Truth label, score, prediction, correctness, and A-to-B/C transition for every held-out test ID. |
| `reproduced_metrics.json` | Aggregate metrics reproduced from the frozen settings. |
| `error_analysis_summary.json` | False-positive, false-negative, correction, introduction, and direction counts. |
| `error_case_candidates.jsonl` | Deterministically selected corrected and introduced cases with short text excerpts for human review. |

The repository already contains `output/frozen_primary/`, so the rebuild
command refuses to replace it. Use that command only when reproducing the
freeze into an empty output directory, for example with `--output-dir` set to
a separate verification path. Use `report_primary.py` for the routine formal
evaluation command.

Re-running the exact frozen configuration is a reproducibility check, not a
new model-selection round. Any later body-length, engineered-feature, or
character-feature experiment must remain secondary or exploratory and must
not replace the published primary comparison.

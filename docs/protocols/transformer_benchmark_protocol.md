# Secondary Transformer Benchmark

Recorded on December 5, 2026 (Asia/Shanghai), before fitting.
Deliver all scripts, records, checkpoints, and results to
`D:\clickbait detection`; keep private artifacts under ignored `data/`.

## Scope

Compare A (teaser), B (teaser and headline), and C (both and article text)
using DistilBERT. This is a secondary extension on the existing group split,
not a replacement for the classical primary experiment. The validation
and test results have previously been inspected; this is not independent
confirmation. Human review/adjudication does not supply training labels
or determine this grid. No new body-mechanism experiment is included.

The independent newer/unseen-outlet transfer evaluation remains conditional
on a suitable labeled corpus. Audit the official additional Webis archive
for publicly available labels first. A same-corpus holdout, if usable, must
not be described as independent cross-source or modern-domain transfer.

## Frozen Inputs and Environment

Verify processed input hashes against the primary result and original audit,
retain all original IDs, labels, and duplicate groups, and verify frozen
model/prediction artifact hashes. Use only the original training rows for
fitting and validation rows for checkpoint/threshold selection.

Use `distilbert/distilbert-base-uncased` at immutable revision
`12040accade4e8a0f71eabdb258fecc2e7e948be`. Load local safetensors only.
Record hashes for all downloaded tokenizer/configuration/weight files.

The isolated GPU package is PyTorch `2.11.0+cu128`. Reuse the existing
CPython 3.11.9, Transformers 5.13.1, NumPy 2.4.6, Hugging Face Hub 1.23.0,
tokenizers 0.22.2, safetensors 0.8.0, and original pinned linear dependencies.
Record actual imported versions, CUDA, GPU, executable, script/dependency
hashes, and this protocol before training. Fail if CUDA/BF16 is unavailable.
No system package or original experiment dependency is replaced.

## Explicit Length Policy and Matched Controls

Tokenize the already-cleaned, at-most-1,000-word article body. Use the fast
uncased WordPiece tokenizer without automatic special tokens.

- Reserve up to 128 subwords for the teaser and 64 for the headline.
- Build `[CLS] teaser [SEP]` for A, append `headline [SEP]` for B, and
  append as many leading body subwords plus `[SEP]` as fit in 512 for C.
- Do not transfer unused headline/body budget into excluded fields.
  Keep A/B field visibility identical to C's corresponding fields.
- Save exact token-offset-trimmed field strings for matched TF-IDF controls.
  A subword cap may end inside a word; preserve the tokenizer's exact offset.
- Report per-split original and visible token lengths, field-truncation
  counts, body-token retention, and effective C body lengths.

Train separate field-wise TF-IDF LR/SVM controls on those same trimmed
strings, using existing 5k/5k/15k vocabulary caps, word 1-2 grams, `min_df=2`,
sublinear TF, equal field weights and existing block normalization.
The encoders fit training only. For each input/model use the original
C grid `(0.01, 0.1, 1, 10, 100)` and thresholds
`(0, -0.25, 0.25, -0.5, 0.5)`, selecting validation Macro-F1 with stable
first-grid ties. Fail on convergence warnings; use `max_iter=20000`.
The original full-length primary scores are context, not length-matched
architecture controls.

## Fine-Tuning

Run every A/B/C input at seeds 20261205, 20261206, and 20261207. Report all
seeds; do not select a best seed. Each run starts from the same fixed
pretrained backbone and a newly initialized binary classification head.

Use two full epochs, AdamW learning rate `2e-5`, weight decay `0.01`,
linear decay with 6% warmup, physical batch 8, accumulation 2 (effective
batch 16 except the final partial batch), max gradient norm 1, no class
weighting, and BF16 autocast. Use dynamic padding, one process,
zero loader workers, and four CPU threads. Normalize accumulated losses
by the actual number of examples in each update window.

Set Python, NumPy, CPU/CUDA and DataLoader seeds, deterministic Torch
algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and disable TF32.
Use SDPA attention. Fail on nonfinite loss or deterministic-operation
errors; do not silently change settings after inspecting scores.

At each epoch, compute validation positive-minus-negative logits. Evaluate
the same threshold grid as above, and retain the epoch/threshold maximizing
validation Macro-F1, with the earlier epoch/grid entry winning ties.
No learning-rate, epoch-budget, model-family, length, or seed search is
performed. This limited fixed-budget baseline is not a globally tuned
Transformer comparison.

## Selection Lock, Evaluation and Reproduction

Save the complete run manifest before fitting. Each completed seed/input
checkpoint records all epoch/threshold validation scores, selected settings,
and weight hashes. Interrupted runs may resume completed units only when
the manifest fingerprint and checkpoint hashes match exactly; restart an
incomplete unit deterministically from the pretrained model.

Finish selection for all six length-matched linear models and all nine
Transformer runs, then save a separate selection lock before any new test
scoring. Evaluate each locked model once on the original test IDs/labels.
Save secondary predictions privately, never in `output/frozen_primary/`.

Report per-run Macro-F1, AP, clickbait precision/recall/F1 and confusion
matrices; Transformer means/sample SD across the three seeds; matched
linear controls; per-seed C-A/C-B changes; and a 2,000-repetition
duplicate-group bootstrap for mean-seed C-A/C-B Macro-F1 differences
(seed 20261205). Seed variation is optimization variability, not independent
data replication. The bootstrap covers sampled test groups, conditional on
these fitted models and the fixed split.

Use fresh public/private destinations, exact resume fingerprints, and refuse
to replace final public results. Preserve frozen primary artifact hashes
before and after the run. No test-based retuning, original relabeling,
or primary-winner replacement is allowed.

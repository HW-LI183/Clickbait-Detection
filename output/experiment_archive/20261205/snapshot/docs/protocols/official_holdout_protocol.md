# Additional Official Webis Holdout

Recorded on December 5, 2026 (Asia/Shanghai), before scoring.

## Question and Scope

Do the frozen classical A/B/C models retain their relative performance on
the additional labeled `clickbait17-test-170720.zip` records, after excluding
overlap with the existing study?

Both the source and additional archive cover December 2016 through April
2017. This is an additional same-benchmark, same-period evaluation, not
temporal transfer, a newer corpus, or an unseen-publisher experiment.
The raw records do not expose publisher identifiers needed to establish
an unseen-publisher contrast. True external transfer remains pending.

## Acquisition and Integrity

Use Zenodo record 5530410 and the official additional ZIP. Record the
official archive size/MD5 and exact member CRCs. Extract only
`instances.jsonl` and `truth.jsonl` using HTTPS byte ranges and verify the
ZIP member CRCs plus local SHA-256. The full image-bearing archive is not
downloaded, so its published whole-archive MD5 is not recomputed.
Preserve source JSONL files, archive metadata, and extraction hashes.

## Cleaning and Overlap

Reuse the original `preprocess_data.prepare` rules: NFC/whitespace
normalization, nonempty teaser/title/body, minimum body length 20 words,
and a 1,000-word body cap. Audit missing fields and save exclusion reasons
privately. No rule is selected from new prediction performance.

Remove any extra record whose ID occurs in the original raw study archive,
including originally excluded records. Then run the existing duplicate
grouping algorithm jointly over all retained original study records
(training, validation, and test) plus all complete extra records.
This checks case-insensitive exact teaser/title/full-body identity and the
original candidate-based 5-word-shingle near-duplicate procedure.

Exclude every extra record in a component containing an original study
record, including transitive links. Retain remaining extra records and
their internal duplicate-group membership for clustered intervals.
The existing candidate heuristic is not an exhaustive search for every
semantic or topical overlap; describe the check at its actual scope.

## Evaluation

Use the six saved primary classifiers, fitted TF-IDF vectorizers, field
normalization, and decision thresholds without refitting or recalibration.
Verify processed input and primary artifact hashes before/after.
Save a manifest with source, producer/dependency/protocol hashes and the
environment before scoring. Never overwrite existing results.

Score all retained extra posts once and report Macro-F1, AP, clickbait
precision/recall/F1, confusion matrices, and a training-majority baseline.
Use the existing 2,000-repetition group bootstrap for C-A and C-B for
each model, with its fixed seed 20261121. Save complete secondary
predictions privately, not under the primary freeze directory.

Compare with original test scores descriptively; the two samples differ
after the extra overlap exclusions. No claim of a global model winner,
modern-domain robustness, or causal effect of text quality follows.
Do not train on these labels, tune thresholds, change primary metrics,
or generate human-review labels for missing ground truth.

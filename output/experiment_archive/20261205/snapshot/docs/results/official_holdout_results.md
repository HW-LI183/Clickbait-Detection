# Additional Official Webis Holdout

Run date: December 5, 2026 (Asia/Shanghai).

The frozen classical models retained the original A/B/C ordering on 17,450
additional posts: C (teaser, headline, and body) outperformed both shorter
inputs for LR and SVM. All four C-A/C-B group-bootstrap intervals were
above zero. This strengthens the same-benchmark evidence for article text;
it is not a newer-domain or cross-source transfer result.

## Sample and Independence

The additional source is the official `clickbait17-test-170720.zip` in
Zenodo record 5530410. Its public archive contains both instances and
human-provided corpus labels. Only the two JSONL members were extracted;
the image folder was not downloaded.

Both archives contain posts from December 1, 2016 to April 29, 2017.
The additional archive is a different same-period partition of the same
benchmark. Its records do not expose publisher identifiers sufficient to
establish an unseen-outlet contrast.

| Preparation step | Posts |
| --- | ---: |
| Raw additional archive | 18,979 |
| Excluded for required missing text or body below 20 words | 224 |
| Complete records with original raw IDs | 0 |
| Further exclusions connected to original study duplicate groups | 1,305 |
| Retained for evaluation | 17,450 |

The overlap check jointly grouped complete additional records with all
19,294 original study records, including original training, validation,
and test. It reused exact teaser/title/body matching and the original
candidate-based near-duplicate procedure, excluding entire components
touching original records. It is not exhaustive semantic overlap detection.

The final sample contains 3,979 clickbait and 13,471 no-clickbait posts
in 16,992 duplicate groups. Internal groups remain together in bootstrap
resampling. No new model or threshold was fitted on this sample.

## Frozen-Model Results

| Input | LR Macro-F1 | SVM Macro-F1 | LR AP | SVM AP |
| --- | ---: | ---: | ---: | ---: |
| A: teaser | 0.7356 | 0.7420 | 0.6268 | 0.6291 |
| B: teaser and headline | 0.7222 | 0.7361 | 0.5884 | 0.6264 |
| C: teaser, headline, and body | 0.7565 | 0.7616 | 0.6783 | 0.6812 |

Relative to A, C gains 2.09 LR and 1.96 SVM Macro-F1 points. Relative to B,
it gains 3.43 and 2.55 points. C also has higher AP in both comparisons,
so the benefit includes ranking quality, rather than only the fixed
classification threshold. B remains below A for both models.

| Contrast | Macro-F1 difference | 95% group-bootstrap interval |
| --- | ---: | --- |
| LR C-A | +0.0209 | [0.0139, 0.0278] |
| LR C-B | +0.0343 | [0.0269, 0.0417] |
| SVM C-A | +0.0196 | [0.0126, 0.0263] |
| SVM C-B | +0.0255 | [0.0196, 0.0315] |

Intervals use 2,000 duplicate-group bootstrap samples, conditional on these
frozen models and the retained additional sample. They do not establish
performance on a different publisher distribution or a modern news corpus.

Absolute C Macro-F1 is lower than on the original test: LR 0.7565 versus
0.7676 and SVM 0.7616 versus 0.7727. The additional sample has different
posts and extra overlap exclusions, so this descriptive difference alone
does not identify a cause or demonstrate temporal drift.

## Evidence and Research Status

- [Protocol](../protocols/official_holdout_protocol.md): scope, cleaning,
  transitive overlap exclusions, and fixed inference procedure.
- [Readable aggregate](../../output/official_holdout/summary.md) and
  [complete JSON](../../output/official_holdout/summary.json): metrics,
  confusion matrices, date ranges, diagnostics, and source hashes.
- [Extraction record](../../output/external_extraction.json): official
  archive metadata, member CRCs, and extracted-file SHA-256.

Acquisition used HTTPS byte ranges with ZIP-member CRC checks; the
image-bearing whole archive was not downloaded and its published full
MD5 was not recomputed. Source text, exclusions, prepared records,
prediction scores, and the pre-scoring manifest remain private under
`data/external/` and `data/reproductions/official_holdout/`.

All original primary artifacts passed before/after hash checks. This run
does not replace their metrics or tune from the additional labels.
The remaining external-transfer requirement is still a genuinely newer
or independently sourced labeled corpus with the necessary text fields.

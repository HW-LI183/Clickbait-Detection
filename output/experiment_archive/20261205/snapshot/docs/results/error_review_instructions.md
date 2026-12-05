# Structured Error Review

## Status

Both 80-post independent human packets have now been completed and summarized.
The original CSV files remain unchanged. Proposed-label agreement is 72.5%;
All 130 disputed category/label cells across 59 posts have now received human
adjudication. Final labels are determinate for 76 posts and uncertain for four.
See the [final results](adjudication_results.md), the historical
[follow-up report](review_followup_results.md), and the
[first-round review table](../../output/error_review/summary.md).

The sample uses only existing frozen LR A/C test predictions. Up to 20 posts
are drawn from each disjoint group: corrected errors, introduced errors,
persistent false positives, and persistent false negatives. Equal stratum
sizes support diagnosis, not estimates of corpus-wide error frequencies.

## Preparation

```powershell
python scripts/review_errors.py prepare
```

Use `--processed-dir PATH` if the frozen processed data is elsewhere.
The following files are private and ignored by Git:

- `data/error_review/reviewer_a.csv`
- `data/error_review/reviewer_b.csv`
- `data/error_review/private_key.csv`
- `data/error_review/sample_manifest.json`

The public `output/error_review_preparation.json` records hashes, seed, sample
counts, and pending-review status without article text. Do not give reviewers
the private key or existing model error narratives before their first review.
The prediction hash check accepts an exact match to the freeze manifest, or
that same match after CRLF-to-LF checkout normalization only. It records both
hashes and rejects every other byte change; the frozen artifact is not rewritten.

## Independent Review

Give one packet to each of two human reviewers. They should work independently
and use a stable, nonempty identity in the `reviewer` column on every row.
Do not change IDs or source-text fields.

Fill every category with `0` (absent), `1` (present), or `uncertain`:

| Column | Question |
| --- | --- |
| `extraction_noise` | Does the visible article contain navigation, placeholders, repeated boilerplate, or clearly unrelated extracted text? |
| `vague_or_ironic_teaser` | Is the teaser vague, sarcastic, or dependent on an unresolved reference? |
| `charged_wording` | Is emotionally loaded or provocative wording prominent? |
| `possible_truncation` | Does the visible body end before an apparently relevant explanation is complete? |
| `label_ambiguous` | Is a clickbait/non-clickbait judgment difficult to make from the supplied text? |
| `other_issue` | Is another issue relevant? Explain it in the rationale. |

Set `proposed_label` to `clickbait`, `no-clickbait`, or `uncertain`, and add a
specific `rationale`. Categories may overlap. These are reviewer observations,
not automatically established causes of the model's errors. Reviewers do not
see the gold labels, model predictions, or sampling groups in the initial packet.

## Agreement and Adjudication

Only after both human reviews are completed:

```powershell
python scripts/review_errors.py summarize `
  --reviewer-a data/error_review/reviewer_a.csv `
  --reviewer-b data/error_review/reviewer_b.csv `
  --confirm-independent-human-review
```

The command requires complete reviews and distinct identities. The confirmation
is the caller's assertion of independence; names alone do not establish it.
It reports observed agreement and Cohen's kappa separately per category,
treating `uncertain` as a third response. Kappa is null when undefined.

Disagreements are written to `data/error_review/disagreements.csv` for discussion.
After independent coding, consult the key and record adjudicated explanations
separately. Agreement is not proof of causal interpretation or gold-label
correctness. Do not use this test-error review to retune the published models.

## Current Adjudication Table

`data/error_review/adjudication.csv` has one row per disputed category/label
cell, including the source text and both original rationales. Its three
human decision columns were initially blank and are now completed:

- `adjudicator`: identity of the human adjudicator or the reviewers reaching a joint decision.
- `adjudicated_value`: `0`, `1`, or `uncertain` for a diagnostic flag;
  `clickbait`, `no-clickbait`, or `uncertain` when `category` is `proposed_label`.
- `adjudication_rationale`: the reason for the final decision, including why
  uncertainty remains when appropriate.

Keep IDs, categories, source text, and the original reviewer fields unchanged.
Discuss differences in the meaning of emotionally charged wording and label
ambiguity before deciding those cases; the first-round positive counts
differed substantially. Do not rewrite the first-round CSVs. An unresolved
case may stay `uncertain`; it must not silently disappear from the report.
The completed table passed validation without rewriting input files.
To summarize a completed table:

```powershell
python scripts/summarize_adjudication.py
```

The script checks the exact dispute set and original context, then saves the
private `data/error_review/resolved_review.csv` and public
`output/error_adjudication/summary.json` / `summary.md`.
These outputs already exist; a reproduction must supply fresh `--output-dir`
and `--resolved-path` destinations. The original review-analysis command
prepares a new blank adjudication table and must not replace the completed one.

Four uncertain final labels are retained as valid outcomes. No further
mandatory review form is outstanding; original labels and primary metrics
remain unchanged.

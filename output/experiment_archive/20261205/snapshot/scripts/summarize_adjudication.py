"""Validate human adjudication and summarize a separate diagnostic review."""

import argparse
import csv
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from evaluate_feature_ablations import exclusive_json
from review_errors import FLAGS, STRATA, load_review, stratum, write_csv
from tfidf_preexperiment import ROOT, read_jsonl, sha256


FIELDS = (*FLAGS, "proposed_label")
DECISION_COLUMNS = ("adjudicator", "adjudicated_value", "adjudication_rationale")
ADJUDICATION_COLUMNS = (
    "id", "stratum", "category", "post_text", "title", "body_1000",
    "reviewer_a_value", "reviewer_b_value", "reviewer_a_rationale",
    "reviewer_b_rationale", *DECISION_COLUMNS,
)
RESOLVED_COLUMNS = (
    "id", "stratum", "truth_class", *FIELDS,
    "label_matches_original", "adjudicated_categories",
)


def read_table(path, columns=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if columns is not None and reader.fieldnames != list(columns):
            raise ValueError(f"Unexpected CSV columns: {path.name}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row: {path.name}")
    return rows


def merge_decisions(a, b, key, records, adjudications):
    expected = {
        (row_id, field) for row_id in key for field in FIELDS
        if a[row_id][field] != b[row_id][field]
    }
    decisions = {}
    for row in adjudications:
        pair = (row["id"], row["category"])
        if pair not in expected or pair in decisions:
            raise ValueError("Unexpected or duplicate adjudication pair")
        row_id, field = pair
        original = {
            "id": row_id, "category": field, "stratum": key[row_id]["stratum"],
            **{name: records[row_id][name] for name in ("post_text", "title", "body_1000")},
            "reviewer_a_value": a[row_id][field],
            "reviewer_b_value": b[row_id][field],
            "reviewer_a_rationale": a[row_id]["rationale"],
            "reviewer_b_rationale": b[row_id]["rationale"],
        }
        if any(row[name] != value for name, value in original.items()):
            raise ValueError(f"Original adjudication context changed: {row_id}/{field}")
        if any(not row[name].strip() for name in DECISION_COLUMNS):
            raise ValueError(f"Incomplete adjudication: {row_id}/{field}")
        value = row["adjudicated_value"].strip()
        allowed = ("clickbait", "no-clickbait", "uncertain") if field == "proposed_label" else (
            "0", "1", "uncertain",
        )
        if value not in allowed:
            raise ValueError(f"Invalid adjudicated value: {row_id}/{field}")
        decisions[pair] = value
    if set(decisions) != expected:
        raise ValueError("Missing adjudication pairs")
    resolved = []
    for row_id in sorted(key):
        row = {
            "id": row_id, "stratum": key[row_id]["stratum"],
            "truth_class": key[row_id]["truth_class"],
        }
        row.update({
            field: decisions.get((row_id, field), a[row_id][field]) for field in FIELDS
        })
        row["label_matches_original"] = (
            "uncertain" if row["proposed_label"] == "uncertain"
            else str(int(row["proposed_label"] == row["truth_class"]))
        )
        row["adjudicated_categories"] = ",".join(
            field for field in FIELDS if (row_id, field) in decisions
        )
        resolved.append(row)
    return resolved, decisions


def final_counts(rows):
    categories = {}
    for flag in FLAGS:
        counts = Counter(row[flag] for row in rows)
        categories[flag] = {
            "n": len(rows), "positive": counts["1"], "negative": counts["0"],
            "uncertain": counts["uncertain"],
        }
    labels = Counter(row["proposed_label"] for row in rows)
    determinate = [row for row in rows if row["proposed_label"] != "uncertain"]
    matches = sum(row["proposed_label"] == row["truth_class"] for row in determinate)
    return {
        "n": len(rows), "categories": categories,
        "labels": {
            "counts": {name: labels[name] for name in ("clickbait", "no-clickbait", "uncertain")},
            "determinate": len(determinate), "uncertain": labels["uncertain"],
            "matches_original": matches, "differs_original": len(determinate) - matches,
            "original_clickbait_to_no_clickbait": sum(
                row["truth_class"] == "clickbait" and row["proposed_label"] == "no-clickbait"
                for row in determinate
            ),
            "original_no_clickbait_to_clickbait": sum(
                row["truth_class"] == "no-clickbait" and row["proposed_label"] == "clickbait"
                for row in determinate
            ),
        },
    }


def decision_counts(a, b, decisions):
    result = {}
    for field in FIELDS:
        pairs = [(row_id, value) for (row_id, name), value in decisions.items() if name == field]
        result[field] = {
            "adjudicated_cells": len(pairs),
            "matches_a": sum(value == a[row_id][field] for row_id, value in pairs),
            "matches_b": sum(value == b[row_id][field] for row_id, value in pairs),
            "third_value": sum(
                value not in (a[row_id][field], b[row_id][field]) for row_id, value in pairs
            ),
            "uncertain": sum(value == "uncertain" for _, value in pairs),
        }
    return result


def markdown_report(result):
    label = result["overall"]["labels"]
    lines = [
        "# Completed Human Adjudication", "",
        f"All {result['adjudicated_cells']} disputed cells across "
        f"{result['posts_with_adjudication']} posts have a human decision and rationale.",
        f"The merged diagnostic table contains {result['sample_rows']} posts. "
        f"Final labels are determinate for {label['determinate']} and uncertain for "
        f"{label['uncertain']}.",
        "", "## Final Diagnostic Flags", "",
        "| Category | Positive | Negative | Uncertain | Adjudicated cells |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for flag in FLAGS:
        counts = result["overall"]["categories"][flag]
        lines.append(
            f"| {flag} | {counts['positive']} | {counts['negative']} | "
            f"{counts['uncertain']} | {result['decisions'][flag]['adjudicated_cells']} |"
        )
    lines.extend([
        "", "Counts include retained first-round agreements and supplied adjudications.",
        "Categories can overlap. All flag denominators are the full diagnostic sample.",
        "", "## Final Proposed Labels", "",
        f"- Clickbait: {label['counts']['clickbait']}.",
        f"- No-clickbait: {label['counts']['no-clickbait']}.",
        f"- Uncertain: {label['uncertain']}.",
        f"- Matches the original corpus label: {label['matches_original']} of "
        f"{label['determinate']} determinate decisions.",
        f"- Differs from the original label: {label['differs_original']} of "
        f"{label['determinate']} determinate decisions.",
        f"- Original clickbait judged no-clickbait: "
        f"{label['original_clickbait_to_no_clickbait']}.",
        f"- Original no-clickbait judged clickbait: "
        f"{label['original_no_clickbait_to_clickbait']}.",
        "", "Label differences are annotation-review candidates, not proven corpus errors.",
        "The decisions concern the visible teaser, headline, and capped article body.",
        "", "## Diagnostic Strata", "",
        "| Original stratum | N | Determinate labels | Matches original | Differs | Uncertain |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tag in STRATA:
        counts = result["strata"][tag]
        labels = counts["labels"]
        lines.append(
            f"| {tag} | {counts['n']} | {labels['determinate']} | "
            f"{labels['matches_original']} | {labels['differs_original']} | "
            f"{labels['uncertain']} |"
        )
    lines.extend([
        "", "Strata retain their definitions from original labels and frozen LR A/C predictions.",
        "", "| Final positive category | Corrected | Introduced | Persistent FP | Persistent FN |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for flag in FLAGS:
        values = [result["strata"][tag]["categories"][flag]["positive"] for tag in STRATA]
        lines.append(f"| {flag} | " + " | ".join(map(str, values)) + " |")
    lines.extend([
        "", "## Decisions on Disputed Cells", "",
        "| Category | Matches A | Matches B | Third value | Final uncertain |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for field in FIELDS:
        counts = result["decisions"][field]
        lines.append(
            f"| {field} | {counts['matches_a']} | {counts['matches_b']} | "
            f"{counts['third_value']} | {counts['uncertain']} |"
        )
    agreement = result["first_round_agreement"]["proposed_label"]
    kappa = agreement["cohen_kappa"]
    kappa_text = "undefined" if kappa is None else f"{kappa:.3f}"
    lines.extend([
        "", "## Independent Agreement and Interpretation", "",
        f"First-round label agreement remains {agreement['agreement']:.1%}, "
        f"with Cohen's kappa {kappa_text}. Discussion does not revise that statistic.",
        "No post-adjudication kappa is calculated.",
        "", "The equally sampled error strata support diagnosis, not corpus prevalence.",
        "Observed issues are not demonstrated causes of prediction errors.",
        "Possible truncation does not establish an effect of the 1,000-word cap.",
        "Original review packets, labels, splits, models, and test predictions are unchanged.",
        "No new accuracy, feature selection, or training uses the adjudicated labels.",
        "", "The JSON record retains per-category decisions, first-round agreement,",
        "input/output hashes, execution environment, and frozen-artifact verification.",
        "Identities, rationales, article text, and the merged case table remain private.",
    ])
    return "\n".join(lines) + "\n"


def run(project_dir, adjudication_path, output_dir, resolved_path):
    if output_dir.exists() or resolved_path.exists():
        raise FileExistsError("Adjudication destinations must be fresh")
    private = project_dir / "data/error_review"
    agreement_path = project_dir / "output/error_review_summary.json"
    first_analysis_path = project_dir / "output/error_review/summary.json"
    sample_path = private / "sample_manifest.json"
    agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
    first_analysis = json.loads(first_analysis_path.read_text(encoding="utf-8"))
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    if sha256(agreement_path) != first_analysis["provenance"]["agreement_summary_sha256"]:
        raise ValueError("First-round agreement summary changed")
    key_path = private / "private_key.csv"
    if sha256(key_path) != sample["private_key_sha256"]:
        raise ValueError("Sampling key changed")
    key_rows = read_table(key_path)
    key = {row["id"]: row for row in key_rows}
    if len(key) != len(key_rows) or len(key) != sample["sample_rows"]:
        raise ValueError("Sampling-key IDs must be unique and complete")
    if dict(Counter(row["stratum"] for row in key_rows)) != sample["sample_counts"]:
        raise ValueError("Sampling strata changed")
    reviewers = []
    for name in ("a", "b"):
        path = private / f"reviewer_{name}.csv"
        if sha256(path) != agreement[f"reviewer_{name}_sha256"]:
            raise ValueError("Original independent review changed")
        reviewers.append(load_review(path, set(key)))
    if reviewers[0][0] == reviewers[1][0]:
        raise ValueError("Distinct original reviewers are required")
    a, b = reviewers[0][1], reviewers[1][1]
    for name, expected in sample["inputs_sha256"].items():
        if sha256(project_dir / "data/processed" / name) != expected:
            raise ValueError("Frozen processed data changed")
    records = read_jsonl(project_dir / "data/processed/records.jsonl")
    splits = read_jsonl(project_dir / "data/processed/split_manifest.jsonl")
    for reviewer in (a, b):
        for row_id in key:
            for field in ("post_text", "title", "body_1000"):
                if reviewer[row_id][field] != records[row_id][field]:
                    raise ValueError("Original reviewed source text changed")
    freeze_dir = project_dir / "output/frozen_primary"
    freeze_path = freeze_dir / "freeze_manifest.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    frozen_hashes = {}
    for name, metadata in freeze["artifacts"].items():
        path = freeze_dir / name
        actual = sha256(path)
        canonical = actual
        if actual != metadata["sha256"] and path.suffix in (".json", ".jsonl"):
            import hashlib
            canonical = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if metadata["sha256"] not in (actual, canonical):
            raise ValueError(f"Frozen artifact changed: {name}")
        frozen_hashes[name] = {
            "checkout_sha256": actual, "canonical_lf_sha256": canonical,
            "expected_sha256": metadata["sha256"],
        }
    predictions = read_jsonl(freeze_dir / "test_predictions.jsonl")
    for row_id, row in key.items():
        prediction = predictions[row_id]
        if (
            row["stratum"] != stratum(prediction)
            or row["truth_class"] != prediction["truth_class"]
            or row["A_prediction"] != prediction["models"]["A/logistic_regression"]["prediction"]
            or row["C_prediction"] != prediction["models"]["C/logistic_regression"]["prediction"]
            or row["truth_class"] != splits[row_id]["truthClass"]
            or splits[row_id]["split"] != "test"
        ):
            raise ValueError("Sampling key differs from frozen labels or predictions")
    adjudications = read_table(adjudication_path, ADJUDICATION_COLUMNS)
    resolved, decisions = merge_decisions(a, b, key, records, adjudications)
    if len(decisions) != agreement["disagreement_cells"]:
        raise ValueError("Disputed-cell count differs from original agreement summary")
    result = {
        "status": "human adjudication completed; final uncertainty retained",
        "scope": "balanced diagnostic sample, not corpus prevalence or a new accuracy evaluation",
        "sample_rows": len(resolved),
        "adjudicated_cells": len(decisions),
        "posts_with_adjudication": len({row_id for row_id, _ in decisions}),
        "overall": final_counts(resolved),
        "strata": {
            tag: final_counts([row for row in resolved if row["stratum"] == tag]) for tag in STRATA
        },
        "decisions": decision_counts(a, b, decisions),
        "first_round_agreement": agreement["agreement"],
        "provenance": {
            "completed_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "sample_seed": sample["seed"],
            "new_randomness": "none; deterministic descriptive aggregation",
            "input_sha256": {
                "adjudication.csv": sha256(adjudication_path),
                "reviewer_a.csv": sha256(private / "reviewer_a.csv"),
                "reviewer_b.csv": sha256(private / "reviewer_b.csv"),
                "private_key.csv": sha256(key_path),
                "sample_manifest.json": sha256(sample_path),
                "error_review_summary.json": sha256(agreement_path),
                "error_review/summary.json": sha256(first_analysis_path),
                **sample["inputs_sha256"],
            },
            "script_sha256": sha256(Path(__file__)),
            "dependency_sha256": {
                name: sha256(Path(__file__).parent / name) for name in (
                    "review_errors.py", "tfidf_preexperiment.py", "evaluate_feature_ablations.py",
                )
            },
            "protocol_sha256": sha256(project_dir / "docs/protocols/adjudication_protocol.md"),
            "freeze_manifest_sha256": sha256(freeze_path),
            "frozen_artifacts": frozen_hashes,
            "environment": {"python": sys.version, "platform": platform.platform()},
            "original_inputs_rewritten": False,
        },
    }
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(resolved_path, RESOLVED_COLUMNS, resolved)
    result["provenance"]["resolved_table_sha256"] = sha256(resolved_path)
    exclusive_json(output_dir / "summary.json", result)
    with (output_dir / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown_report(result))
    labels = result["overall"]["labels"]
    print(
        f"Merged {len(resolved)} posts and {len(decisions)} human decisions; "
        f"labels: {labels['matches_original']} match, {labels['differs_original']} differ, "
        f"{labels['uncertain']} uncertain"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    parser.add_argument("--adjudication-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resolved-path", type=Path, default=None)
    args = parser.parse_args()
    run(
        args.project_dir,
        args.adjudication_path or args.project_dir / "data/error_review/adjudication.csv",
        args.output_dir or args.project_dir / "output/error_adjudication",
        args.resolved_path or args.project_dir / "data/error_review/resolved_review.csv",
    )

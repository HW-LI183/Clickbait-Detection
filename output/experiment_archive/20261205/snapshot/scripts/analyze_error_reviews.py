"""Describe completed human reviews without adjudicating or changing labels."""

import argparse
import csv
import json
from pathlib import Path

from evaluate_feature_ablations import exclusive_json
from review_errors import FLAGS, STRATA, load_review, write_csv
from tfidf_preexperiment import ROOT, read_jsonl, sha256


def category_counts(a, b, ids, field):
    return {
        "n": len(ids),
        "both_positive": sum(a[key][field] == b[key][field] == "1" for key in ids),
        "both_negative": sum(a[key][field] == b[key][field] == "0" for key in ids),
        "reviewer_a_positive": sum(a[key][field] == "1" for key in ids),
        "reviewer_b_positive": sum(b[key][field] == "1" for key in ids),
        "reviewer_a_uncertain": sum(a[key][field] == "uncertain" for key in ids),
        "reviewer_b_uncertain": sum(b[key][field] == "uncertain" for key in ids),
        "disagreements": sum(a[key][field] != b[key][field] for key in ids),
    }


def label_counts(a, b, key):
    ids = sorted(key)
    agreed = [
        row_id for row_id in ids
        if a[row_id]["proposed_label"] == b[row_id]["proposed_label"] != "uncertain"
    ]
    result = {
        "n": len(ids),
        "joint_determinate": len(agreed),
        "joint_determinate_matches_original": sum(
            a[row_id]["proposed_label"] == key[row_id]["truth_class"] for row_id in agreed
        ),
        "joint_determinate_disagrees_original": sum(
            a[row_id]["proposed_label"] != key[row_id]["truth_class"] for row_id in agreed
        ),
        "reviewer_label_disagreements": sum(
            a[row_id]["proposed_label"] != b[row_id]["proposed_label"] for row_id in ids
        ),
    }
    for name, reviewer in (("reviewer_a", a), ("reviewer_b", b)):
        certain = [row_id for row_id in ids if reviewer[row_id]["proposed_label"] != "uncertain"]
        result[name] = {
            "determinate": len(certain),
            "uncertain": len(ids) - len(certain),
            "matches_original": sum(
                reviewer[row_id]["proposed_label"] == key[row_id]["truth_class"]
                for row_id in certain
            ),
        }
    return result


def markdown_report(result):
    lines = [
        "# Independent Human Error Review", "",
        "Two completed 80-post review packets; disagreements have not been adjudicated.",
        "The diagnostic sample has 20 posts in each of four error-transition strata.",
        "", "| Category | A positive | B positive | Both positive | Agreement | Kappa |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for flag in FLAGS:
        counts = result["categories"][flag]
        agreement = result["agreement"][flag]
        kappa = agreement["cohen_kappa"]
        kappa_text = "undefined" if kappa is None else f"{kappa:.3f}"
        lines.append(
            f"| {flag} | {counts['reviewer_a_positive']} | {counts['reviewer_b_positive']} "
            f"| {counts['both_positive']} | {agreement['agreement']:.1%} | {kappa_text} |"
        )
    label = result["labels"]
    agreement = result["agreement"]["proposed_label"]
    lines.extend([
        "", f"Proposed-label agreement: {agreement['agreement']:.1%}; "
        f"kappa {agreement['cohen_kappa']:.3f}.",
        f"Disputed category/label cells: {result['disagreement_cells']}; "
        f"posts with any disagreement: {result['posts_with_disagreement']}.",
        f"The reviewers agreed on a determinate label for {label['joint_determinate']} posts. "
        f"That label matched the original corpus label in "
        f"{label['joint_determinate_matches_original']} cases and differed in "
        f"{label['joint_determinate_disagrees_original']}.",
        "", "## Joint Positive Counts by Diagnostic Stratum", "",
        "| Category | Corrected | Introduced | Persistent FP | Persistent FN |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for flag in FLAGS:
        values = [result["strata"][tag]["categories"][flag]["both_positive"] for tag in STRATA]
        lines.append(f"| {flag} | " + " | ".join(str(value) for value in values) + " |")
    lines.extend([
        "", "Each stratum denominator is 20 in this run. Categories can overlap.",
        "Joint positives mean two matching observations, not an adjudicated cause of an error.",
        "The equal-stratum sample does not estimate prevalence in the corpus.",
        "Do not use these test-error observations to retune or relabel the primary experiment.",
        "", "A private adjudication table contains each disputed cell with both rationales;",
        "its adjudicator, final value, and adjudication rationale fields are blank.",
    ])
    return "\n".join(lines) + "\n"


def run(project_dir, output_dir, adjudication_path):
    if output_dir.exists() or adjudication_path.exists():
        raise FileExistsError("Review-analysis destinations must be fresh")
    private = project_dir / "data/error_review"
    summary_path = project_dir / "output/error_review_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads((private / "sample_manifest.json").read_text(encoding="utf-8"))
    if sha256(private / "private_key.csv") != manifest["private_key_sha256"]:
        raise ValueError("Sampling key changed")
    with (private / "private_key.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    key = {row["id"]: row for row in rows}
    if len(key) != len(rows) or len(key) != summary["sample_rows"]:
        raise ValueError("Invalid sampling-key IDs")
    reviewers = []
    for name in ("a", "b"):
        path = private / f"reviewer_{name}.csv"
        if sha256(path) != summary[f"reviewer_{name}_sha256"]:
            raise ValueError("Review changed after agreement calculation")
        reviewers.append(load_review(path, set(key)))
    if reviewers[0][0] == reviewers[1][0]:
        raise ValueError("Distinct human reviewers are required")
    a, b = reviewers[0][1], reviewers[1][1]
    for name, expected in manifest["inputs_sha256"].items():
        if sha256(project_dir / "data/processed" / name) != expected:
            raise ValueError("Frozen processed inputs changed")
    records = read_jsonl(project_dir / "data/processed/records.jsonl")
    for reviewer in (a, b):
        for row_id in key:
            for field in ("post_text", "title", "body_1000"):
                if reviewer[row_id][field] != records[row_id][field]:
                    raise ValueError(f"Reviewed source text changed for {row_id}: {field}")
    ids = sorted(key)
    categories = {flag: category_counts(a, b, ids, flag) for flag in FLAGS}
    strata = {}
    for tag in STRATA:
        subset = {row_id: row for row_id, row in key.items() if row["stratum"] == tag}
        strata[tag] = {
            "n": len(subset),
            "categories": {flag: category_counts(a, b, sorted(subset), flag) for flag in FLAGS},
            "labels": label_counts(a, b, subset),
        }
    disputed = []
    for row_id in ids:
        for field in (*FLAGS, "proposed_label"):
            if a[row_id][field] == b[row_id][field]:
                continue
            disputed.append({
                "id": row_id, "stratum": key[row_id]["stratum"], "category": field,
                **{name: records[row_id][name] for name in ("post_text", "title", "body_1000")},
                "reviewer_a_value": a[row_id][field], "reviewer_b_value": b[row_id][field],
                "reviewer_a_rationale": a[row_id]["rationale"],
                "reviewer_b_rationale": b[row_id]["rationale"],
                "adjudicator": "", "adjudicated_value": "", "adjudication_rationale": "",
            })
    if len(disputed) != summary["disagreement_cells"]:
        raise ValueError("Disagreement count does not reproduce the agreement summary")
    result = {
        "status": "completed independent reviews; human adjudication pending",
        "scope": "balanced diagnostic sample, not corpus prevalence or causal error attribution",
        "sample_rows": len(ids), "agreement": summary["agreement"],
        "categories": categories, "strata": strata, "labels": label_counts(a, b, key),
        "disagreement_cells": len(disputed),
        "posts_with_disagreement": len({row["id"] for row in disputed}),
        "provenance": {
            "agreement_summary_sha256": sha256(summary_path),
            "reviewer_a_sha256": summary["reviewer_a_sha256"],
            "reviewer_b_sha256": summary["reviewer_b_sha256"],
            "sample_manifest_sha256": sha256(private / "sample_manifest.json"),
            "script_sha256": sha256(Path(__file__)),
            "protocol_sha256": sha256(project_dir / "docs/protocols/review_followup_protocol.md"),
            "source_text_matches_frozen_records": True,
        },
    }
    columns = (
        "id", "stratum", "category", "post_text", "title", "body_1000",
        "reviewer_a_value", "reviewer_b_value", "reviewer_a_rationale", "reviewer_b_rationale",
        "adjudicator", "adjudicated_value", "adjudication_rationale",
    )
    adjudication_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(adjudication_path, columns, disputed)
    exclusive_json(output_dir / "summary.json", result)
    with (output_dir / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown_report(result))
    print(f"Summarized {len(ids)} reviews; prepared {len(disputed)} disputed cells for humans")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/error_review")
    parser.add_argument("--adjudication-path", type=Path, default=ROOT / "data/error_review/adjudication.csv")
    args = parser.parse_args()
    run(args.project_dir, args.output_dir, args.adjudication_path)

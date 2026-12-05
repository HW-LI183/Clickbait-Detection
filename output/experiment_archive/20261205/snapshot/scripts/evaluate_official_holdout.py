"""Evaluate frozen classical models on a de-overlapped official Webis holdout."""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from email.utils import parsedate_to_datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn

from evaluate_primary import group_intervals, metrics
from preprocess_data import INPUT_HASHES, field_audit, group_records, prepare, write_jsonl
from report_primary import transform_condition
from tfidf_preexperiment import CONDITIONS, FIELDS, MODELS, ROOT, read_jsonl, sha256


def exclusive_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def nonoverlap_groups(groups, original_count, combined):
    retained, rejected, membership = [], [], {}
    for group_id, indices in groups.items():
        crosses = any(index < original_count for index in indices)
        for index in indices:
            if index >= original_count:
                row = combined[index]
                (rejected if crosses else retained).append(row)
                if not crosses:
                    membership[row["id"]] = group_id
    return sorted(retained, key=lambda row: row["id"]), rejected, membership


def date_range(instances):
    dates = [parsedate_to_datetime(row["postTimestamp"]) for row in instances.values()]
    return {"min": min(dates).isoformat(), "max": max(dates).isoformat()}


def grouping_rows(records):
    return [
        {**records[key], "body_words": len(records[key]["body_full"].split())}
        for key in sorted(records)
    ]


def markdown_report(result):
    lines = [
        "# Additional Official Webis Holdout", "",
        "Additional same-benchmark, same-period evaluation; not temporal or cross-source transfer.",
        f"Retained {result['retained']} posts after complete-text and overlap checks.",
        "", "## Frozen-Model Results", "",
        "| Input | LR Macro-F1 | SVM Macro-F1 | LR AP | SVM AP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for condition in CONDITIONS:
        lr, svm = [result["models"][f"{condition}/{name}"] for name in MODELS]
        lines.append(
            f"| {condition} | {lr['macro_f1']:.4f} | {svm['macro_f1']:.4f} | "
            f"{lr['average_precision']:.4f} | {svm['average_precision']:.4f} |"
        )
    lines.extend(["", "## Group Bootstrap Contrasts", ""])
    for name, contrasts in result["contrasts"].items():
        for contrast, values in contrasts.items():
            lines.append(
                f"- {name}, {contrast}: delta {values['delta']:.4f}; "
                f"95% interval [{values['ci95'][0]:.4f}, {values['ci95'][1]:.4f}]."
            )
    lines.extend([
        "", "## Sample Accounting", "",
        f"- Raw extra archive: {result['raw_posts']}.",
        f"- Missing required text or body shorter than 20 words: {result['incomplete']}.",
        f"- Complete rows sharing original raw IDs: {result['shared_ids']}.",
        f"- Further complete rows in groups connected to original study records: "
        f"{result['cross_study_duplicate_posts']}.",
        f"- Final extra posts: {result['retained']}, in {result['retained_groups']} groups.",
        f"- Final labels: {json.dumps(result['label_counts'], sort_keys=True)}.",
        "", "No model, vocabulary, or threshold was fitted or selected on these posts.",
        "Near-duplicate checks use the original candidate heuristic, not exhaustive semantic matching.",
        "Frozen primary artifacts are unchanged. Complete metrics and provenance are in the JSON.",
    ])
    return "\n".join(lines) + "\n"


def run(external_dir, private_dir, output_dir):
    if output_dir.exists() or private_dir.exists():
        raise FileExistsError("Official holdout destinations must be fresh")
    extraction_path = ROOT / "output/external_extraction.json"
    extraction = json.loads(extraction_path.read_text())
    for name, expected in extraction["extracted_sha256"].items():
        if sha256(external_dir / name) != expected:
            raise ValueError("Extracted official source changed")
    if set(extraction["extracted_sha256"]) != {"instances.jsonl", "truth.jsonl"}:
        raise ValueError("Both source text and independently supplied truth are required")
    primary_path = ROOT / "output/primary_evaluation.json"
    primary = json.loads(primary_path.read_text())
    for name, expected in primary["inputs_sha256"].items():
        if sha256(ROOT / "data/processed" / name) != expected:
            raise ValueError("Original processed inputs changed")
    freeze_dir = ROOT / "output/frozen_primary"
    freeze_path = freeze_dir / "freeze_manifest.json"
    freeze = json.loads(freeze_path.read_text())
    frozen_hashes = {}
    for name, metadata in freeze["artifacts"].items():
        content = (freeze_dir / name).read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        canonical = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() if name.endswith(
            (".json", ".jsonl")
        ) else actual
        if metadata["sha256"] not in (actual, canonical):
            raise ValueError("Frozen primary artifact changed")
        frozen_hashes[name] = actual
    instances = read_jsonl(external_dir / "instances.jsonl")
    truth = read_jsonl(external_dir / "truth.jsonl")
    rows, incomplete = prepare(instances, truth)
    if sha256(ROOT / "data/instances.jsonl") != INPUT_HASHES["instances.jsonl"]:
        raise ValueError("Original raw study instances changed")
    original_raw = read_jsonl(ROOT / "data/instances.jsonl")
    original_records = read_jsonl(ROOT / "data/processed/records.jsonl")
    id_overlaps = [row for row in rows if row["id"] in original_raw]
    extra = [row for row in rows if row["id"] not in original_raw]
    original = grouping_rows(original_records)
    combined = original + extra
    print(f"Grouping {len(original)} original and {len(extra)} complete additional posts.", flush=True)
    groups, group_diagnostics = group_records(combined)
    retained, crossed, membership = nonoverlap_groups(groups, len(original), combined)
    if not retained or set(row["truthClass"] for row in retained) != {"clickbait", "no-clickbait"}:
        raise ValueError("A nonempty binary-labeled extra sample is required")
    private_dir.mkdir(parents=True)
    write_jsonl(private_dir / "records.jsonl", retained)
    write_jsonl(private_dir / "exclusions.jsonl", incomplete + [
        {"id": row["id"], "reasons": ["original_raw_id"]} for row in id_overlaps
    ] + [{"id": row["id"], "reasons": ["duplicate_component_crosses_original_study"]} for row in crossed])
    manifest = {
        "scope": "additional same-period official holdout, not external-domain transfer",
        "sources": extraction,
        "original_processed_sha256": primary["inputs_sha256"],
        "original_raw_sha256": sha256(ROOT / "data/instances.jsonl"),
        "retained_records_sha256": sha256(private_dir / "records.jsonl"),
        "exclusions_sha256": sha256(private_dir / "exclusions.jsonl"),
        "frozen_artifact_sha256": frozen_hashes,
        "protocol_sha256": sha256(ROOT / "docs/protocols/official_holdout_protocol.md"),
        "script_sha256": sha256(Path(__file__)),
        "dependencies_sha256": {name: sha256(ROOT / "scripts" / name) for name in (
            "preprocess_data.py", "evaluate_primary.py", "tfidf_preexperiment.py", "report_primary.py",
        )},
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__,
        },
    }
    exclusive_json(private_dir / "manifest.json", manifest)
    print(f"Locked {len(retained)} additional posts; starting frozen inference.", flush=True)
    bundle = joblib.load(freeze_dir / "frozen_models.joblib")
    texts = {field: [row[field] for row in retained] for field in FIELDS}
    y = np.asarray([row["truthClass"] == "clickbait" for row in retained])
    group_ids = [membership[row["id"]] for row in retained]
    results, predictions, scores_by_model = {}, {}, {}
    for condition in CONDITIONS:
        matrix = transform_condition(bundle, condition, texts)
        for model_name in MODELS:
            name = f"{condition}/{model_name}"
            scores = bundle["models"][name].decision_function(matrix)
            predicted = scores >= bundle["thresholds"][name]
            results[name] = metrics(y, predicted, scores)
            predictions[name], scores_by_model[name] = predicted, scores
            print(f"{name}: Macro-F1={results[name]['macro_f1']:.6f}", flush=True)
    prediction_path = private_dir / "predictions.jsonl"
    write_jsonl(prediction_path, [
        {
            "id": row["id"], "truth_class": row["truthClass"], "group_id": group_ids[i],
            "models": {
                name: {"score": float(scores_by_model[name][i]), "prediction": bool(predictions[name][i])}
                for name in results
            },
        } for i, row in enumerate(retained)
    ])
    splits = read_jsonl(ROOT / "data/processed/split_manifest.jsonl")
    training_labels = Counter(row["truthClass"] for row in splits.values() if row["split"] == "train")
    majority_value = training_labels.most_common(1)[0][0] == "clickbait"
    majority = np.full(len(y), majority_value)
    result = {
        "scope": manifest["scope"], "raw_posts": len(instances), "incomplete": len(incomplete),
        "shared_ids": len(id_overlaps), "cross_study_duplicate_posts": len(crossed),
        "retained": len(retained), "retained_groups": len(set(group_ids)),
        "label_counts": dict(Counter(row["truthClass"] for row in retained)),
        "date_ranges": {"original": date_range(original_raw), "additional": date_range(instances)},
        "missing_text_audit": field_audit(instances, ("postText", "targetTitle", "targetParagraphs")),
        "grouping_diagnostics": group_diagnostics,
        "models": results, "majority": metrics(y, majority, majority),
        "contrasts": {
            model: group_intervals(y, group_ids, [predictions[f"{condition}/{model}"]
                                                for condition in CONDITIONS])
            for model in MODELS
        },
        "original_test_context": {key: {metric: cell[metric] for metric in (
            "macro_f1", "average_precision",
        )} for key, cell in primary["models"].items()},
        "provenance": {
            "manifest": manifest, "predictions_sha256": sha256(prediction_path),
            "frozen_primary_unchanged": True,
        },
    }
    for name, expected in frozen_hashes.items():
        if sha256(freeze_dir / name) != expected:
            raise ValueError("Frozen primary artifact changed during holdout inference")
    exclusive_json(output_dir / "summary.json", result)
    with (output_dir / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown_report(result))
    print("Additional official holdout evaluation completed.", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-dir", type=Path, default=ROOT / "data/external/webis17-official-test")
    parser.add_argument("--private-dir", type=Path, default=ROOT / "data/reproductions/official_holdout")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/official_holdout")
    args = parser.parse_args()
    run(args.external_dir, args.private_dir, args.output_dir)

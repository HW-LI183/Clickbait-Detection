"""Prepare blinded human error-review packets and summarize completed reviews."""

import argparse
import csv
import hashlib
import json
import math
import random
import warnings
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from evaluate_feature_ablations import SEED, exclusive_json
from tfidf_preexperiment import ROOT, read_jsonl, sha256


FLAGS = (
    "extraction_noise", "vague_or_ironic_teaser", "charged_wording",
    "possible_truncation", "label_ambiguous", "other_issue",
)
STRATA = ("corrected", "introduced", "persistent_fp", "persistent_fn")
REVIEW_COLUMNS = (
    "id", "post_text", "title", "body_1000", "reviewer",
    *FLAGS, "proposed_label", "rationale",
)


def verify_prediction_bytes(path, expected):
    actual = sha256(path)
    canonical = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if actual != expected and canonical != expected:
        raise ValueError("Frozen predictions changed beyond checkout line endings")
    return {"checkout_sha256": actual, "canonical_lf_sha256": canonical, "expected_sha256": expected}


def stratum(row):
    base = row["models"]["A/logistic_regression"]
    current = row["models"]["C/logistic_regression"]
    for cell in (base, current):
        if cell["correct"] != (cell["prediction"] == row["truth_class"]):
            raise ValueError("Frozen correctness flag differs from label")
    if not base["correct"] and current["correct"]:
        return "corrected"
    if base["correct"] and not current["correct"]:
        return "introduced"
    if not base["correct"] and not current["correct"]:
        return "persistent_fp" if current["prediction"] == "clickbait" else "persistent_fn"
    return None


def select_sample(predictions, per_stratum):
    if per_stratum <= 0:
        raise ValueError("Sample size must be positive")
    pools = {name: [] for name in STRATA}
    for key, row in sorted(predictions.items()):
        tag = stratum(row)
        if tag:
            pools[tag].append(key)
    rng = random.Random(SEED)
    selected = {}
    for tag in STRATA:
        for key in rng.sample(pools[tag], min(per_stratum, len(pools[tag]))):
            selected[key] = tag
    order = sorted(selected)
    rng.shuffle(order)
    return order, selected, {tag: len(pool) for tag, pool in pools.items()}


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def prepare(processed_dir, frozen_dir, private_dir, public_path, per_stratum=20):
    if private_dir.exists() or public_path.exists():
        raise FileExistsError("Review destination already exists; choose fresh paths")
    primary = json.loads((ROOT / "output/primary_evaluation.json").read_text(encoding="utf-8"))
    hashes = {name: sha256(processed_dir / name) for name in primary["inputs_sha256"]}
    if hashes != primary["inputs_sha256"]:
        raise ValueError("Processed data differs from the frozen primary inputs")
    freeze = json.loads((frozen_dir / "freeze_manifest.json").read_text(encoding="utf-8"))
    prediction_path = frozen_dir / "test_predictions.jsonl"
    prediction_hashes = verify_prediction_bytes(
        prediction_path, freeze["artifacts"]["test_predictions.jsonl"]["sha256"],
    )
    predictions = read_jsonl(prediction_path)
    manifest = read_jsonl(processed_dir / "split_manifest.jsonl")
    test_ids = {key for key, row in manifest.items() if row["split"] == "test"}
    if set(predictions) != test_ids:
        raise ValueError("Frozen prediction IDs differ from the test split")
    for key, row in predictions.items():
        if row["truth_class"] != manifest[key]["truthClass"] or row["group_id"] != manifest[key]["group_id"]:
            raise ValueError("Frozen labels or groups differ from the split")
    order, selected, pools = select_sample(predictions, per_stratum)
    records = read_jsonl(processed_dir / "records.jsonl")
    rows = [
        {column: records[key].get(column, "") if column in ("post_text", "title", "body_1000")
         else key if column == "id" else "" for column in REVIEW_COLUMNS}
        for key in order
    ]
    private_dir.mkdir(parents=True)
    for name in ("reviewer_a.csv", "reviewer_b.csv"):
        write_csv(private_dir / name, REVIEW_COLUMNS, rows)
    write_csv(
        private_dir / "private_key.csv",
        ("id", "stratum", "truth_class", "A_prediction", "C_prediction"),
        [{"id": key, "stratum": selected[key], "truth_class": predictions[key]["truth_class"],
          "A_prediction": predictions[key]["models"]["A/logistic_regression"]["prediction"],
          "C_prediction": predictions[key]["models"]["C/logistic_regression"]["prediction"]}
         for key in order],
    )
    sample_manifest = {
        "status": "prepared; independent human reviews pending",
        "seed": SEED, "per_stratum": per_stratum, "sample_rows": len(order),
        "pool_counts": pools, "sample_counts": dict(Counter(selected.values())),
        "scope": "balanced diagnostic sample; not an error-prevalence estimate",
        "inputs_sha256": hashes, "predictions_sha256": sha256(prediction_path),
        "prediction_hash_verification": prediction_hashes,
        "private_key_sha256": sha256(private_dir / "private_key.csv"),
        "script_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(ROOT / "docs/protocols/continuation_protocol.md"),
    }
    exclusive_json(private_dir / "sample_manifest.json", sample_manifest)
    exclusive_json(public_path, sample_manifest)
    return sample_manifest


def load_review(path, expected):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
        raise ValueError("Review IDs must match the prepared sample exactly once")
    names = {row.get("reviewer", "").strip() for row in rows}
    if len(names) != 1 or not next(iter(names)):
        raise ValueError("Every row needs the same nonempty reviewer identity")
    for row in rows:
        if any(row.get(flag) not in ("0", "1", "uncertain") for flag in FLAGS):
            raise ValueError("Every category needs 0, 1, or uncertain; blank packets cannot be summarized")
        if row.get("proposed_label") not in ("clickbait", "no-clickbait", "uncertain"):
            raise ValueError("Every proposed label must be completed")
        if not row.get("rationale", "").strip():
            raise ValueError("Every review needs a rationale")
    return next(iter(names)), {row["id"]: row for row in rows}


def summarize(private_dir, reviewer_a, reviewer_b, output_path, confirmed=False):
    if not confirmed:
        raise ValueError("Explicit confirmation of two independent human reviews is required")
    if output_path.exists():
        raise FileExistsError("Review summary already exists")
    with (private_dir / "private_key.csv").open(encoding="utf-8", newline="") as stream:
        key = {row["id"]: row for row in csv.DictReader(stream)}
    sample_manifest = json.loads((private_dir / "sample_manifest.json").read_text(encoding="utf-8"))
    if sha256(private_dir / "private_key.csv") != sample_manifest["private_key_sha256"]:
        raise ValueError("Review sampling key changed")
    name_a, a = load_review(reviewer_a, set(key))
    name_b, b = load_review(reviewer_b, set(key))
    if name_a == name_b:
        raise ValueError("Two distinct reviewers are required")
    agreements, disagreements = {}, []
    for flag in (*FLAGS, "proposed_label"):
        values_a = [a[row_id][flag] for row_id in sorted(key)]
        values_b = [b[row_id][flag] for row_id in sorted(key)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            kappa = cohen_kappa_score(values_a, values_b)
        agreements[flag] = {
            "agreement": sum(x == y for x, y in zip(values_a, values_b)) / len(key),
            "cohen_kappa": float(kappa) if math.isfinite(kappa) else None,
            "reviewer_a_counts": dict(Counter(values_a)), "reviewer_b_counts": dict(Counter(values_b)),
        }
        disagreements.extend(
            {"id": row_id, "stratum": key[row_id]["stratum"], "category": flag,
             "reviewer_a_value": a[row_id][flag], "reviewer_b_value": b[row_id][flag]}
            for row_id in sorted(key) if a[row_id][flag] != b[row_id][flag]
        )
    disagreement_path = private_dir / "disagreements.csv"
    if disagreement_path.exists():
        raise FileExistsError("Adjudication file already exists")
    write_csv(
        disagreement_path,
        ("id", "stratum", "category", "reviewer_a_value", "reviewer_b_value"), disagreements,
    )
    result = {
        "status": "two identified reviews summarized; disagreements not yet adjudicated",
        "human_independence": "asserted by the caller, not verifiable from CSV alone",
        "sample_rows": len(key), "reviewer_a_sha256": sha256(reviewer_a),
        "reviewer_b_sha256": sha256(reviewer_b), "agreement": agreements,
        "disagreement_cells": len(disagreements),
        "scope": "diagnostic sample only; null kappa means undefined for constant ratings",
    }
    exclusive_json(output_path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prep = subparsers.add_parser("prepare")
    prep.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    prep.add_argument("--frozen-dir", type=Path, default=ROOT / "output/frozen_primary")
    prep.add_argument("--private-dir", type=Path, default=ROOT / "data/error_review")
    prep.add_argument("--manifest", type=Path, default=ROOT / "output/error_review_preparation.json")
    prep.add_argument("--per-stratum", type=int, default=20)
    summary = subparsers.add_parser("summarize")
    summary.add_argument("--private-dir", type=Path, default=ROOT / "data/error_review")
    summary.add_argument("--reviewer-a", type=Path, required=True)
    summary.add_argument("--reviewer-b", type=Path, required=True)
    summary.add_argument("--output", type=Path, default=ROOT / "output/error_review_summary.json")
    summary.add_argument("--confirm-independent-human-review", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(
            args.processed_dir, args.frozen_dir, args.private_dir, args.manifest, args.per_stratum,
        ), indent=2))
    else:
        print(json.dumps(summarize(
            args.private_dir, args.reviewer_a, args.reviewer_b, args.output,
            args.confirm_independent_human_review,
        ), indent=2))

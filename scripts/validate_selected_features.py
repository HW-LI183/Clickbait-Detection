"""Training-selected compact-feature comparison on already-used validation."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn

from evaluate_feature_ablations import (
    C_VALUES, THRESHOLDS, METRICS, SEED, build_matrices, exclusive_json,
    fitted_model, grouped_folds,
)
from evaluate_primary import macro_f1, metrics
from tfidf_preexperiment import MODELS, ROOT, load_training, read_jsonl, sha256


VARIANTS = ("C", "C_writing", "C_all_numeric")


def choose_setting(grid):
    best, value = None, -1.0
    for c in C_VALUES:
        for threshold in THRESHOLDS:
            scores = grid[c, threshold]
            if len(scores) != 4 or not np.isfinite(scores).all():
                raise ValueError("A complete four-fold training grid is required")
            mean = float(np.mean(scores))
            if mean > value:
                best, value = (c, threshold), mean
    return {"C": best[0], "threshold": best[1], "training_cv_mean_macro_f1": value}


def validation_ids(manifest, train_ids):
    held = sorted(key for key, row in manifest.items() if row["split"] == "validation")
    if not held:
        raise ValueError("Validation posts are required")
    train_groups = {manifest[key]["group_id"] for key in train_ids}
    if train_groups & {manifest[key]["group_id"] for key in held}:
        raise ValueError("A duplicate group crosses train and validation")
    return held


def markdown_report(result):
    lines = [
        "# Training-Selected Feature Validation", "",
        "Exploratory evaluation on the already-used validation split, not a new test.",
        "All regularization and threshold selection used four training-only group folds.",
        "", "| Variant | Model | Macro-F1 | Delta vs C | AP | AP delta | Clickbait precision | Recall |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        for name in MODELS:
            cell = result["models"][f"{variant}/{name}"]
            change = cell["changes_vs_C"]
            lines.append(
                f"| {variant} | {'LR' if name == MODELS[0] else 'SVM'} "
                f"| {cell['macro_f1']:.4f} | {change['macro_f1']:+.4f} "
                f"| {cell['average_precision']:.4f} | {change['average_precision']:+.4f} "
                f"| {cell['clickbait_precision']:.4f} | {cell['clickbait_recall']:.4f} |"
            )
    lines.extend([
        "", "The reference C was tuned using the same training grid as each addition.",
        "It is not necessarily the published C model, whose settings were chosen on validation.",
        "No frozen primary model, prediction, or test result was replaced.",
    ])
    return "\n".join(lines) + "\n"


def run(project_dir, private_dir, output_dir):
    if private_dir.exists() or output_dir.exists():
        raise FileExistsError("Feature-validation destinations must be fresh")
    processed = project_dir / "data/processed"
    ids, _, strings, groups, hashes = load_training(processed)
    primary = json.loads((project_dir / "output/primary_evaluation.json").read_text(encoding="utf-8"))
    if hashes != primary["inputs_sha256"]:
        raise ValueError("Inputs differ from the frozen primary corpus")
    manifest = read_jsonl(processed / "split_manifest.jsonl")
    held_ids = validation_ids(manifest, ids)
    records = read_jsonl(processed / "records.jsonl")
    records = {key: records[key] for key in ids + held_ids}
    train_records = {key: records[key] for key in ids}
    labels = strings == "clickbait"
    protocol = project_dir / "docs/protocols/review_followup_protocol.md"
    sources = (
        "validate_selected_features.py", "evaluate_feature_ablations.py",
        "engineer_features.py", "evaluate_primary.py", "tfidf_preexperiment.py",
    )
    provenance = {
        "inputs_sha256": hashes, "protocol_sha256": sha256(protocol),
        "source_sha256": {name: sha256(project_dir / "scripts" / name) for name in sources},
        "prior_nested_summary_sha256": sha256(project_dir / "output/exploratory_features/summary.json"),
        "seed": SEED, "model_seed": 20261121, "variants": VARIANTS,
        "C_values": C_VALUES, "thresholds": THRESHOLDS, "settings": primary["settings"],
        "environment": {
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "joblib": joblib.__version__, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
    }
    exclusive_json(private_dir / "manifest.json", provenance)
    grids = {
        f"{variant}/{name}": {(c, threshold): [] for c in C_VALUES for threshold in THRESHOLDS}
        for variant in VARIANTS for name in MODELS
    }
    assignments = []
    for fold, (fit, held) in enumerate(grouped_folds(labels, groups, 4, SEED)):
        fit_ids = [ids[i] for i in fit]
        fold_ids = [ids[i] for i in held]
        assignments.append({"fold": fold, "held_ids": fold_ids})
        matrices = build_matrices(train_records, fit_ids, fold_ids, primary["settings"])
        for variant in VARIANTS:
            xt, xv = matrices[variant]
            for name in MODELS:
                for c in C_VALUES:
                    model = fitted_model(name, c, xt, labels[fit])
                    scores = model.decision_function(xv)
                    for threshold in THRESHOLDS:
                        grids[f"{variant}/{name}"][c, threshold].append(
                            macro_f1(labels[held], scores >= threshold)
                        )
        del matrices
        print(f"Completed training selection fold {fold + 1}/4", flush=True)
    chosen = {key: choose_setting(grid) for key, grid in grids.items()}
    exclusive_json(private_dir / "fold_assignments.json", {"folds": assignments})
    exclusive_json(private_dir / "selection.json", {
        "chosen": chosen,
        "grids": {
            key: [{"C": c, "threshold": threshold, "fold_macro_f1": values}
                  for (c, threshold), values in grid.items()]
            for key, grid in grids.items()
        },
        "policy": "training-only choices saved before validation evaluation",
    })
    matrices = build_matrices(records, ids, held_ids, primary["settings"])
    held_labels = np.array([manifest[key]["truthClass"] == "clickbait" for key in held_ids])
    cells = {}
    for variant in VARIANTS:
        xt, xv = matrices[variant]
        for name in MODELS:
            key = f"{variant}/{name}"
            model = fitted_model(name, chosen[key]["C"], xt, labels)
            scores = model.decision_function(xv)
            cells[key] = {
                "selected": chosen[key], "dimensions": xt.shape[1],
                **metrics(held_labels, scores >= chosen[key]["threshold"], scores),
            }
    for variant in VARIANTS:
        for name in MODELS:
            cell, base = cells[f"{variant}/{name}"], cells[f"C/{name}"]
            cell["changes_vs_C"] = {metric: cell[metric] - base[metric] for metric in METRICS}
    result = {
        "scope": "already-used validation; exploratory matched-budget feature comparison",
        "training_rows": len(ids), "validation_rows": len(held_ids),
        "provenance": provenance, "models": cells,
        "selection_sha256": sha256(private_dir / "selection.json"),
        "primary_models_and_test_predictions_changed": False,
    }
    exclusive_json(output_dir / "summary.json", result)
    with (output_dir / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown_report(result))
    print(f"Saved feature-validation results to {output_dir}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    parser.add_argument("--private-dir", type=Path, default=ROOT / "data/reproductions/feature_validation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/feature_validation")
    args = parser.parse_args()
    run(args.project_dir, args.private_dir, args.output_dir)

"""Nested, group-aware, training-only feature ablations; never score test rows."""

import argparse
import hashlib
import json
import os
import platform
import sys
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from engineer_features import FEATURE_NAMES, extract_batch, fit_relation_vectorizer
from evaluate_primary import macro_f1, metrics
from tfidf_preexperiment import (
    CONDITIONS, FIELDS, MODELS, ROOT, combine_blocks, load_training,
    pilot_model, read_jsonl, sha256, vectorize_fold,
)


SEED = 20261204
C_VALUES = (0.1, 1.0, 10.0)
THRESHOLDS = (0.0, -0.25, 0.25, -0.5, 0.5)
METRICS = ("macro_f1", "average_precision", "clickbait_precision", "clickbait_recall", "clickbait_f1")
VARIANTS = {
    "A": ("A", (), False),
    "B": ("B", (), False),
    "C": ("C", (), False),
    "C_cosine": ("C", (11,), False),
    "C_overlap": ("C", (12, 13), False),
    "C_length": ("C", (14,), False),
    "C_relations": ("C", (11, 12, 13, 14), False),
    "C_writing": ("C", tuple(range(7)), False),
    "C_all_numeric": ("C", tuple(range(15)), False),
    "A_char": ("A", (), True),
    "B_char": ("B", (), True),
    "C_char": ("C", (), True),
}


def exclusive_json(path, value):
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def grouped_folds(labels, groups, count, seed):
    folds = []
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    for fit, held in splitter.split(np.zeros(len(labels)), labels, groups):
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("A duplicate group crossed a fold")
        if len(np.unique(labels[fit])) != 2 or len(np.unique(labels[held])) != 2:
            raise ValueError("Every fitting and held partition needs both classes")
        folds.append((fit, held))
    return folds


def numeric_values(records, ids, encoder):
    rows = []
    for start in range(0, len(ids), 256):
        batch, _ = extract_batch(records, ids[start:start + 256], encoder)
        rows.extend([[row[name] for name in FEATURE_NAMES] for row in batch])
    return np.asarray(rows, dtype=np.float64)


def numeric_block(fit, held, columns):
    indices = list(columns)
    scaler = StandardScaler().fit(fit[:, indices])
    scale = 1 / np.sqrt(len(indices))
    return (
        csr_matrix(scaler.transform(fit[:, indices]) * scale),
        csr_matrix(scaler.transform(held[:, indices]) * scale),
    )


def build_matrices(records, fit_ids, held_ids, settings):
    ids = fit_ids + held_ids
    texts = {field: [records[key][field] for key in ids] for field in FIELDS}
    vectors, _, _ = vectorize_fold(
        texts, np.arange(len(fit_ids)), np.arange(len(fit_ids), len(ids)),
        settings["limits"], tuple(settings["ngram"]),
    )
    base = {
        condition: combine_blocks(vectors, fields, settings["weights"])
        for condition, fields in CONDITIONS.items()
    }
    relation_encoder = fit_relation_vectorizer(records, fit_ids, settings)
    fit_numeric = numeric_values(records, fit_ids, relation_encoder)
    held_numeric = numeric_values(records, held_ids, relation_encoder)
    char_encoder = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), max_features=25000,
        min_df=2, sublinear_tf=True, norm="l2", dtype=np.float64,
    )
    fit_char = char_encoder.fit_transform([records[key]["post_text"] for key in fit_ids])
    held_char = char_encoder.transform([records[key]["post_text"] for key in held_ids])
    output = {}
    for name, (condition, columns, use_char) in VARIANTS.items():
        pair = base[condition]
        if columns:
            added = numeric_block(fit_numeric, held_numeric, columns)
            pair = tuple(hstack((pair[i], added[i]), format="csr") for i in (0, 1))
        if use_char:
            pair = (
                hstack((pair[0], fit_char * 0.5), format="csr"),
                hstack((pair[1], held_char * 0.5), format="csr"),
            )
        output[name] = pair
    return output


def fitted_model(name, c, matrix, labels):
    model = pilot_model(name).set_params(C=c, max_iter=20000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(matrix, labels)


def choose_setting(score_grid):
    best, best_mean = None, -1.0
    for c in C_VALUES:
        for threshold in THRESHOLDS:
            values = score_grid[(c, threshold)]
            if len(values) != 3 or not np.isfinite(values).all():
                raise ValueError("Incomplete or invalid inner scores")
            mean = float(np.mean(values))
            if mean > best_mean:
                best, best_mean = (c, threshold), mean
    return {"C": best[0], "threshold": best[1], "inner_mean_macro_f1": best_mean}


def evaluate_outer(records, ids, labels, groups, fit, held, settings, fold):
    fit_ids = [ids[i] for i in fit]
    held_ids = [ids[i] for i in held]
    grids = {
        (name, variant): {(c, threshold): [] for c in C_VALUES for threshold in THRESHOLDS}
        for name in MODELS for variant in VARIANTS
    }
    inner_assignments = []
    for inner_fold, (inner_fit, inner_held) in enumerate(
        grouped_folds(labels[fit], groups[fit], 3, SEED + 100 + fold)
    ):
        inner_fit_ids = [fit_ids[i] for i in inner_fit]
        inner_held_ids = [fit_ids[i] for i in inner_held]
        inner_assignments.append({"fold": inner_fold, "held_ids": inner_held_ids})
        matrices = build_matrices(records, inner_fit_ids, inner_held_ids, settings)
        for variant, (xt, xv) in matrices.items():
            for name in MODELS:
                for c in C_VALUES:
                    model = fitted_model(name, c, xt, labels[fit][inner_fit])
                    scores = model.decision_function(xv)
                    for threshold in THRESHOLDS:
                        grids[name, variant][c, threshold].append(
                            macro_f1(labels[fit][inner_held], scores >= threshold)
                        )
        del matrices
        print(f"Outer {fold + 1}/4: completed inner {inner_fold + 1}/3", flush=True)
    matrices = build_matrices(records, fit_ids, held_ids, settings)
    cells = {}
    for variant, (xt, xv) in matrices.items():
        for name in MODELS:
            chosen = choose_setting(grids[name, variant])
            model = fitted_model(name, chosen["C"], xt, labels[fit])
            scores = model.decision_function(xv)
            cells[f"{variant}/{name}"] = {
                "selected": chosen,
                "dimensions": xt.shape[1],
                **metrics(labels[held], scores >= chosen["threshold"], scores),
            }
    return {
        "fold": fold, "fit_rows": len(fit), "held_rows": len(held),
        "held_ids": held_ids, "inner_assignments": inner_assignments, "cells": cells,
    }


def summarize(folds):
    result = {}
    for variant, (condition, _, _) in VARIANTS.items():
        for name in MODELS:
            key = f"{variant}/{name}"
            cells = [fold["cells"][key] for fold in folds]
            reference = [fold["cells"][f"{condition}/{name}"] for fold in folds]
            values = {}
            for metric in METRICS:
                scores = [cell[metric] for cell in cells]
                deltas = [cell[metric] - base[metric] for cell, base in zip(cells, reference)]
                values[metric] = {
                    "folds": scores, "mean": float(np.mean(scores)),
                    "sample_sd": float(np.std(scores, ddof=1)),
                    "paired_deltas": deltas, "mean_delta": float(np.mean(deltas)),
                    "positive_folds": sum(delta > 0 for delta in deltas),
                }
            result[key] = {
                "reference": condition, "metrics": values,
                "selected": [cell["selected"] for cell in cells],
            }
    return result


def markdown_report(result):
    lines = [
        "# Training-Only Nested Feature Ablations", "",
        "Exploratory stability analysis conditional on the previously selected word representation.",
        "Four outer group folds; three inner group folds for regularization and threshold selection.",
        "No validation or test rows were fitted or scored. AP is averaged within folds, not pooled.",
        "", "| Variant | Model | Macro-F1 mean (SD) | Delta vs matching baseline | Positive folds | AP mean | AP delta |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, cell in result["summary"].items():
        variant, model = key.split("/")
        f1 = cell["metrics"]["macro_f1"]
        ap = cell["metrics"]["average_precision"]
        lines.append(
            f"| {variant} | {'LR' if model == MODELS[0] else 'SVM'} "
            f"| {f1['mean']:.4f} ({f1['sample_sd']:.4f}) "
            f"| {f1['mean_delta']:+.4f} | {f1['positive_folds']}/4 "
            f"| {ap['mean']:.4f} | {ap['mean_delta']:+.4f} |"
        )
    lines.extend([
        "", "Deltas use A for A_char, B for B_char, and C for all C additions.",
        "Fold changes are descriptive, not independent significance tests. Do not compare these",
        "training-fold scores directly with full-training-fitted validation or published test scores.",
        "The JSON retains precision, recall, positive-class F1, every fold score, and chosen settings.",
    ])
    return "\n".join(lines) + "\n"


def run(processed_dir, checkpoint_dir, output_dir, resume=False):
    if any((output_dir / name).exists() for name in ("summary.json", "summary.md")):
        raise FileExistsError("Published feature summary already exists; choose a fresh output directory")
    ids, _, label_strings, groups, hashes = load_training(processed_dir)
    primary = json.loads((ROOT / "output/primary_evaluation.json").read_text(encoding="utf-8"))
    if hashes != primary["inputs_sha256"]:
        raise ValueError("Frozen primary inputs differ")
    records = read_jsonl(processed_dir / "records.jsonl")
    # Discard non-training text before constructing any experimental features.
    records = {key: records[key] for key in ids}
    labels = label_strings == "clickbait"
    protocol = ROOT / "docs/protocols/continuation_protocol.md"
    archive = ROOT / "data/runtime/python-3.11.9-embed-amd64.zip"
    fingerprint = {
        "inputs_sha256": hashes, "script_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(protocol), "seed": SEED,
        "settings": primary["settings"], "variants": VARIANTS,
        "C_values": C_VALUES, "thresholds": THRESHOLDS,
        "environment": {
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "joblib": joblib.__version__, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "runtime_archive_sha256": sha256(archive) if archive.exists() else None,
        },
    }
    token = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    manifest_path = checkpoint_dir / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise FileExistsError("Checkpoints exist; explicitly use --resume")
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved["fingerprint_sha256"] != token:
            raise ValueError("Checkpoint input, code, protocol, grid, or runtime changed")
    else:
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise FileExistsError("Nonempty checkpoint directory has no manifest")
        exclusive_json(manifest_path, {"fingerprint_sha256": token, **fingerprint})
    started = perf_counter()
    folds = []
    for fold, (fit, held) in enumerate(grouped_folds(labels, groups, 4, SEED)):
        path = checkpoint_dir / f"fold_{fold}.json"
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            if value["fingerprint_sha256"] != token or value["held_ids"] != [ids[i] for i in held]:
                raise ValueError("Checkpoint fold changed")
        else:
            print(f"Starting outer fold {fold + 1}/4: {len(fit)} fit, {len(held)} held", flush=True)
            value = evaluate_outer(records, ids, labels, groups, fit, held, primary["settings"], fold)
            value["fingerprint_sha256"] = token
            exclusive_json(path, value)
        folds.append(value)
        print(f"Completed outer fold {fold + 1}/4; elapsed {perf_counter() - started:.1f}s", flush=True)
    result = {
        "scope": "training-only exploratory nested CV; word configuration previously selected",
        "training_rows": len(ids), "training_groups": len(set(groups)),
        "fingerprint_sha256": token, "provenance": fingerprint,
        "summary": summarize(folds),
        "folds": [
            {key: value for key, value in fold.items() if key not in ("held_ids", "inner_assignments")}
            for fold in folds
        ],
    }
    exclusive_json(output_dir / "summary.json", result)
    with (output_dir / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown_report(result))
    print(f"Saved complete feature results to {output_dir}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "data/reproductions/nested_features")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/exploratory_features")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.processed_dir, args.checkpoint_dir, args.output_dir, args.resume)

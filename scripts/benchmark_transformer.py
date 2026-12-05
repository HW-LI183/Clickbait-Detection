"""Run the preregistered secondary, length-matched DistilBERT benchmark."""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
import warnings
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(ROOT / ".python_deps"))
sys.path.insert(0, str(ROOT / "data/runtime/transformer_deps"))

import joblib
import huggingface_hub
import numpy as np
import scipy
import sklearn
import safetensors
import tokenizers
import torch
import transformers
from sklearn.exceptions import ConvergenceWarning
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluate_primary import C_VALUES, THRESHOLDS, macro_f1, metrics
from tfidf_preexperiment import (
    CONDITIONS, FIELDS, MODELS, combine_blocks, load_training, pilot_model,
    read_jsonl, sha256, vectorize_fold,
)


REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
SEEDS = (20261205, 20261206, 20261207)
EPOCHS = 2
MODEL_DIR = ROOT / "data/models/distilbert-base-uncased-12040acc"


def exclusive_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pack_fields(tokens, offsets, texts, cls_id, sep_id, condition):
    used = ("post_text",) if condition == "A" else FIELDS[:2] if condition == "B" else FIELDS
    sequence, visible, lengths = [cls_id], {}, {}
    for field in used:
        cap = 128 if field == "post_text" else 64 if field == "title" else 512 - len(sequence) - 1
        count = min(cap, len(tokens[field]))
        sequence.extend(tokens[field][:count])
        sequence.append(sep_id)
        visible[field] = texts[field][:offsets[field][count - 1][1]] if count else ""
        lengths[field] = {"original": len(tokens[field]), "visible": count}
    if len(sequence) > 512:
        raise ValueError("Packed input exceeds its fixed token limit")
    return sequence, visible, lengths


def encode_records(tokenizer, records, splits):
    ids = sorted(records)
    encodings = {name: {} for name in CONDITIONS}
    matched = {field: [] for field in FIELDS}
    lengths = {split: [] for split in ("train", "validation", "test")}
    for start in range(0, len(ids), 256):
        batch = ids[start:start + 256]
        tokenized = {
            field: tokenizer(
                [records[key][field] for key in batch], add_special_tokens=False,
                return_offsets_mapping=True, truncation=False, verbose=False,
            ) for field in FIELDS
        }
        for i, key in enumerate(batch):
            tokens = {field: tokenized[field]["input_ids"][i] for field in FIELDS}
            offsets = {field: tokenized[field]["offset_mapping"][i] for field in FIELDS}
            for condition in CONDITIONS:
                sequence, visible, sizes = pack_fields(
                    tokens, offsets, records[key], tokenizer.cls_token_id,
                    tokenizer.sep_token_id, condition,
                )
                encodings[condition][key] = sequence
                if condition == "C":
                    for field in FIELDS:
                        matched[field].append(visible[field])
                    lengths[splits[key]["split"]].append(sizes)
    audit = {}
    for split, rows in lengths.items():
        audit[split] = {}
        for field in FIELDS:
            original = [row[field]["original"] for row in rows]
            visible = [row[field]["visible"] for row in rows]
            audit[split][field] = {
                "n": len(rows), "truncated": sum(a > b for a, b in zip(original, visible)),
                "original_mean": statistics.mean(original),
                "visible_mean": statistics.mean(visible),
                "visible_median": statistics.median(visible),
                "visible_min": min(visible), "visible_max": max(visible),
                "total_token_retention": sum(visible) / sum(original),
            }
    return ids, encodings, matched, audit


def choose_threshold(y, scores):
    grid = [{"threshold": float(t), "macro_f1": float(macro_f1(y, scores >= t))}
            for t in THRESHOLDS]
    return max(grid, key=lambda row: row["macro_f1"]), grid


def make_loader(ids, encodings, labels, seed=None, training=False):
    items = [(encodings[key], int(labels[key])) for key in ids]

    def collate(batch):
        size = math.ceil(max(len(sequence) for sequence, _ in batch) / 8) * 8
        input_ids = torch.zeros((len(batch), size), dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        for i, (sequence, _) in enumerate(batch):
            input_ids[i, :len(sequence)] = torch.tensor(sequence)
            attention[i, :len(sequence)] = 1
        return {
            "input_ids": input_ids, "attention_mask": attention,
            "labels": torch.tensor([label for _, label in batch], dtype=torch.long),
        }

    generator = torch.Generator().manual_seed(seed or SEEDS[0])
    return DataLoader(
        items, batch_size=8 if training else 16, shuffle=training,
        generator=generator, collate_fn=collate, num_workers=0,
    )


def model_scores(model, loader):
    model.eval()
    scores = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**{key: value.cuda() for key, value in batch.items()}).logits
            scores.extend((logits[:, 1] - logits[:, 0]).float().cpu().tolist())
    result = np.asarray(scores)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite model scores")
    return result


def train_one(condition, seed, ids, encodings, labels, private_dir):
    destination = private_dir / f"{condition}-{seed}"
    selection_path = destination / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if sha256(destination / "best/model.safetensors") != selection["weights_sha256"]:
            raise ValueError("Completed checkpoint weights changed")
        if sha256(destination / "best/config.json") != selection["config_sha256"]:
            raise ValueError("Completed checkpoint configuration changed")
        print(f"Reusing completed {condition}/{seed}", flush=True)
        return selection
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True,
        num_labels=2, attn_implementation="sdpa",
    ).cuda()
    train_loader = make_loader(ids["train"], encodings, labels, seed, training=True)
    validation_loader = make_loader(ids["validation"], encodings, labels)
    y_validation = np.asarray([labels[key] for key in ids["validation"]], dtype=bool)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    updates = math.ceil(len(train_loader) / 2) * EPOCHS
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(updates * 0.06), num_training_steps=updates,
    )
    best, epochs = None, []
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for index, batch in enumerate(train_loader):
            count = len(batch["labels"])
            window_start = (index // 2) * 16
            denominator = min(16, len(ids["train"]) - window_start)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**{key: value.cuda() for key, value in batch.items()}).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss_sum += float(loss.detach()) * count
            (loss * count / denominator).backward()
            if (index + 1) % 2 == 0 or index + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (index + 1) % 400 == 0:
                print(
                    f"{condition}/{seed} epoch {epoch} batch {index + 1}/{len(train_loader)} "
                    f"elapsed {time.perf_counter() - started:.0f}s", flush=True,
                )
        scores = model_scores(model, validation_loader)
        chosen, grid = choose_threshold(y_validation, scores)
        entry = {
            "epoch": epoch, "mean_training_loss": loss_sum / len(ids["train"]),
            "validation_grid": grid,
            "validation": metrics(y_validation, scores >= chosen["threshold"], scores),
            **chosen,
        }
        epochs.append(entry)
        if best is None or chosen["macro_f1"] > best["macro_f1"]:
            best = dict(entry)
            destination.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(destination / "best", safe_serialization=True)
        print(
            f"Finished {condition}/{seed} epoch {epoch}: "
            f"validation Macro-F1={chosen['macro_f1']:.6f}; threshold={chosen['threshold']}",
            flush=True,
        )
    result = {
        "condition": condition, "seed": seed, "selected_epoch": best["epoch"],
        "threshold": best["threshold"], "validation": best["validation"],
        "epochs": epochs, "training_seconds": time.perf_counter() - started,
        "weights_sha256": sha256(destination / "best/model.safetensors"),
        "config_sha256": sha256(destination / "best/config.json"),
    }
    exclusive_json(selection_path, result)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def linear_controls(ids, all_ids, texts, labels, private_dir):
    selection_path = private_dir / "linear_selection.json"
    bundle_path = private_dir / "linear_models.joblib"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if sha256(bundle_path) != selection["bundle_sha256"]:
            raise ValueError("Length-matched linear checkpoint changed")
        return selection, joblib.load(bundle_path)
    index = {key: i for i, key in enumerate(all_ids)}
    vectors, encoders, _ = vectorize_fold(
        texts, [index[key] for key in ids["train"]],
        [index[key] for key in ids["validation"]], (5000, 5000, 15000), (1, 2),
    )
    y_train = np.asarray([labels[key] for key in ids["train"]], dtype=bool)
    y_validation = np.asarray([labels[key] for key in ids["validation"]], dtype=bool)
    selected, models = {}, {}
    for condition, fields in CONDITIONS.items():
        train, validation = combine_blocks(vectors, fields, (1, 1, 1))
        for name in MODELS:
            best, grid = None, []
            for c in C_VALUES:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model = pilot_model(name).set_params(C=c, max_iter=20000).fit(train, y_train)
                scores = model.decision_function(validation)
                chosen, thresholds = choose_threshold(y_validation, scores)
                grid.append({"C": c, "thresholds": thresholds})
                if best is None or chosen["macro_f1"] > best["macro_f1"]:
                    best = {"C": c, **chosen}
                    models[f"{condition}/{name}"] = model
            selected[f"{condition}/{name}"] = {"selected": best, "grid": grid}
    bundle = {"encoders": encoders, "models": models}
    joblib.dump(bundle, bundle_path, compress=3)
    result = {"models": selected, "bundle_sha256": sha256(bundle_path)}
    exclusive_json(selection_path, result)
    print("Selected all six length-matched linear controls using validation only.", flush=True)
    return result, bundle


def verify_frozen():
    primary = json.loads((ROOT / "output/primary_evaluation.json").read_text())
    load_training(ROOT / "data/processed")
    actual = {name: sha256(ROOT / "data/processed" / name) for name in primary["inputs_sha256"]}
    if actual != primary["inputs_sha256"]:
        raise ValueError("Processed inputs differ from primary freeze")
    freeze_dir = ROOT / "output/frozen_primary"
    freeze = json.loads((freeze_dir / "freeze_manifest.json").read_text())
    result = {}
    for name, entry in freeze["artifacts"].items():
        content = (freeze_dir / name).read_bytes()
        raw = hashlib.sha256(content).hexdigest()
        canonical = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() if name.endswith(
            (".json", ".jsonl")
        ) else raw
        if entry["sha256"] not in (raw, canonical):
            raise ValueError(f"Frozen artifact changed: {name}")
        result[name] = raw
    return actual, result


def bootstrap_contrasts(y, groups, predictions, repetitions=2000):
    _, indices = np.unique(groups, return_inverse=True)
    n_groups = max(indices) + 1
    counts = np.asarray([
        [np.bincount(4 * indices + 2 * y + p, minlength=4 * n_groups).reshape(n_groups, 4)
         for p in seed] for seed in predictions
    ])
    rng, samples = np.random.default_rng(SEEDS[0]), []
    for _ in range(repetitions):
        draw = rng.integers(n_groups, size=n_groups)
        tn, fp, fn, tp = counts[:, :, draw].sum(axis=2).transpose(2, 0, 1)
        errors = fp + fn
        negative = np.divide(2 * tn, 2 * tn + errors, out=np.zeros_like(tn, dtype=float),
                             where=2 * tn + errors != 0)
        positive = np.divide(2 * tp, 2 * tp + errors, out=np.zeros_like(tp, dtype=float),
                             where=2 * tp + errors != 0)
        macro = (negative + positive) / 2
        samples.append((macro[:, 2:3] - macro[:, :2]).mean(axis=0))
    bounds = np.percentile(samples, [2.5, 97.5], axis=0).T
    deltas = np.asarray([
        [macro_f1(y, seed[2]) - macro_f1(y, seed[i]) for i in (0, 1)]
        for seed in predictions
    ])
    return {
        f"C-{name}": {
            "mean_delta": float(deltas[:, i].mean()), "ci95": bounds[i].tolist(),
            "per_seed": deltas[:, i].tolist(),
            "positive_seeds": int((deltas[:, i] > 0).sum()),
        } for i, name in enumerate(("A", "B"))
    }


def markdown_report(result):
    lines = [
        "# Secondary Length-Matched Transformer Benchmark", "",
        "Same original group split; validation and test have been inspected previously.",
        "All choices were locked before this secondary test scoring.",
        "", "## Transformer Test Results", "",
        "| Input | Macro-F1 mean | Seed SD | AP mean | Precision mean | Recall mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in CONDITIONS:
        values = result["transformer_aggregate"][name]
        lines.append(
            f"| {name} | {values['macro_f1']['mean']:.4f} | "
            f"{values['macro_f1']['sd']:.4f} | {values['average_precision']['mean']:.4f} | "
            f"{values['clickbait_precision']['mean']:.4f} | "
            f"{values['clickbait_recall']['mean']:.4f} |"
        )
    lines.extend([
        "", "## Length-Matched Linear Test Controls", "",
        "| Input | LR Macro-F1 | SVM Macro-F1 | LR AP | SVM AP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name in CONDITIONS:
        lr, svm = [result["linear"][f"{name}/{model}"] for model in MODELS]
        lines.append(
            f"| {name} | {lr['macro_f1']:.4f} | {svm['macro_f1']:.4f} | "
            f"{lr['average_precision']:.4f} | {svm['average_precision']:.4f} |"
        )
    lines.extend(["", "## Mean-Seed Group Bootstrap Contrasts", ""])
    for name, cell in result["contrasts"].items():
        lines.append(
            f"- {name}: delta {cell['mean_delta']:.4f}, "
            f"95% group-bootstrap interval [{cell['ci95'][0]:.4f}, {cell['ci95'][1]:.4f}]; "
            f"positive in {cell['positive_seeds']} of {len(SEEDS)} seeds."
        )
    lines.extend([
        "", "The Transformer reads at most 512 subwords, not the full 1,000-word body.",
        "Matched linear controls receive exactly the same token-offset-trimmed field text.",
        "The original full-length primary models are not length-matched controls.",
        "Three seeds describe optimization variability, not independent data replication.",
        "No best seed, new primary winner, or independent confirmation is claimed.",
        "The complete JSON retains every run, selected settings, confusion matrices,",
        "length coverage, environment, and source/selection hashes.",
    ])
    return "\n".join(lines) + "\n"


def run(private_dir, output_dir, resume=False):
    if output_dir.exists():
        raise FileExistsError("Public benchmark results already exist")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The fixed protocol requires CUDA with BF16 support")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    input_hashes, frozen_hashes = verify_frozen()
    records = read_jsonl(ROOT / "data/processed/records.jsonl")
    splits = read_jsonl(ROOT / "data/processed/split_manifest.jsonl")
    if set(records) != set(splits):
        raise ValueError("Record and split IDs differ")
    ids = {name: sorted(key for key in records if splits[key]["split"] == name)
           for name in ("train", "validation", "test")}
    groups = {name: {splits[key]["group_id"] for key in subset} for name, subset in ids.items()}
    if any(groups[a] & groups[b] for a, b in (("train", "validation"), ("train", "test"),
                                            ("validation", "test"))):
        raise ValueError("Duplicate groups cross the frozen split")
    environment = {
        "python": sys.version, "executable": sys.executable,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "joblib": joblib.__version__, "cuda": torch.version.cuda,
        "huggingface_hub": huggingface_hub.__version__,
        "tokenizers": tokenizers.__version__, "safetensors": safetensors.__version__,
        "gpu": torch.cuda.get_device_name(0), "deterministic": True,
    }
    manifest = {
        "input_sha256": input_hashes, "frozen_artifact_sha256": frozen_hashes,
        "revision": REVISION, "seeds": list(SEEDS), "epochs": EPOCHS,
        "protocol_sha256": sha256(ROOT / "docs/protocols/transformer_benchmark_protocol.md"),
        "script_sha256": sha256(Path(__file__)),
        "dependency_sha256": {name: sha256(ROOT / "scripts" / name) for name in (
            "evaluate_primary.py", "tfidf_preexperiment.py",
        )},
        "model_files_sha256": {path.name: sha256(path) for path in sorted(MODEL_DIR.iterdir())
                               if path.is_file()},
        "environment": environment,
    }
    manifest_path = private_dir / "manifest.json"
    if manifest_path.exists():
        if not resume or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Resume needs the identical manifest and explicit --resume")
    else:
        if private_dir.exists() and any(private_dir.iterdir()):
            raise FileExistsError("Nonempty run directory has no manifest")
        exclusive_json(manifest_path, manifest)
    print(f"Benchmark manifest frozen: {fingerprint(manifest)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    all_ids, encoded, matched, length_audit = encode_records(tokenizer, records, splits)
    length_path = private_dir / "length_audit.json"
    if length_path.exists():
        if json.loads(length_path.read_text()) != length_audit:
            raise ValueError("Token-length audit changed")
    else:
        exclusive_json(length_path, length_audit)
    labels = {key: splits[key]["truthClass"] == "clickbait" for key in records}
    linear_selection, linear_bundle = linear_controls(ids, all_ids, matched, labels, private_dir)
    selected = {}
    for condition in CONDITIONS:
        for seed in SEEDS:
            selected[f"{condition}/{seed}"] = train_one(
                condition, seed, ids, encoded[condition], labels, private_dir,
            )
    lock = {"manifest_fingerprint": fingerprint(manifest), "transformer": selected,
            "linear": linear_selection}
    lock_path = private_dir / "selection_lock.json"
    if lock_path.exists():
        if json.loads(lock_path.read_text()) != lock:
            raise ValueError("Selection lock changed")
    else:
        exclusive_json(lock_path, lock)
    print("All selections locked. Starting secondary test evaluation.", flush=True)
    y_test = np.asarray([labels[key] for key in ids["test"]], dtype=bool)
    test_groups = [splits[key]["group_id"] for key in ids["test"]]
    predictions, transformer_results, private_predictions = {}, {}, {}
    for condition in CONDITIONS:
        loader = make_loader(ids["test"], encoded[condition], labels)
        for seed in SEEDS:
            name = f"{condition}/{seed}"
            model = AutoModelForSequenceClassification.from_pretrained(
                private_dir / f"{condition}-{seed}/best", local_files_only=True,
                use_safetensors=True, attn_implementation="sdpa",
            ).cuda()
            scores = model_scores(model, loader)
            predicted = scores >= selected[name]["threshold"]
            transformer_results[name] = metrics(y_test, predicted, scores)
            predictions[condition, seed] = predicted
            private_predictions[name] = {
                "scores": scores.tolist(), "predictions": predicted.astype(int).tolist(),
            }
            del model
            torch.cuda.empty_cache()
    index = {key: i for i, key in enumerate(all_ids)}
    blocks = {}
    for field, encoder in linear_bundle["encoders"].items():
        matrix = encoder.transform([matched[field][index[key]] for key in ids["test"]])
        blocks[field] = (matrix, matrix[:0])
    linear_results = {}
    for condition, fields in CONDITIONS.items():
        matrix, _ = combine_blocks(blocks, fields, (1, 1, 1))
        for name in MODELS:
            key = f"{condition}/{name}"
            scores = linear_bundle["models"][key].decision_function(matrix)
            threshold = linear_selection["models"][key]["selected"]["threshold"]
            predicted = scores >= threshold
            linear_results[key] = metrics(y_test, predicted, scores)
            private_predictions[key] = {
                "scores": scores.tolist(), "predictions": predicted.astype(int).tolist(),
            }
    private_prediction_path = private_dir / "secondary_test_predictions.json"
    evidence = {"ids": ids["test"], "predictions": private_predictions}
    if private_prediction_path.exists():
        if json.loads(private_prediction_path.read_text()) != evidence:
            raise ValueError("Secondary test predictions changed")
    else:
        exclusive_json(private_prediction_path, evidence)
    aggregate = {}
    for condition in CONDITIONS:
        aggregate[condition] = {
            metric: {
                "mean": statistics.mean(transformer_results[f"{condition}/{seed}"][metric]
                                        for seed in SEEDS),
                "sd": statistics.stdev(transformer_results[f"{condition}/{seed}"][metric]
                                       for seed in SEEDS),
            } for metric in (
                "macro_f1", "average_precision", "clickbait_precision", "clickbait_recall",
                "clickbait_f1",
            )
        }
    if verify_frozen()[1] != frozen_hashes:
        raise ValueError("Primary evidence changed during the benchmark")
    result = {
        "scope": "secondary benchmark on the already-inspected original group split",
        "split_sizes": {name: len(subset) for name, subset in ids.items()},
        "transformer": transformer_results, "transformer_aggregate": aggregate,
        "linear": linear_results, "length_audit": length_audit,
        "contrasts": bootstrap_contrasts(
            y_test, test_groups, [[predictions[condition, seed] for condition in CONDITIONS]
                                  for seed in SEEDS],
        ),
        "selected": lock,
        "provenance": {
            "manifest": manifest, "selection_lock_sha256": sha256(lock_path),
            "secondary_predictions_sha256": sha256(private_prediction_path),
            "frozen_primary_unchanged": True,
        },
    }
    exclusive_json(output_dir / "summary.json", result)
    with (output_dir / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown_report(result))
    print("Secondary Transformer benchmark completed.", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, default=ROOT / "data/reproductions/transformer")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/transformer_benchmark")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.private_dir, args.output_dir, args.resume)

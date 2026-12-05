"""Seal completed evidence and build report tables/figures without model fitting."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import statistics
import sys


MODELS = ("logistic_regression", "linear_svm")
NAMES = dict(zip(MODELS, ("LR", "SVM")))
COLORS = ("#007C83", "#C05A30", "#76539A")
VARIANTS = {
    "C": "Word baseline", "C_cosine": "Body cosine",
    "C_overlap": "Lexical overlaps", "C_length": "Length ratio",
    "C_relations": "Four body relations", "C_writing": "Seven writing cues",
    "C_all_numeric": "All 15 numeric features", "C_char": "Teaser char 3-5 grams",
}
FILES = {
    "primary": "output/primary_evaluation.json",
    "errors": "output/frozen_primary/error_analysis_summary.json",
    "sensitivity": "output/report_validation_sensitivities.json",
    "features": "output/exploratory_features/summary.json",
    "validation": "output/feature_validation/summary.json",
    "review": "output/error_adjudication/summary.json",
    "holdout": "output/official_holdout/summary.json",
    "neural": "output/transformer_benchmark/summary.json",
    "timing": "output/report_assets/inference_time.json",
    "swap": "output/matched_body_validation.json",
    "swap_large": "output/matched_body_topic_only_validation.json",
    "swap_reviewed": "output/matched_body_reviewed_validation.json",
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def matching_hash(path, expected):
    raw = path.read_bytes()
    return expected in {
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
    }


def check_metrics(cell):
    (tn, fp), (fn, tp) = cell["confusion_matrix"]
    negative = 2 * tn / (2 * tn + fp + fn)
    positive = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0
    if abs(cell["macro_f1"] - (negative + positive) / 2) > 1e-12:
        raise ValueError("Macro-F1 disagrees with confusion matrix")
    return tn + fp + fn + tp


def validate_results(data):
    checks = []
    for key, field in (("primary", "models"), ("holdout", "models"),
                       ("validation", "models"), ("neural", "linear"),
                       ("neural", "transformer")):
        for cell in data[key][field].values():
            count = check_metrics(cell)
            expected = 17450 if key == "holdout" else 2894
            if count != expected:
                raise ValueError(f"Unexpected evaluation sample in {key}")
        checks.append(f"{key}/{field}: confusion matrices and Macro-F1 reconciled")
    features = data["features"]
    for key, entry in features["summary"].items():
        for metric, values in entry["metrics"].items():
            folds = [fold["cells"][key][metric] for fold in features["folds"]]
            if abs(statistics.mean(folds) - values["mean"]) > 1e-12:
                raise ValueError(f"Fold mean mismatch: {key}/{metric}")
            if abs(statistics.stdev(folds) - values["sample_sd"]) > 1e-12:
                raise ValueError(f"Fold SD mismatch: {key}/{metric}")
    checks.append("Nested feature means and sample SD independently recomputed")
    neural = data["neural"]
    for name, entry in neural["transformer_aggregate"].items():
        for metric, values in entry.items():
            scores = [v[metric] for key, v in neural["transformer"].items()
                      if key.startswith(name + "/")]
            if abs(statistics.mean(scores) - values["mean"]) > 1e-12:
                raise ValueError("Transformer mean mismatch")
            if abs(statistics.stdev(scores) - values["sd"]) > 1e-12:
                raise ValueError("Transformer sample SD mismatch")
    for model in MODELS:
        for contrast in ("B-A", "C-A"):
            entry = data["errors"]["transitions"][f"{contrast}/{model}"]
            new, old = (data["errors"]["models"][f"{c}/{model}"]["correct"]
                        for c in contrast.split("-"))
            if new - old != entry["corrected"] - entry["introduced"]:
                raise ValueError("Error transition counts do not reconcile")
    review = data["review"]["overall"]
    if sum(review["labels"]["counts"].values()) != review["n"]:
        raise ValueError("Review label totals differ")
    if review["labels"]["matches_original"] + review["labels"]["differs_original"] \
            != review["labels"]["determinate"]:
        raise ValueError("Determinate review denominator differs")
    for cell in review["categories"].values():
        if cell["positive"] + cell["negative"] + cell["uncertain"] != review["n"]:
            raise ValueError("Review flag denominator differs")
    checks.append("Seed aggregates, error transitions, and review denominators reconciled")
    return checks


def table_text(title, headers, rows, caption):
    lines = [f"# {title}", "", "| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        values = [f"{x:.4f}" if isinstance(x, float) else str(x) for x in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines + ["", caption, ""])


def contrast_rows(data):
    rows = []
    for contrast, cell in data["primary"]["primary_contrasts"].items():
        rows.append(["Original test", "LR", contrast, cell["delta"], *cell["ci95"]])
    for model in MODELS:
        for contrast, cell in data["holdout"]["contrasts"][model].items():
            rows.append(["Official holdout", NAMES[model], contrast,
                         cell["delta"], *cell["ci95"]])
    for contrast, cell in data["neural"]["contrasts"].items():
        rows.append(["Secondary test", "DistilBERT mean", contrast,
                     cell["mean_delta"], *cell["ci95"]])
    return rows


def tables(data):
    result = {}
    def put(name, title, headers, rows, caption, source):
        result[name] = dict(title=title, headers=headers, rows=rows,
                            caption=caption, sources=[FILES[x] for x in source])

    headers = ["Input", "Model", "Macro-F1", "AP", "Precision", "Recall", "FP", "FN"]
    for name, key, label, caption in (
        ("T01_primary", "primary", "Frozen Primary Test",
         "Primary evidence: 2,894 posts, 698 clickbait. C reads up to 1,000 body words."),
        ("T02_official_holdout", "holdout", "Additional Official Holdout",
         "Frozen inference on 17,450 de-overlapped posts. Same benchmark and period, not temporal or cross-source transfer."),
    ):
        rows = []
        for condition in "ABC":
            for model in MODELS:
                v = data[key]["models"][f"{condition}/{model}"]
                rows.append([condition, NAMES[model], v["macro_f1"], v["average_precision"],
                             v["clickbait_precision"], v["clickbait_recall"],
                             v["confusion_matrix"][0][1], v["confusion_matrix"][1][0]])
        put(name, label, headers, rows, caption, [key])
    rows = []
    for condition in "ABC":
        for model in MODELS:
            v = data["neural"]["linear"][f"{condition}/{model}"]
            rows.append([condition, NAMES[model], v["macro_f1"], "n/a", v["average_precision"]])
        v = data["neural"]["transformer_aggregate"][condition]
        rows.append([condition, "DistilBERT (3 seeds)", v["macro_f1"]["mean"],
                     v["macro_f1"]["sd"], v["average_precision"]["mean"]])
    put("T03_length_matched", "Length-Matched Secondary Test",
        ["Input", "Model", "Macro-F1", "Seed SD", "AP"], rows,
        "Same 2,894 test posts previously inspected. All models see identical field strings "
        "under the 512-subword policy. SD is seed variability, not a confidence interval. "
        "No seven-cue writing block is included in these linear controls.", ["neural"])
    put("T04_contrasts", "Article Gains and Uncertainty",
        ["Evaluation", "Model", "Contrast", "Difference", "95% lower", "95% upper"],
        contrast_rows(data),
        "Absolute Macro-F1 differences, not relative percentages. All intervals resample "
        "duplicate groups, conditional on fitted models. DistilBERT contrasts average three "
        "fixed seeds. Different samples and length budgets must not be pooled. Only LR "
        "primary intervals are available in the primary result.", ["primary", "holdout", "neural"])
    rows = []
    for key, cell in sorted(data["features"]["summary"].items()):
        f1, ap = (cell["metrics"][metric] for metric in ("macro_f1", "average_precision"))
        variant, model = key.split("/")
        rows.append([variant, NAMES[model], f1["mean"], f1["sample_sd"],
                     100*f1["mean_delta"], f1["positive_folds"], ap["mean"],
                     100*ap["mean_delta"]])
    put("T05_nested_features", "Training-Only Feature Comparisons",
        ["Variant", "Model", "Mean F1", "Fold SD", "F1 gain (points)",
         "Positive folds / 4", "Mean AP", "AP gain (points)"], rows,
        "13,506 training posts; four outer / three inner group folds. Changes use each "
        "variant's own A/B/C baseline. Word configuration was selected earlier on full "
        "training data. Fold SD and four-fold agreement are not independent replication "
        "or confidence intervals.", ["features"])
    rows = []
    for variant, label in (("C", "Word baseline"), ("C_writing", "Seven writing cues"),
                           ("C_all_numeric", "All 15 numeric features")):
        for model in MODELS:
            v = data["validation"]["models"][f"{variant}/{model}"]
            rows.append([label, NAMES[model], v["macro_f1"], v["average_precision"],
                         v["clickbait_precision"], v["clickbait_recall"],
                         v["confusion_matrix"][0][1], v["confusion_matrix"][1][0]])
    put("T06_feature_validation", "Feature Validation and Error Trade-Off",
        ["Features", "Model", "Macro-F1", "AP", "Precision", "Recall", "FP", "FN"],
        rows, "Exploratory results on the already-used 2,894-post validation set. "
        "Parameters and thresholds selected within training folds. Seven cues improve "
        "F1/AP but increase false alarms while reducing misses.", ["validation"])
    rows = []
    for model in MODELS:
        for label, v in (("Original C", data["sensitivity"]["caps"]["1000"][model]),
                         ("C plus four relations", data["sensitivity"]["augmented"][model])):
            rows.append([label, NAMES[model], v["macro_f1"], v["average_precision"]])
    put("T07_early_relations", "Earlier Fixed-Settings Relationship Check",
        ["Features", "Model", "Macro-F1", "AP"], rows,
        "Exploratory validation; original classifier settings and thresholds reused. "
        "F1 rises but AP falls for both classifiers. Unlike the later nested experiment, "
        "each variant was not separately tuned. Preserve this negative AP result.", ["sensitivity"])
    rows = []
    for model in MODELS:
        for contrast in ("B-A", "C-A"):
            v = data["errors"]["transitions"][f"{contrast}/{model}"]
            rows.append([NAMES[model], contrast, v["corrected"], v["introduced"],
                         v["corrected"]-v["introduced"]])
    put("T08_error_transitions", "Frozen Test Error Changes",
        ["Model", "Change", "Corrected", "Introduced", "Net fewer errors"], rows,
        "Same 2,894 frozen test posts. C-A adds both headline and body. "
        "FP/FN counts for every input are in T01. Counts do not establish a semantic mechanism.",
        ["errors"])
    rows = [[key.replace("_", " "), v["positive"], v["negative"], v["uncertain"]]
            for key, v in data["review"]["overall"]["categories"].items()]
    put("T09_human_diagnostics", "Final Human Diagnostic Review",
        ["Issue", "Flagged", "Not flagged", "Uncertain"], rows,
        "Selected balanced diagnostic sample: 80 posts, 20 per error-transition stratum. "
        "Categories overlap. Counts are not corpus-wide prevalence estimates.", ["review"])
    labels = data["review"]["overall"]["labels"]
    agreement = data["review"]["first_round_agreement"]["proposed_label"]
    put("T10_human_labels", "Human Review Labels and Agreement",
        ["Measure", "Value", "Denominator / meaning"],
        [["Initial agreement", agreement["agreement"], "80 independent paired judgments"],
         ["Initial Cohen kappa", agreement["cohen_kappa"], "Chance-adjusted first-round agreement"],
         ["Final matches corpus", labels["matches_original"], "76 determinate cases"],
         ["Final differs from corpus", labels["differs_original"], "76 determinate cases"],
         ["Final uncertain", labels["uncertain"], "80 reviewed posts"]],
        "Disagreements identify annotation-review candidates, not proven corpus errors. "
        "No original label, prediction or primary metric was changed.", ["review"])
    rows = [[int(cap), NAMES[model], v[model]["macro_f1"], v[model]["average_precision"]]
            for cap, v in data["sensitivity"]["caps"].items() for model in MODELS]
    put("T11_body_length", "Body Length Sensitivity",
        ["Body cap (words)", "Model", "Macro-F1", "AP"], rows,
        "Exploratory validation, separately fitted vocabularies. Gains taper after 1,000 "
        "words in this pipeline; this does not establish a universal optimal cap.", ["sensitivity"])
    rows = []
    for group, cell in data["sensitivity"]["annotation_subgroups"].items():
        for model in MODELS:
            rows.append([group, cell["n"], cell["clickbait"], cell["clickbait"]/cell["n"],
                         NAMES[model], cell[model]["macro_f1"]])
    put("T12_rating_disagreement", "Rating Disagreement Subgroups",
        ["Validation group", "Posts", "Clickbait", "Clickbait prevalence", "Model", "Macro-F1"],
        rows, "Rating halves split at 0.5. Groups differ in clickbait prevalence, so "
        "the score gap cannot be attributed solely to disagreement. Primary test quartile "
        "groups use a different definition and are retained in the archived error summary.",
        ["sensitivity", "errors"])
    rows = []
    for key, label in (("swap_large", "Lexical/length matching"),
                       ("swap", "Same-host matching")):
        for model in MODELS:
            v = data[key]["models"][model]
            rows.append([label, data[key]["matched_rows"], NAMES[model],
                         v["matched_correct_C"]["macro_f1"], v["matched_swapped_C"]["macro_f1"],
                         v["correct_minus_swapped"], str(v["paired_ci95"])])
    for key, cell in data["swap_reviewed"].items():
        for model in MODELS:
            v = cell["models"][model]
            rows.append([f"Reviewed topic subset: {key}", cell["specific_rows"], NAMES[model],
                         v["macro_f1"]["C"], v["macro_f1"]["swapped"],
                         v["gap"], "Not estimated"])
    put("T13_historical_swaps", "Historical Body Replacement Checks",
        ["Matching", "Posts", "Model", "Correct body", "Swapped body", "Difference", "95% pair CI"],
        rows, "Historical exploratory validation only; no new swaps performed. "
        "Same-host reviewed topic subset has only 14 posts with no aggregate difference. "
        "The broader score drop is not proof of semantic matching. Reviewed topic fit "
        "was AI-assisted, without independent adjudication.", ["swap", "swap_large", "swap_reviewed"])
    rows = [[condition, NAMES[model],
             data["timing"]["models"][f"{condition}/{model}"]["end_to_end_ms"]["median"],
             data["timing"]["models"][f"{condition}/{model}"]["median_ms_per_sample"]]
            for condition in "ABC" for model in MODELS]
    put("T14_inference_cost", "Frozen Classical Inference Cost",
        ["Input", "Model", "Median batch ms", "Median ms / post"], rows,
        "Historical machine-specific benchmark: 2 warmups, 10 repeats, 2,894-post batch. "
        "Includes TF-IDF and inference, excludes loading, network retrieval and extraction. "
        "No matched Transformer latency was measured.", ["timing"])
    return result


def make_figures(data, out):
    sys.path.insert(0, str(out.parents[2] / "data/runtime/report_deps"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "svg.hashsalt": "clickbait-final-20261205",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    captions = {}
    def finish(fig, name, title, caption):
        fig.suptitle(title, x=0.02, ha="left", fontsize=15, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, .93))
        fig.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
        fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        captions[name] = {"title": title, "caption": caption}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, key, title in zip(axes, ("primary", "holdout"),
                              ("Original test (n=2,894)", "Official holdout (n=17,450)")):
        for index, model in enumerate(MODELS):
            y = [data[key]["models"][f"{c}/{model}"]["macro_f1"] for c in "ABC"]
            ax.plot(range(3), y, marker=("o", "s")[index], color=COLORS[index],
                    label=NAMES[model], linewidth=1.8)
            for x, value in enumerate(y):
                ax.annotate(f"{value:.3f}", (x, value), xytext=(0, 8 if index else -15),
                            textcoords="offset points", ha="center", fontsize=9)
        ax.set(xticks=range(3), xticklabels=("A: teaser", "B: + headline", "C: + body"),
               title=title, ylim=(.705, .793))
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Macro-F1")
    finish(fig, "F01_classical_replication", "Article gains repeat in the classical pipeline",
           "C ranks above A and B for both models on both samples. The additional official "
           "archive covers the same December 2016-April 2017 period. This is not temporal "
           "or cross-source transfer. Both C conditions use at most 1,000 body words.")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for index, model in enumerate(MODELS):
        y = [data["neural"]["linear"][f"{c}/{model}"]["macro_f1"] for c in "ABC"]
        ax.plot(np.arange(3)+(index-1)*.12, y, "os"[index], color=COLORS[index],
                label=f"Matched {NAMES[model]}", markersize=7)
    means = [data["neural"]["transformer_aggregate"][c]["macro_f1"]["mean"] for c in "ABC"]
    sd = [data["neural"]["transformer_aggregate"][c]["macro_f1"]["sd"] for c in "ABC"]
    ax.errorbar(np.arange(3)+.12, means, yerr=sd, fmt="D", capsize=4, color=COLORS[2],
                label="DistilBERT mean +/- seed SD")
    for i, condition in enumerate("ABC"):
        scores = [v["macro_f1"] for key, v in data["neural"]["transformer"].items()
                  if key.startswith(condition + "/")]
        ax.scatter(np.linspace(i+.08, i+.16, 3), scores, s=20, color=COLORS[2], alpha=.5)
    ax.set(xticks=range(3), xticklabels=("A: teaser", "B: + headline", "C: + body"),
           ylabel="Test Macro-F1", ylim=(.71, .83), xlim=(-.4, 2.45))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    finish(fig, "F02_length_matched_models", "DistilBERT scores above length-matched word controls",
           "Secondary evaluation on the original, previously inspected test split. Linear "
           "models read exactly the same field strings as DistilBERT under the 512-subword "
           "policy. Small points are three seeds; whiskers are sample SD, not confidence "
           "intervals. Body text is further truncated in 58.2% of test posts.")

    rows = contrast_rows(data)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (sample, model, contrast, delta, low, high) in enumerate(rows):
        color = COLORS[2] if sample == "Secondary test" else COLORS[0] if sample == "Original test" else COLORS[1]
        ax.errorbar(delta*100, i, xerr=[[100*(delta-low)], [100*(high-delta)]],
                    fmt="o", color=color, capsize=4)
        ax.text(6.6, i, f"{delta*100:+.2f} [{low*100:+.2f}, {high*100:+.2f}]",
                va="center", fontsize=9)
    ax.set(yticks=range(len(rows)), yticklabels=[f"{r[0]} | {r[1]} | {r[2]}" for r in rows],
           xlabel="Absolute Macro-F1 gain (points; 1 point = 0.01)", xlim=(-1, 10.4))
    ax.invert_yaxis()
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    ax.set_xticks(range(-1, 7))
    ax.grid(axis="x", alpha=.15)
    finish(fig, "F03_article_gain_intervals", "Classical gains are clearer than the neural article increment",
           "Points show C-A/C-B; whiskers show 95% duplicate-group bootstrap intervals. "
           "Original LR uses 2,894 test posts; official LR/SVM use 17,450 additional posts. "
           "DistilBERT averages three fixed seeds on the original secondary test, with a "
           "shorter input budget. Rows are separate estimates, not pooled evidence.")

    variants = list(VARIANTS)[1:]
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    for j, model in enumerate(MODELS):
        for i, variant in enumerate(variants):
            v = data["features"]["summary"][f"{variant}/{model}"]["metrics"]["macro_f1"]
            y = i+(j-.5)*.24
            ax.scatter([x*100 for x in v["paired_deltas"]], [y]*4,
                       color=COLORS[j], s=22, alpha=.35)
            ax.scatter(v["mean_delta"]*100, y, color=COLORS[j], s=70,
                       marker=("D", "s")[j], label=NAMES[model] if i == 0 else None)
    ax.set(yticks=range(len(variants)), yticklabels=[VARIANTS[x] for x in variants],
           xlabel="Paired Macro-F1 gain over C (points)", xlim=(-.5, 4.4))
    ax.invert_yaxis()
    ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
    ax.grid(axis="x", alpha=.15)
    ax.legend(frameon=False, loc="lower right")
    finish(fig, "F04_feature_gains", "Seven writing cues are the strongest compact addition",
           "Training-only nested group evaluation: four outer, three inner folds. Large "
           "markers are mean paired gains; small points show the four outer-fold changes, "
           "not confidence intervals. Results are conditional on the historically selected "
           "word representation. See T05 for AP and every A/B/C character comparison.")

    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.3))
    variants = ("C", "C_writing", "C_all_numeric")
    for ax, metric, title in zip(axes, ("macro_f1", "average_precision"), ("Macro-F1", "Average precision")):
        for i, model in enumerate(MODELS):
            values = [data["validation"]["models"][f"{v}/{model}"][metric] for v in variants]
            ax.plot(range(3), values, marker=("o", "s")[i], color=COLORS[i], label=NAMES[model])
        ax.set(xticks=range(3), xticklabels=("Word C", "+ 7 writing", "+ all 15"), title=title)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    finish(fig, "F05_feature_validation", "More numeric features do not improve on seven writing cues",
           "Already-used validation split (n=2,894); parameters selected in training folds. "
           "Both Macro-F1 and AP improve with writing cues. All 15 add no further gain. "
           "For LR, writing cues reduce misses from 283 to 244 but increase false alarms "
           "from 182 to 214. These are exploratory results, not new primary test scores.")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), gridspec_kw={"width_ratios": [1, 1.25]})
    labels, correct, wrong = [], [], []
    for model in MODELS:
        for contrast in ("B-A", "C-A"):
            v = data["errors"]["transitions"][f"{contrast}/{model}"]
            labels.append(f"{NAMES[model]} {contrast}")
            correct.append(v["corrected"])
            wrong.append(v["introduced"])
    x = np.arange(4)
    axes[0].bar(x-.18, correct, width=.36, color=COLORS[0], label="Corrected")
    axes[0].bar(x+.18, wrong, width=.36, color=COLORS[1], label="Introduced")
    for i, (a, b) in enumerate(zip(correct, wrong)):
        axes[0].text(i-.18, a+3, str(a), ha="center", fontsize=9)
        axes[0].text(i+.18, b+3, str(b), ha="center", fontsize=9)
    axes[0].set(xticks=x, xticklabels=labels, ylim=(0, 200), ylabel="Test posts",
                title="Frozen predictions (n=2,894)")
    axes[0].legend(frameon=False)
    categories = data["review"]["overall"]["categories"]
    keys = ("extraction_noise", "vague_or_ironic_teaser", "other_issue",
            "charged_wording", "possible_truncation", "label_ambiguous")
    values = [categories[k]["positive"] for k in keys]
    axes[1].barh(range(6), values, color=COLORS[2], height=.65)
    axes[1].set(yticks=range(6), yticklabels=[k.replace("_", " ").capitalize() for k in keys],
                xlim=(0, 80), xlabel="Flagged posts out of 80", title="Selected human diagnostic sample")
    axes[1].invert_yaxis()
    for i, value in enumerate(values):
        axes[1].text(value+1, i, str(value), va="center")
    finish(fig, "F06_errors_and_review", "Article context fixes errors but does not remove data-quality concerns",
           "Left: corrected and introduced errors in frozen test predictions; C-A adds "
           "headline and body. Right: final human-adjudicated flags in 80 deliberately "
           "selected cases. Categories overlap and are not population rates. Final labels "
           "match the corpus in 46 cases, differ in 30, and remain uncertain in four; "
           "no original label or primary result was changed.")

    fig, ax = plt.subplots(figsize=(8.7, 4.4))
    caps = sorted(int(x) for x in data["sensitivity"]["caps"])
    for i, model in enumerate(MODELS):
        values = [data["sensitivity"]["caps"][str(k)][model]["macro_f1"] for k in caps]
        ax.plot(caps, values, marker=("o", "s")[i], color=COLORS[i], label=NAMES[model])
    ax.set(xticks=caps, xlabel="Maximum body words", ylabel="Validation Macro-F1", ylim=(.73, .79))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    finish(fig, "F07_body_length", "Body-length gains taper after 1,000 words",
           "Exploratory validation on the same 2,894 posts, with vocabularies fitted on "
           "training rows for each body cap. The 1,000-word condition reproduces primary C "
           "validation. This supports the chosen cap in this pipeline, not a universal optimum.")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for i, condition in enumerate("AC"):
        values = [data["errors"]["annotator_disagreement"]["groups"][key][f"{condition}_logistic_macro_f1"]
                  for key in ("low", "high")]
        axes[0].plot(range(2), values, marker=("o", "s")[i], color=COLORS[i], label=f"LR {condition}")
    axes[0].set(xticks=range(2), xticklabels=("Low (n=736)", "High (n=728)"),
                title="Test: rating-SD quartile groups", ylabel="Macro-F1", ylim=(.59, .92))
    for i, model in enumerate(MODELS):
        values = [data["sensitivity"]["annotation_subgroups"][key][model]["macro_f1"]
                  for key in ("split_3_to_2", "agreement_4_or_5")]
        axes[1].plot(range(2), values, marker=("o", "s")[i], color=COLORS[i], label=NAMES[model])
    axes[1].set(xticks=range(2), xticklabels=("3 vs 2 (n=801)", "4/5 agree (n=2,093)"),
                title="Validation: agreement on rating half")
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.2)
    finish(fig, "F08_rating_disagreement", "Models score lower on posts with divided human ratings",
           "Panels use different samples and disagreement definitions. Left uses primary "
           "test rating-standard-deviation quartiles with ties retained. Right uses "
           "validation rating halves at 0.5; clickbait prevalence is 41.1% versus 17.7%. "
           "Descriptive subgroup gaps do not isolate a causal effect of disagreement.")
    return captions


def evidence_files(root):
    paths = [p for p in (root / "output").rglob("*") if p.is_file()
             and p.relative_to(root / "output").parts[0] not in {"experiment_archive", "final_report"}]
    paths += list((root / "scripts").glob("*.py"))
    paths += list((root / "docs").rglob("*.md"))
    paths += list(root.glob("requirements*.txt"))
    paths += [root / "plan.md", root / "README.md"]
    return sorted(set(paths))


def private_files(root):
    directories = [
        "data/processed", "data/error_review", "data/reproductions/nested_features",
        "data/reproductions/feature_validation", "data/reproductions/official_holdout",
        "data/reproductions/transformer", "data/external/webis17-official-test",
        "data/models/distilbert-base-uncased-12040acc",
    ]
    paths = []
    for name in directories:
        directory = root / name
        if not directory.is_dir():
            raise FileNotFoundError(f"Private evidence directory missing: {name}")
        paths.extend(p for p in directory.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    return sorted(set(paths))


def verify(root, archive, check_live=False, check_private=False):
    seal = load(archive / "seal.json")
    manifest = load(archive / "manifest.json")
    if digest(archive / "manifest.json") != seal["manifest_sha256"]:
        raise ValueError("Archive manifest no longer matches its seal")
    count = 0
    for rel, value in manifest["snapshot"].items():
        if digest(archive / "snapshot" / rel) != value["sha256"]:
            raise ValueError(f"Snapshot changed: {rel}")
        if check_live and digest(root / rel) != value["sha256"]:
            raise ValueError(f"Live source differs from sealed snapshot: {rel}")
        count += 1
    for rel, value in manifest["report_assets"].items():
        if digest(root / rel) != value["sha256"]:
            raise ValueError(f"Report asset changed: {rel}")
        count += 1
    if check_private:
        for rel, value in manifest["private_inventory"].items():
            if digest(root / rel) != value["sha256"]:
                raise ValueError(f"Private evidence changed: {rel}")
            count += 1
    return {"verified_files": count, "live_sources_checked": check_live,
            "private_evidence_checked": check_private,
            "manifest_sha256": seal["manifest_sha256"]}


def build(root, archive, report):
    if archive.exists() or report.exists():
        raise FileExistsError("Sealed archive/report already exists; choose fresh destinations")
    data = {key: load(root / rel) for key, rel in FILES.items()}
    checks = validate_results(data)
    freeze = load(root / "output/frozen_primary/freeze_manifest.json")
    for name, cell in freeze["artifacts"].items():
        if not matching_hash(root / "output/frozen_primary" / name, cell["sha256"]):
            raise ValueError(f"Original frozen evidence changed: {name}")
    for name, expected in data["primary"]["inputs_sha256"].items():
        if digest(root / "data/processed" / name) != expected:
            raise ValueError(f"Original processed data changed: {name}")
    for key, script, protocol in (
        ("features", "evaluate_feature_ablations.py", "continuation_protocol.md"),
        ("validation", "validate_selected_features.py", "review_followup_protocol.md"),
        ("review", "summarize_adjudication.py", "adjudication_protocol.md"),
        ("holdout", "evaluate_official_holdout.py", "official_holdout_protocol.md"),
        ("neural", "benchmark_transformer.py", "transformer_benchmark_protocol.md"),
    ):
        provenance = data[key]["provenance"]
        provenance = provenance.get("manifest", provenance)
        script_hash = provenance.get("script_sha256") or provenance["source_sha256"][script]
        for path, expected in ((root / "scripts" / script, script_hash),
                               (root / "docs/protocols" / protocol, provenance["protocol_sha256"])):
            if not matching_hash(path, expected):
                raise ValueError(f"Producer/protocol changed since experiment: {path}")
    checks.append("Primary freeze/input hashes and five later producer/protocol fingerprints verified")
    archive.mkdir(parents=True)
    report.mkdir(parents=True)
    (report / "tables").mkdir()
    (report / "figures").mkdir()
    result_tables = tables(data)
    for name, table in result_tables.items():
        (report / "tables" / f"{name}.md").write_text(
            table_text(table["title"], table["headers"], table["rows"], table["caption"]),
            encoding="utf-8", newline="\n")
    write_json(report / "table_data.json", result_tables)
    captions = make_figures(data, report / "figures")
    write_json(report / "figure_captions.json", captions)
    lines = [
        "# Final Report Results", "",
        "Sealed on December 5, 2026 (Asia/Shanghai). No fitting, threshold selection, "
        "relabeling or new test scoring is performed by this report build.", "",
        "## Main Findings", "",
        "1. The classical primary C>A>B ordering repeats in the additional official "
        "same-period holdout; all four additional C-A/C-B intervals are above zero.",
        "2. DistilBERT scores above matched word-TF-IDF controls, but C-A/C-B intervals "
        "include zero and mean AP does not exceed A.",
        "3. Seven writing cues are the strongest compact exploratory addition. They "
        "improve validation F1/AP with fewer misses but more false alarms.",
        "4. Error transitions show corrections and introduced errors; human review "
        "documents selected-sample extraction and label-interpretation concerns.", "",
        "## Recommended Figures", "",
        "| Figure | Placement | Main message |", "| --- | --- | --- |",
    ]
    placement = {
        "F01": "Main: primary result and replication", "F02": "Main: secondary model benchmark",
        "F03": "Main: uncertainty summary", "F04": "Main or appendix: feature comparison",
        "F05": "Main: compact feature validation", "F06": "Main: error analysis",
        "F07": "Appendix: body-length sensitivity", "F08": "Appendix: rating disagreement",
    }
    for name, cell in captions.items():
        lines.append(f"| [{name}](figures/{name}.svg) | {placement[name[:3]]} | {cell['title']} |")
    lines += ["", "SVG figures are vector graphics; PNG copies use 220 dpi. "
              "Use the following full captions when inserting figures.", ""]
    for name, cell in captions.items():
        lines.extend([f"### {name}", "", cell["caption"], ""])
    lines += ["## Tables", "", "All values are extracted from saved JSON, not transcribed "
              "from rounded prose. `table_data.json` preserves numeric precision and source paths.", ""]
    for name, table in result_tables.items():
        lines.append(f"- [{name}: {table['title']}](tables/{name}.md)")
    lines += ["", "## Evidence Boundaries", "",
              "- Primary test, reused validation, training-only folds, same-period holdout, "
              "secondary neural test and selected human review are different evidence sources.",
              "- Do not combine their scores into one winner ranking or pool their intervals.",
              "- The initial relation-feature AP decline and the later writing-feature "
              "false-alarm trade-off must remain visible.",
              "- T13 preserves historical body swaps as appendix evidence with weak "
              "mechanism identification. No new swaps were run.",
              "- True newer/source transfer, a separate title-relation ablation, optional "
              "metadata model evaluation and independent test confirmation of new numeric "
              "features remain unperformed.",
              "- Historical latency is machine-specific and has no matched neural latency.",
              "", "## Archive", "",
              "See [experiment evaluation and inventory](../../docs/results/experiment_archive.md). "
              "The sibling `output/experiment_archive/20261205` contains exact public-source "
              "snapshots, a file-hash manifest and its seal. Private evidence is listed by "
              "hash only and remains under ignored `data/`.", ""]
    (report / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    write_json(report / "build_checks.json", {"checks": checks, "new_training": False,
                                             "new_test_scoring": False})
    environment = {
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("matplotlib", "numpy", "pillow", "contourpy", "cycler", "fonttools",
                      "kiwisolver", "packaging", "pyparsing", "python-dateutil", "tzdata")},
    }
    write_json(report / "environment.json", environment)
    source_paths = evidence_files(root)
    snapshots = {}
    for source in source_paths:
        relative = source.relative_to(root).as_posix()
        target = archive / "snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        snapshots[relative] = {"sha256": digest(source), "bytes": source.stat().st_size}
        if digest(target) != snapshots[relative]["sha256"]:
            raise ValueError(f"Snapshot copy differs: {relative}")
    private = {p.relative_to(root).as_posix(): {"sha256": digest(p), "bytes": p.stat().st_size}
               for p in private_files(root)}
    assets = {p.relative_to(root).as_posix(): {"sha256": digest(p), "bytes": p.stat().st_size}
              for p in sorted(report.rglob("*")) if p.is_file()}
    manifest = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "Point-in-time exact-byte public snapshot. Never overwrite; future runs "
                  "use new directories. Private content is inventoried, not copied publicly.",
        "new_model_training": False, "snapshot": snapshots, "report_assets": assets,
        "private_inventory": private,
    }
    write_json(archive / "manifest.json", manifest)
    write_json(archive / "seal.json", {"manifest_sha256": digest(archive / "manifest.json")})
    print(json.dumps(verify(root, archive, check_live=True, check_private=True), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--archive-dir", default="output/experiment_archive/20261205")
    parser.add_argument("--report-dir", default="output/final_report")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--check-live", action="store_true")
    parser.add_argument("--check-private", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    archive = root / args.archive_dir
    if args.verify:
        print(json.dumps(verify(root, archive, args.check_live, args.check_private), indent=2))
    else:
        build(root, archive, root / args.report_dir)


if __name__ == "__main__":
    main()

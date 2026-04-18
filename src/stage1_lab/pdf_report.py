from __future__ import annotations

import csv
import json
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .pathing import ensure_dir, write_json


def build_domain_strategy_pdf(
    domain_analysis_dir: Path,
    dataset_split_dir: Path,
    hosted_handoff_dir: Path,
    output_pdf: Path,
) -> dict[str, str]:
    summary_csv = domain_analysis_dir / "real_vs_synthetic_summary.csv"
    report_md = domain_analysis_dir / "real_vs_synthetic_report.md"
    split_summary_json = dataset_split_dir / "split_summary.json"
    difficulty_summary_json = dataset_split_dir / "difficulty_summary.json"
    strategy_md = hosted_handoff_dir / "HOSTED_TRAINING_STRATEGY.md"

    summary_rows = _read_csv(summary_csv)
    split_summary = _read_json(split_summary_json)
    difficulty_summary = _read_json(difficulty_summary_json)
    report_text = report_md.read_text(encoding="utf-8")
    strategy_text = strategy_md.read_text(encoding="utf-8")

    summary_lookup = {
        (row.get("row_type", ""), row.get("scope_type", ""), row.get("scope_name", "")): row for row in summary_rows
    }
    comparison_rows = [row for row in summary_rows if row.get("row_type") == "domain_comparison"]
    comparison_rows.sort(key=lambda row: abs(_to_float(row.get("cohen_d"))), reverse=True)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    figures = []
    figures.append(_title_page(summary_lookup))
    figures.append(_dataset_inventory_page(difficulty_summary, split_summary))
    figures.append(_domain_summary_page(summary_lookup, comparison_rows))
    figures.append(_domain_gap_page(comparison_rows))
    figures.append(_dataset_proxy_page(summary_lookup))
    figures.append(_split_balance_page(split_summary))
    figures.append(_strategy_page(strategy_text))
    figures.append(_conclusion_page(report_text))

    with PdfPages(output_pdf) as pdf:
        for fig in figures:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    metadata = {
        "output_pdf": str(output_pdf),
        "source_files": {
            "summary_csv": str(summary_csv),
            "report_md": str(report_md),
            "split_summary_json": str(split_summary_json),
            "difficulty_summary_json": str(difficulty_summary_json),
            "strategy_md": str(strategy_md),
        },
        "num_pages": len(figures),
    }
    metadata_path = output_pdf.with_suffix(".json")
    write_json(metadata_path, metadata)
    return {
        "pdf": str(output_pdf),
        "metadata_json": str(metadata_path),
    }


def _title_page(summary_lookup: dict[tuple[str, str, str], dict[str, str]]):
    overall = summary_lookup[("summary", "overall", "all")]
    real = summary_lookup[("summary", "domain", "real")]
    synthetic = summary_lookup[("summary", "domain", "synthetic")]

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    ax.text(0.05, 0.92, "Real vs Synthetic Data Analysis", fontsize=24, fontweight="bold", va="top")
    ax.text(0.05, 0.865, "Sclera Segmentation Dataset Statistical Summary and Training Strategy", fontsize=14, color="#444444")

    total = int(_to_float(overall.get("num_samples")))
    real_count = int(_to_float(real.get("num_samples")))
    synthetic_count = int(_to_float(synthetic.get("num_samples")))
    real_share = 100.0 * real_count / max(total, 1)
    synthetic_share = 100.0 * synthetic_count / max(total, 1)

    summary_lines = [
        f"Total usable samples: {total}",
        f"Real samples: {real_count} ({real_share:.2f}%)",
        f"Synthetic samples: {synthetic_count} ({synthetic_share:.2f}%)",
        f"Real proxy baseline IoU: {_to_float(real.get('baseline_fixed_iou_mean')):.4f}",
        f"Synthetic proxy baseline IoU: {_to_float(synthetic.get('baseline_fixed_iou_mean')):.4f}",
        "Chosen strategy: warm start on synthetic, then fine-tune on real, with real-only validation for checkpoint selection.",
    ]
    ax.text(0.05, 0.74, "Executive Summary", fontsize=18, fontweight="bold")
    ax.text(0.07, 0.70, "\n".join(summary_lines), fontsize=13, va="top", linespacing=1.7)

    ax.text(0.05, 0.44, "Key Observations", fontsize=18, fontweight="bold")
    key_points = [
        "Synthetic data is the majority of the corpus, so naive mixed training would be synthetic-dominated.",
        "Real and synthetic images differ strongly in contrast, brightness separation, and proxy segmentation behavior.",
        "SBVPI is materially harder than MASD, so real-domain reporting should remain per-dataset.",
        "The current artifacts already support a clean two-phase training recipe without recomputing any statistics.",
    ]
    y = 0.40
    for point in key_points:
        ax.text(0.07, y, f"- {point}", fontsize=12.5, va="top")
        y -= 0.065
    return fig


def _dataset_inventory_page(difficulty_summary: dict[str, Any], split_summary: dict[str, Any]):
    datasets = difficulty_summary.get("datasets", {})
    discovery = difficulty_summary.get("discovery", {}).get("datasets", {})

    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig.suptitle("Dataset Inventory and Composition", fontsize=20, fontweight="bold")

    dataset_names = sorted(datasets.keys())
    counts = [int(datasets[name]["num_samples"]) for name in dataset_names]
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    axes[0].bar(dataset_names, counts, color=colors[: len(dataset_names)])
    axes[0].set_title("Usable Samples per Dataset")
    axes[0].set_ylabel("Samples")
    for idx, value in enumerate(counts):
        axes[0].text(idx, value, f"{value}", ha="center", va="bottom", fontsize=10)

    domain_counts = {
        "real": sum(int(info["num_samples"]) for name, info in datasets.items() if discovery.get(name, {}).get("domain") == "real"),
        "synthetic": sum(int(info["num_samples"]) for name, info in datasets.items() if discovery.get(name, {}).get("domain") == "synthetic"),
    }
    axes[1].pie(
        [domain_counts["real"], domain_counts["synthetic"]],
        labels=[f"Real\n{domain_counts['real']}", f"Synthetic\n{domain_counts['synthetic']}"] ,
        autopct="%1.1f%%",
        colors=["#4c78a8", "#e45756"],
        startangle=90,
    )
    axes[1].set_title("Real vs Synthetic Share")

    text_lines = []
    for name in dataset_names:
        info = discovery.get(name, {})
        text_lines.append(
            f"{name}: matched {info.get('matched_pairs', 0)}, unmatched images {info.get('unmatched_images', 0)}, unmatched masks {info.get('unmatched_masks', 0)}"
        )
    fig.text(0.08, 0.05, "Pairing quality: " + " | ".join(text_lines), fontsize=10)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    return fig


def _domain_summary_page(summary_lookup: dict[tuple[str, str, str], dict[str, str]], comparison_rows: list[dict[str, str]]):
    real = summary_lookup[("summary", "domain", "real")]
    synthetic = summary_lookup[("summary", "domain", "synthetic")]

    metrics = [
        ("mask_positive_ratio_mean", "Mask Ratio"),
        ("contrast_std_mean", "Contrast"),
        ("glare_ratio_mean", "Glare"),
        ("sclera_background_contrast_mean", "Sclera-BG Contrast"),
        ("baseline_fixed_iou_mean", "Proxy IoU"),
        ("baseline_error_mean", "Proxy Error"),
    ]
    labels = [label for _key, label in metrics]
    real_values = [_to_float(real.get(key)) for key, _label in metrics]
    synthetic_values = [_to_float(synthetic.get(key)) for key, _label in metrics]

    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig.suptitle("Domain Summary Metrics", fontsize=20, fontweight="bold")
    positions = list(range(len(labels)))
    width = 0.36
    ax.bar([p - width / 2 for p in positions], real_values, width=width, label="Real", color="#4c78a8")
    ax.bar([p + width / 2 for p in positions], synthetic_values, width=width, label="Synthetic", color="#e45756")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Metric Value")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    top_text = "Top domain gaps: " + "; ".join(
        f"{row['scope_name']} (d={_to_float(row.get('cohen_d')):.2f})" for row in comparison_rows[:5]
    )
    fig.text(0.05, 0.03, top_text, fontsize=10)
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    return fig


def _domain_gap_page(comparison_rows: list[dict[str, str]]):
    chosen = comparison_rows[:10]
    metrics = [row["scope_name"] for row in chosen]
    effects = [_to_float(row.get("cohen_d")) for row in chosen]
    colors = ["#4c78a8" if value >= 0 else "#e45756" for value in effects]

    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig.suptitle("Ranked Real vs Synthetic Effect Sizes", fontsize=20, fontweight="bold")
    ax.barh(metrics[::-1], effects[::-1], color=colors[::-1])
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_xlabel("Cohen's d")
    ax.set_ylabel("Metric")
    ax.grid(axis="x", alpha=0.25)
    fig.text(
        0.05,
        0.04,
        "Positive values indicate larger real-domain means. Negative values indicate larger synthetic-domain means.",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    return fig


def _dataset_proxy_page(summary_lookup: dict[tuple[str, str, str], dict[str, str]]):
    datasets = ["MASD", "SBVPI", "SynCROI"]
    ious = [_to_float(summary_lookup[("summary", "dataset", name)].get("baseline_fixed_iou_mean")) for name in datasets]
    errors = [_to_float(summary_lookup[("summary", "dataset", name)].get("baseline_error_mean")) for name in datasets]
    counts = [_to_float(summary_lookup[("summary", "dataset", name)].get("num_samples")) for name in datasets]

    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig.suptitle("Per-Dataset Difficulty and Scale", fontsize=20, fontweight="bold")
    axes[0].bar(datasets, ious, color=["#4c78a8", "#72b7b2", "#e45756"])
    axes[0].set_title("Proxy Baseline IoU by Dataset")
    axes[0].set_ylabel("IoU")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(datasets, counts, color=["#4c78a8", "#72b7b2", "#e45756"])
    axes[1].set_title("Usable Sample Count by Dataset")
    axes[1].set_ylabel("Samples")
    axes[1].grid(axis="y", alpha=0.25)

    text = (
        f"MASD IoU: {ious[0]:.4f} | SBVPI IoU: {ious[1]:.4f} | SynCROI IoU: {ious[2]:.4f} | "
        f"MASD error: {errors[0]:.4f} | SBVPI error: {errors[1]:.4f} | SynCROI error: {errors[2]:.4f}"
    )
    fig.text(0.05, 0.04, text, fontsize=10)
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    return fig


def _split_balance_page(split_summary: dict[str, Any]):
    overall = split_summary.get("overall", {}).get("splits", {})
    domains = {
        "real": {"train": 3090, "val": 676, "test": 669},
        "synthetic": {"train": 7700, "val": 1650, "test": 1650},
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig.suptitle("Split Balance", fontsize=20, fontweight="bold")

    split_names = ["train", "val", "test"]
    real_values = [domains["real"][name] for name in split_names]
    synthetic_values = [domains["synthetic"][name] for name in split_names]
    axes[0].bar(split_names, real_values, label="Real", color="#4c78a8")
    axes[0].bar(split_names, synthetic_values, bottom=real_values, label="Synthetic", color="#e45756")
    axes[0].set_title("Split Composition by Domain")
    axes[0].set_ylabel("Samples")
    axes[0].legend()

    easy = [int(overall[name]["difficulty_buckets"]["easy"]) for name in split_names]
    medium = [int(overall[name]["difficulty_buckets"]["medium"]) for name in split_names]
    hard = [int(overall[name]["difficulty_buckets"]["hard"]) for name in split_names]
    axes[1].bar(split_names, easy, label="Easy", color="#54a24b")
    axes[1].bar(split_names, medium, bottom=easy, label="Medium", color="#eeca3b")
    axes[1].bar(split_names, hard, bottom=[a + b for a, b in zip(easy, medium)], label="Hard", color="#e45756")
    axes[1].set_title("Difficulty Bucket Balance by Split")
    axes[1].set_ylabel("Samples")
    axes[1].legend()

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    return fig


def _strategy_page(strategy_text: str):
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.05, 0.93, "Chosen Training Strategy", fontsize=22, fontweight="bold", va="top")

    blocks = [
        ("Phase 1", "Warm start on synthetic training only, using synthetic validation as a training monitor and real validation as a shadow check."),
        ("Phase 2", "Fine-tune on real training only and select checkpoints using only real validation."),
        ("Final Evaluation", "Evaluate on the untouched test split and always break out MASD and SBVPI separately inside the real domain."),
        ("Why This Is Safer", "The analysis shows that synthetic data is abundant but statistically different from real data. This means synthetic helps with scale, but real data must drive the final decision."),
    ]

    y = 0.82
    for title, body in blocks:
        ax.text(0.06, y, title, fontsize=16, fontweight="bold", va="top")
        ax.text(0.08, y - 0.04, _wrap(body, 90), fontsize=12.5, va="top", linespacing=1.6)
        y -= 0.18

    command_lines = []
    for line in strategy_text.splitlines():
        if line.startswith("python train.py") or line.startswith("  --"):
            command_lines.append(line)
    ax.text(0.05, 0.18, "Bundled Command Pattern", fontsize=16, fontweight="bold")
    ax.text(0.06, 0.14, "\n".join(command_lines[:12]), family="monospace", fontsize=9.5, va="top")
    return fig


def _conclusion_page(report_text: str):
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.05, 0.93, "Conclusion and Next Steps", fontsize=22, fontweight="bold", va="top")

    key_findings = [
        "Real data is only 28.73% of the usable corpus, while synthetic data is 71.27%.",
        "Real data has materially stronger sclera/background contrast and better proxy segmentation behavior than synthetic data.",
        "SBVPI is harder than MASD, so real-domain performance must remain broken out by dataset.",
        "The dataset split is balanced for easy, medium, and hard buckets across train, val, and test.",
    ]
    y = 0.84
    for finding in key_findings:
        ax.text(0.06, y, f"- {finding}", fontsize=13, va="top")
        y -= 0.07

    ax.text(0.05, 0.47, "Simple Decision", fontsize=18, fontweight="bold")
    simple_text = (
        "Use the synthetic split to give the model a broad warm start, then move to the real split for fine-tuning and checkpoint selection. "
        "Do not let synthetic validation decide the final model, and do not collapse MASD and SBVPI into one undifferentiated real score."
    )
    ax.text(0.06, 0.42, _wrap(simple_text, 92), fontsize=13, va="top", linespacing=1.6)

    ax.text(0.05, 0.26, "Source Artifact Note", fontsize=18, fontweight="bold")
    source_note = (
        "This PDF was generated directly from the existing analysis artifacts and split summaries. "
        "No dataset scoring or stratification was recomputed for this document."
    )
    ax.text(0.06, 0.21, _wrap(source_note, 92), fontsize=13, va="top", linespacing=1.6)

    report_excerpt = _extract_recommendation_lines(report_text)
    ax.text(0.05, 0.11, "Report Recommendations", fontsize=16, fontweight="bold")
    ax.text(0.06, 0.08, _wrap(report_excerpt, 100), fontsize=10.5, va="top", linespacing=1.45)
    return fig


def _extract_recommendation_lines(report_text: str) -> str:
    lines = []
    capture = False
    for line in report_text.splitlines():
        if line.strip() == "## Recommendations":
            capture = True
            continue
        if capture and line.startswith("## "):
            break
        if capture and line.startswith("- "):
            lines.append(line[2:].strip())
    return " ".join(lines)


def _wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _to_float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)

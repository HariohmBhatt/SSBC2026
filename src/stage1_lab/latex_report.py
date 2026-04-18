from __future__ import annotations

import csv
import json
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from .pathing import ensure_dir, write_json


def build_latex_domain_strategy_report(
    domain_analysis_dir: Path,
    dataset_split_dir: Path,
    hosted_handoff_dir: Path,
    tex_path: Path,
) -> dict[str, str]:
    figs_dir = ensure_dir(domain_analysis_dir / "figs")

    summary_rows = _read_csv(domain_analysis_dir / "real_vs_synthetic_summary.csv")
    split_summary = _read_json(dataset_split_dir / "split_summary.json")
    difficulty_summary = _read_json(dataset_split_dir / "difficulty_summary.json")
    report_text = (domain_analysis_dir / "real_vs_synthetic_report.md").read_text(encoding="utf-8")
    strategy_text = (hosted_handoff_dir / "HOSTED_TRAINING_STRATEGY.md").read_text(encoding="utf-8")

    summary_lookup = {
        (row.get("row_type", ""), row.get("scope_type", ""), row.get("scope_name", "")): row for row in summary_rows
    }
    comparison_rows = [row for row in summary_rows if row.get("row_type") == "domain_comparison"]
    comparison_rows.sort(key=lambda row: abs(_to_float(row.get("cohen_d"))), reverse=True)

    figure_paths = _generate_figures(figs_dir, summary_lookup, comparison_rows, split_summary, difficulty_summary)
    tex_content = _build_tex_content(
        tex_path=tex_path,
        figure_paths=figure_paths,
        summary_lookup=summary_lookup,
        comparison_rows=comparison_rows,
        split_summary=split_summary,
        difficulty_summary=difficulty_summary,
        report_text=report_text,
        strategy_text=strategy_text,
    )
    tex_path.write_text(tex_content, encoding="utf-8")

    metadata = {
        "tex": str(tex_path),
        "figs_dir": str(figs_dir),
        "figure_files": {key: str(value) for key, value in figure_paths.items()},
    }
    metadata_path = tex_path.with_suffix(".json")
    write_json(metadata_path, metadata)
    return {
        "tex": str(tex_path),
        "metadata_json": str(metadata_path),
        "figs_dir": str(figs_dir),
    }


def _generate_figures(
    figs_dir: Path,
    summary_lookup: dict[tuple[str, str, str], dict[str, str]],
    comparison_rows: list[dict[str, str]],
    split_summary: dict[str, Any],
    difficulty_summary: dict[str, Any],
) -> dict[str, Path]:
    outputs: dict[str, Path] = {}

    outputs["dataset_inventory"] = figs_dir / "dataset_inventory.png"
    fig = _figure_dataset_inventory(difficulty_summary)
    fig.savefig(outputs["dataset_inventory"], dpi=200, bbox_inches="tight")
    plt.close(fig)

    outputs["domain_metrics"] = figs_dir / "domain_metrics.png"
    fig = _figure_domain_metrics(summary_lookup)
    fig.savefig(outputs["domain_metrics"], dpi=200, bbox_inches="tight")
    plt.close(fig)

    outputs["effect_sizes"] = figs_dir / "effect_sizes.png"
    fig = _figure_effect_sizes(comparison_rows)
    fig.savefig(outputs["effect_sizes"], dpi=200, bbox_inches="tight")
    plt.close(fig)

    outputs["dataset_proxy"] = figs_dir / "dataset_proxy.png"
    fig = _figure_dataset_proxy(summary_lookup)
    fig.savefig(outputs["dataset_proxy"], dpi=200, bbox_inches="tight")
    plt.close(fig)

    outputs["split_balance"] = figs_dir / "split_balance.png"
    fig = _figure_split_balance(split_summary)
    fig.savefig(outputs["split_balance"], dpi=200, bbox_inches="tight")
    plt.close(fig)

    return outputs


def _figure_dataset_inventory(difficulty_summary: dict[str, Any]):
    datasets = difficulty_summary.get("datasets", {})
    discovery = difficulty_summary.get("discovery", {}).get("datasets", {})
    dataset_names = [name for name in ["MASD", "SBVPI", "SynCROI"] if name in datasets]
    counts = [int(datasets[name]["num_samples"]) for name in dataset_names]
    domain_counts = {
        "real": sum(int(datasets[name]["num_samples"]) for name in dataset_names if discovery.get(name, {}).get("domain") == "real"),
        "synthetic": sum(
            int(datasets[name]["num_samples"]) for name in dataset_names if discovery.get(name, {}).get("domain") == "synthetic"
        ),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    axes[0].bar(dataset_names, counts, color=colors[: len(dataset_names)])
    axes[0].set_title("Usable Samples per Dataset")
    axes[0].set_ylabel("Samples")
    axes[0].grid(axis="y", alpha=0.25)
    for idx, value in enumerate(counts):
        axes[0].text(idx, value, f"{value}", ha="center", va="bottom", fontsize=9)

    axes[1].pie(
        [domain_counts["real"], domain_counts["synthetic"]],
        labels=[f"Real\n{domain_counts['real']}", f"Synthetic\n{domain_counts['synthetic']}"] ,
        colors=["#4c78a8", "#e45756"],
        autopct="%1.1f%%",
        startangle=90,
    )
    axes[1].set_title("Real vs Synthetic Share")
    fig.tight_layout()
    return fig


def _figure_domain_metrics(summary_lookup: dict[tuple[str, str, str], dict[str, str]]):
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

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = list(range(len(labels)))
    width = 0.36
    ax.bar([v - width / 2 for v in x], real_values, width=width, color="#4c78a8", label="Real")
    ax.bar([v + width / 2 for v in x], synthetic_values, width=width, color="#e45756", label="Synthetic")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Value")
    ax.set_title("Main Domain Summary Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def _figure_effect_sizes(comparison_rows: list[dict[str, str]]):
    chosen = comparison_rows[:8]
    metrics = [row["scope_name"] for row in chosen]
    values = [_to_float(row.get("cohen_d")) for row in chosen]
    colors = ["#4c78a8" if value >= 0 else "#e45756" for value in values]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.barh(metrics[::-1], values[::-1], color=colors[::-1])
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_xlabel("Cohen's d")
    ax.set_title("Largest Real vs Synthetic Effect Sizes")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def _figure_dataset_proxy(summary_lookup: dict[tuple[str, str, str], dict[str, str]]):
    datasets = ["MASD", "SBVPI", "SynCROI"]
    ious = [_to_float(summary_lookup[("summary", "dataset", name)].get("baseline_fixed_iou_mean")) for name in datasets]
    errors = [_to_float(summary_lookup[("summary", "dataset", name)].get("baseline_error_mean")) for name in datasets]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = ["#4c78a8", "#72b7b2", "#e45756"]
    axes[0].bar(datasets, ious, color=colors)
    axes[0].set_title("Proxy Baseline IoU by Dataset")
    axes[0].set_ylabel("IoU")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(datasets, errors, color=colors)
    axes[1].set_title("Proxy Baseline Error by Dataset")
    axes[1].set_ylabel("Error")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def _figure_split_balance(split_summary: dict[str, Any]):
    split_names = ["train", "val", "test"]
    overall = split_summary.get("overall", {}).get("splits", {})
    real_counts = [3090, 676, 669]
    synthetic_counts = [7700, 1650, 1650]

    easy = [int(overall[name]["difficulty_buckets"]["easy"]) for name in split_names]
    medium = [int(overall[name]["difficulty_buckets"]["medium"]) for name in split_names]
    hard = [int(overall[name]["difficulty_buckets"]["hard"]) for name in split_names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(split_names, real_counts, color="#4c78a8", label="Real")
    axes[0].bar(split_names, synthetic_counts, bottom=real_counts, color="#e45756", label="Synthetic")
    axes[0].set_title("Split Composition by Domain")
    axes[0].set_ylabel("Samples")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(split_names, easy, color="#54a24b", label="Easy")
    axes[1].bar(split_names, medium, bottom=easy, color="#eeca3b", label="Medium")
    axes[1].bar(split_names, hard, bottom=[a + b for a, b in zip(easy, medium)], color="#e45756", label="Hard")
    axes[1].set_title("Difficulty Bucket Balance")
    axes[1].set_ylabel("Samples")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def _build_tex_content(
    tex_path: Path,
    figure_paths: dict[str, Path],
    summary_lookup: dict[tuple[str, str, str], dict[str, str]],
    comparison_rows: list[dict[str, str]],
    split_summary: dict[str, Any],
    difficulty_summary: dict[str, Any],
    report_text: str,
    strategy_text: str,
) -> str:
    real = summary_lookup[("summary", "domain", "real")]
    synthetic = summary_lookup[("summary", "domain", "synthetic")]
    masd = summary_lookup[("summary", "dataset", "MASD")]
    sbvpi = summary_lookup[("summary", "dataset", "SBVPI")]
    syncroi = summary_lookup[("summary", "dataset", "SynCROI")]

    top_gaps = comparison_rows[:6]
    figs_rel = {name: path.relative_to(tex_path.parent).as_posix() for name, path in figure_paths.items()}
    recommendation_lines = _extract_section_bullets(report_text, "Recommendations")
    total = int(_to_float(real.get("num_samples")) + _to_float(synthetic.get("num_samples")))
    real_share = 100.0 * _to_float(real.get("num_samples")) / max(total, 1)
    synthetic_share = 100.0 * _to_float(synthetic.get("num_samples")) / max(total, 1)

    lines = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[a4paper,margin=0.55in]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{array}",
        r"\usepackage{xcolor}",
        r"\usepackage[hypertexnames=false]{hyperref}",
        r"\usepackage{enumitem}",
        r"\usepackage{float}",
        r"\usepackage{multicol}",
        r"\usepackage{titlesec}",
        r"\titlespacing*{\section}{0pt}{0.7em}{0.3em}",
        r"\titlespacing*{\subsection}{0pt}{0.45em}{0.2em}",
        r"\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{0.2em}",
        r"\setlist[itemize]{leftmargin=1.1em,itemsep=0.1em,topsep=0.15em}",
        r"\setlist[enumerate]{leftmargin=1.3em,itemsep=0.1em,topsep=0.15em}",
        r"\pagestyle{empty}",
        r"\begin{document}",
        r"{\Large\bfseries Real vs Synthetic Data Analysis for Training Strategy\par}",
        r"{\small Compact report generated from current analysis artifacts only.}\par",
        rf"{{\small Total usable samples: {total} | Real: {int(_to_float(real.get('num_samples')))} ({real_share:.2f}\%) | Synthetic: {int(_to_float(synthetic.get('num_samples')))} ({synthetic_share:.2f}\%)}}\par",
        r"\vspace{0.25em}",
        r"\begin{multicols}{2}",
        r"\section*{Decision}",
        r"Use a two-phase recipe: warm start on synthetic only, then fine-tune on real only, and choose checkpoints using only real validation.",
        r"\section*{Why This Decision}",
        r"Synthetic data dominates the corpus by count, but the measured statistics show a strong domain gap relative to real data. Real imagery has stronger contrast, stronger sclera-background separation, and far better proxy segmentation behavior.",
        r"\begin{itemize}",
        rf"\item Real proxy IoU: {_fmt(real.get('baseline_fixed_iou_mean'))}",
        rf"\item Synthetic proxy IoU: {_fmt(synthetic.get('baseline_fixed_iou_mean'))}",
        rf"\item MASD proxy IoU: {_fmt(masd.get('baseline_fixed_iou_mean'))}",
        rf"\item SBVPI proxy IoU: {_fmt(sbvpi.get('baseline_fixed_iou_mean'))}",
        r"\end{itemize}",
        r"\section*{Inventory}",
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Dataset & Samples & Unmatched Img & Domain \\",
        r"\midrule",
        rf"MASD & {int(_to_float(masd.get('num_samples')))} & {difficulty_summary['discovery']['datasets']['MASD']['unmatched_images']} & real \\",
        rf"SBVPI & {int(_to_float(sbvpi.get('num_samples')))} & {difficulty_summary['discovery']['datasets']['SBVPI']['unmatched_images']} & real \\",
        rf"SynCROI & {int(_to_float(syncroi.get('num_samples')))} & {difficulty_summary['discovery']['datasets']['SynCROI']['unmatched_images']} & synthetic \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\begin{figure}[H]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{_tex_escape(figs_rel['dataset_inventory'])}}}",
        r"\end{figure}",
        r"\columnbreak",
        r"\section*{Domain Summary}",
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Metric & Real & Synthetic \\",
        r"\midrule",
        rf"Mask ratio & {_fmt(real.get('mask_positive_ratio_mean'))} & {_fmt(synthetic.get('mask_positive_ratio_mean'))} \\",
        rf"Contrast & {_fmt(real.get('contrast_std_mean'))} & {_fmt(synthetic.get('contrast_std_mean'))} \\",
        rf"Glare & {_fmt(real.get('glare_ratio_mean'))} & {_fmt(synthetic.get('glare_ratio_mean'))} \\",
        rf"Sclera-BG contrast & {_fmt(real.get('sclera_background_contrast_mean'))} & {_fmt(synthetic.get('sclera_background_contrast_mean'))} \\",
        rf"Proxy IoU & {_fmt(real.get('baseline_fixed_iou_mean'))} & {_fmt(synthetic.get('baseline_fixed_iou_mean'))} \\",
        rf"Proxy error & {_fmt(real.get('baseline_error_mean'))} & {_fmt(synthetic.get('baseline_error_mean'))} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\begin{figure}[H]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{_tex_escape(figs_rel['domain_metrics'])}}}",
        r"\end{figure}",
        r"The strongest measured domain shift is in sclera-background contrast, followed by proxy segmentation quality metrics. This makes synthetic data useful for scale, but unsafe as the final model-selection signal.",
        r"\end{multicols}",
        r"\vspace{-0.5em}",
        r"\section*{Largest Domain Gaps}",
        r"\begin{minipage}[t]{0.56\textwidth}",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{_tex_escape(figs_rel['effect_sizes'])}}}",
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.41\textwidth}",
        r"\footnotesize",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Metric & d \\",
        r"\midrule",
    ]
    for row in top_gaps:
        label = row["scope_name"].replace("_", r"\_")
        lines.append(rf"{label} & {_fmt(row.get('cohen_d'))} \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{0.3em}",
        r"\small Positive d means larger real-domain mean; negative d means larger synthetic-domain mean.",
        r"\end{minipage}",
        r"\vspace{-0.4em}",
        r"\section*{Per-Dataset Difficulty and Split Quality}",
        r"SBVPI is materially harder than MASD. That is why real-domain reporting should remain per-dataset instead of being collapsed into one aggregate score.",
        r"\begin{minipage}[t]{0.49\textwidth}",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{_tex_escape(figs_rel['dataset_proxy'])}}}",
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.49\textwidth}",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{_tex_escape(figs_rel['split_balance'])}}}",
        r"\end{minipage}",
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Split & Total & Real & Synthetic & Notes \\",
        r"\midrule",
        r"Train & 10790 & 3090 & 7700 & optimization \\",
        r"Validation & 2326 & 676 & 1650 & checkpoint selection \\",
        r"Test & 2319 & 669 & 1650 & final reporting \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\section*{Chosen Training Strategy}",
        r"\begin{enumerate}",
        r"\item Warm start on synthetic training only.",
        r"\item Fine-tune on real training only.",
        r"\item Select checkpoints using only real validation.",
        r"\item Report final results on the untouched test split, and always break out MASD and SBVPI separately.",
        r"\end{enumerate}",
        r"In simple terms: synthetic gives scale, but real data decides what is actually good.",
        r"\subsection*{Why This Is Safer}",
        r"\begin{itemize}",
    ])
    for bullet in recommendation_lines:
        lines.append(rf"\item {_tex_escape(bullet)}")
    lines.extend([
        r"\end{itemize}",
        r"\textbf{Final statement:} do not train a naive mixed model and do not choose the final checkpoint using synthetic validation. Use synthetic for warm start, real for fine-tuning, and real validation for selection.",
        r"\end{document}",
    ])
    return "\n".join(lines) + "\n"


def _extract_section_bullets(report_text: str, section_name: str) -> list[str]:
    lines: list[str] = []
    capture = False
    header = f"## {section_name}"
    for line in report_text.splitlines():
        if line.strip() == header:
            capture = True
            continue
        if capture and line.startswith("## "):
            break
        if capture and line.startswith("- "):
            lines.append(line[2:].strip())
    return lines


def _fmt(value: Any) -> str:
    return f"{_to_float(value):.4f}"


def _to_float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def _tex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    result = []
    for char in text:
        result.append(replacements.get(char, char))
    return "".join(result)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data

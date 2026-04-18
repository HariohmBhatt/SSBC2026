from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .pathing import ensure_dir, resolve_path, workspace_root

SUMMARY_METRICS = [
    "image_width",
    "image_height",
    "mask_positive_ratio",
    "mask_bbox_area_ratio",
    "mask_bbox_width_ratio",
    "mask_bbox_height_ratio",
    "mask_left_right_balance",
    "contrast_std",
    "sharpness_var",
    "sclera_brightness_mean",
    "background_brightness_mean",
    "sclera_background_contrast",
    "glare_ratio",
    "boundary_complexity",
    "baseline_fixed_f1",
    "baseline_fixed_iou",
    "baseline_error",
    "heuristic_score",
    "baseline_difficulty_rank",
    "final_difficulty_score",
    "difficulty_percentile",
]

KEY_COMPARISON_METRICS = [
    "mask_positive_ratio",
    "mask_bbox_area_ratio",
    "contrast_std",
    "sharpness_var",
    "sclera_brightness_mean",
    "background_brightness_mean",
    "sclera_background_contrast",
    "glare_ratio",
    "boundary_complexity",
    "baseline_fixed_f1",
    "baseline_fixed_iou",
    "baseline_error",
]

DIFFICULTY_BUCKETS = ["easy", "medium", "hard"]
SPLITS = ["train", "val", "test"]


def analyze_real_vs_synthetic(
    split_csv: Path,
    difficulty_summary_json: Path,
    output_dir: Path,
) -> dict[str, str]:
    rows = _read_csv(split_csv)
    if not rows:
        raise ValueError(f"No rows found in split CSV: {split_csv}")

    discovery = _read_json(difficulty_summary_json)
    ensure_dir(output_dir)

    summary_rows = _build_summary_rows(rows)
    summary_csv = output_dir / "real_vs_synthetic_summary.csv"
    _write_csv(summary_csv, summary_rows)

    report_path = output_dir / "real_vs_synthetic_report.md"
    report_text = _build_report(rows, discovery, summary_rows)
    report_path.write_text(report_text, encoding="utf-8")

    overview_json = output_dir / "real_vs_synthetic_overview.json"
    overview_payload = {
        "summary_csv": str(summary_csv),
        "report_md": str(report_path),
        "num_rows": len(rows),
        "domains": sorted({row["domain"] for row in rows}),
        "datasets": sorted({row["dataset"] for row in rows}),
    }
    overview_json.write_text(json.dumps(overview_payload, indent=2), encoding="utf-8")

    return {
        "summary_csv": str(summary_csv),
        "report_md": str(report_path),
        "overview_json": str(overview_json),
    }


def _build_summary_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    summary_rows.append(_summarize_group("overall", "all", rows))

    by_domain: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_dataset: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_domain_split: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        by_domain[row["domain"]].append(row)
        by_dataset[row["dataset"]].append(row)
        by_split[row["split"]].append(row)
        by_domain_split[(row["domain"], row["split"])] .append(row)

    for domain_name, domain_rows in sorted(by_domain.items()):
        summary_rows.append(_summarize_group("domain", domain_name, domain_rows))
    for dataset_name, dataset_rows in sorted(by_dataset.items()):
        summary_rows.append(_summarize_group("dataset", dataset_name, dataset_rows))
    for split_name, split_rows in sorted(by_split.items()):
        summary_rows.append(_summarize_group("split", split_name, split_rows))
    for (domain_name, split_name), group_rows in sorted(by_domain_split.items()):
        summary_rows.append(_summarize_group("domain_split", f"{domain_name}:{split_name}", group_rows))

    real_rows = by_domain.get("real", [])
    synthetic_rows = by_domain.get("synthetic", [])
    if real_rows and synthetic_rows:
        for metric in KEY_COMPARISON_METRICS:
            summary_rows.append(_domain_comparison_row(metric, real_rows, synthetic_rows))

    return summary_rows


def _summarize_group(scope_type: str, scope_name: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "row_type": "summary",
        "scope_type": scope_type,
        "scope_name": scope_name,
        "num_samples": len(rows),
        "num_groups": len({r.get("group_id", "") for r in rows}),
        "datasets": ";".join(sorted({r.get("dataset", "") for r in rows})),
        "domains": ";".join(sorted({r.get("domain", "") for r in rows})),
    }

    difficulty_counter = Counter(r.get("difficulty_bucket", "") for r in rows)
    split_counter = Counter(r.get("split", "") for r in rows)
    dataset_counter = Counter(r.get("dataset", "") for r in rows)

    for bucket in DIFFICULTY_BUCKETS:
        row[f"difficulty_{bucket}"] = difficulty_counter.get(bucket, 0)
    for split_name in SPLITS:
        row[f"split_{split_name}"] = split_counter.get(split_name, 0)
    for dataset_name, count in sorted(dataset_counter.items()):
        row[f"dataset_count_{dataset_name}"] = count

    for metric in SUMMARY_METRICS:
        values = _float_values(rows, metric)
        stats = _stats(values)
        for key, value in stats.items():
            row[f"{metric}_{key}"] = value

    return row


def _domain_comparison_row(metric: str, real_rows: list[dict[str, str]], synthetic_rows: list[dict[str, str]]) -> dict[str, Any]:
    real_values = _float_values(real_rows, metric)
    synthetic_values = _float_values(synthetic_rows, metric)
    real_mean = _safe_mean(real_values)
    synthetic_mean = _safe_mean(synthetic_values)
    pooled_std = _pooled_std(real_values, synthetic_values)

    return {
        "row_type": "domain_comparison",
        "scope_type": "real_vs_synthetic",
        "scope_name": metric,
        "num_samples": len(real_values) + len(synthetic_values),
        "num_groups": "",
        "datasets": "MASD;SBVPI vs SynCROI",
        "domains": "real;synthetic",
        "real_mean": real_mean,
        "synthetic_mean": synthetic_mean,
        "abs_mean_gap": _round_or_blank(abs(real_mean - synthetic_mean) if real_mean is not None and synthetic_mean is not None else None),
        "real_minus_synthetic": _round_or_blank((real_mean - synthetic_mean) if real_mean is not None and synthetic_mean is not None else None),
        "cohen_d": _round_or_blank(((real_mean - synthetic_mean) / pooled_std) if pooled_std not in (None, 0.0) and real_mean is not None and synthetic_mean is not None else None),
    }


def _build_report(rows: list[dict[str, str]], discovery: dict[str, Any], summary_rows: list[dict[str, Any]]) -> str:
    domain_rows = {row["scope_name"]: row for row in summary_rows if row.get("row_type") == "summary" and row.get("scope_type") == "domain"}
    dataset_rows = {row["scope_name"]: row for row in summary_rows if row.get("row_type") == "summary" and row.get("scope_type") == "dataset"}
    comparison_rows = [row for row in summary_rows if row.get("row_type") == "domain_comparison"]
    comparison_rows.sort(key=lambda row: abs(_as_float(row.get("cohen_d"))), reverse=True)

    real = domain_rows.get("real")
    synthetic = domain_rows.get("synthetic")
    total = len(rows)
    real_count = int(real["num_samples"]) if real else 0
    synthetic_count = int(synthetic["num_samples"]) if synthetic else 0
    real_share = 100.0 * real_count / total if total else 0.0
    synthetic_share = 100.0 * synthetic_count / total if total else 0.0

    unmatched_lines = []
    discovery_datasets = discovery.get("discovery", {}).get("datasets", {}) if isinstance(discovery, dict) else {}
    for dataset_name in sorted(discovery_datasets):
        info = discovery_datasets[dataset_name]
        unmatched_lines.append(
            f"- `{dataset_name}`: matched `{info.get('matched_pairs', 0)}`, unmatched images `{info.get('unmatched_images', 0)}`, unmatched masks `{info.get('unmatched_masks', 0)}`"
        )

    top_gap_lines = []
    for row in comparison_rows[:8]:
        metric = row["scope_name"]
        top_gap_lines.append(
            f"- `{metric}`: real mean `{row.get('real_mean', '')}`, synthetic mean `{row.get('synthetic_mean', '')}`, Cohen's d `{row.get('cohen_d', '')}`"
        )

    recommendation_lines = _recommendations(real, synthetic, dataset_rows, comparison_rows)

    report = [
        "# Real vs Synthetic Statistical Analysis",
        "",
        "## Scope",
        "",
        "This report compares the real-domain samples (`MASD` + `SBVPI`) against the synthetic-domain samples (`SynCROI`) using the scored split manifest.",
        "The goal is to understand domain composition, appearance differences, mask geometry differences, proxy segmentation difficulty, and the implications for training strategy.",
        "",
        "## Dataset Inventory",
        "",
        f"- Total usable samples: `{total}`",
        f"- Real samples: `{real_count}` (`{real_share:.2f}%`)",
        f"- Synthetic samples: `{synthetic_count}` (`{synthetic_share:.2f}%`)",
        "",
        "Pairing quality:",
        *unmatched_lines,
        "",
        "## Domain Summary",
        "",
        _domain_summary_line("real", real),
        _domain_summary_line("synthetic", synthetic),
        "",
        "## Dataset Summary",
        "",
        *[_dataset_summary_line(name, dataset_rows[name]) for name in sorted(dataset_rows)],
        "",
        "## Largest Real vs Synthetic Gaps",
        "",
        *top_gap_lines,
        "",
        "## Split Check",
        "",
        _split_summary_line("real", summary_rows),
        _split_summary_line("synthetic", summary_rows),
        "",
        "## Recommendations",
        "",
        *recommendation_lines,
        "",
        "## Decision Guidance",
        "",
        "Use this analysis to guide what to work with next:",
        "- If the goal is benchmark realism and competition alignment, prioritize real-domain validation and final model selection on the real data signal.",
        "- If the goal is scale and representation learning, use synthetic data to pretrain or warm-start, but do not let it dominate final tuning decisions without real-domain checks.",
        "- If one real dataset is materially easier or harder than the other, keep per-dataset metrics during training rather than relying on one blended scalar.",
        "",
        "## Output Files",
        "",
        "- `real_vs_synthetic_summary.csv`: machine-readable summary table",
        "- `real_vs_synthetic_report.md`: this report",
    ]
    return "\n".join(report) + "\n"


def _recommendations(
    real: dict[str, Any] | None,
    synthetic: dict[str, Any] | None,
    dataset_rows: dict[str, dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
) -> list[str]:
    lines: list[str] = []
    if real and synthetic:
        real_iou = _as_float(real.get("baseline_fixed_iou_mean"))
        synthetic_iou = _as_float(synthetic.get("baseline_fixed_iou_mean"))
        real_contrast = _as_float(real.get("contrast_std_mean"))
        synthetic_contrast = _as_float(synthetic.get("contrast_std_mean"))
        real_glare = _as_float(real.get("glare_ratio_mean"))
        synthetic_glare = _as_float(synthetic.get("glare_ratio_mean"))

        if real_iou > synthetic_iou:
            lines.append(
                f"- The current proxy baseline generalizes better to real data than synthetic data (`IoU {real_iou:.4f}` vs `{synthetic_iou:.4f}`), so synthetic data should not be treated as a direct substitute for evaluation realism."
            )
        else:
            lines.append(
                f"- The current proxy baseline is stronger on synthetic data than real data (`IoU {synthetic_iou:.4f}` vs `{real_iou:.4f}`), which suggests real-domain adaptation should be a priority."
            )

        if real_contrast > synthetic_contrast:
            lines.append(
                f"- Real images show higher global contrast on average (`{real_contrast:.4f}` vs `{synthetic_contrast:.4f}`), which implies appearance normalization should be designed around real data first."
            )
        else:
            lines.append(
                f"- Synthetic images show higher global contrast on average (`{synthetic_contrast:.4f}` vs `{real_contrast:.4f}`), indicating a visible rendering gap that may bias training if over-weighted."
            )

        if synthetic_glare > real_glare:
            lines.append(
                f"- Synthetic data has higher glare-like response (`{synthetic_glare:.4f}` vs `{real_glare:.4f}`), which may reflect rendering artifacts rather than clinical capture conditions."
            )

    sbvpi = dataset_rows.get("SBVPI")
    masd = dataset_rows.get("MASD")
    syncroi = dataset_rows.get("SynCROI")
    if sbvpi and masd:
        sbvpi_iou = _as_float(sbvpi.get("baseline_fixed_iou_mean"))
        masd_iou = _as_float(masd.get("baseline_fixed_iou_mean"))
        if masd_iou > sbvpi_iou:
            lines.append(
                f"- `SBVPI` is materially harder for the proxy baseline than `MASD` (`IoU {sbvpi_iou:.4f}` vs `{masd_iou:.4f}`), so real-domain reporting should stay per-dataset rather than only combining both into one real score."
            )

    if syncroi:
        syncroi_share = 100.0 * int(syncroi.get("num_samples", 0)) / max(sum(int(row.get("num_samples", 0)) for row in dataset_rows.values()), 1)
        if syncroi_share > 60.0:
            lines.append(
                f"- `SynCROI` contributes `{syncroi_share:.2f}%` of all usable samples, so a naive mixed training recipe will be dominated by synthetic data unless you explicitly rebalance sampling."
            )

    if comparison_rows:
        top_metric = comparison_rows[0]["scope_name"]
        top_d = comparison_rows[0].get("cohen_d", "")
        lines.append(f"- The largest measured domain gap is in `{top_metric}` (Cohen's d `{top_d}`), which should be treated as a first-order domain shift signal.")

    lines.append("- Recommended starting strategy: pretrain or warm-start on synthetic data for scale, then fine-tune on real data with real-weighted sampling and real-only validation for model selection.")
    return lines


def _domain_summary_line(name: str, row: dict[str, Any] | None) -> str:
    if row is None:
        return f"- `{name}`: missing"
    return (
        f"- `{name}`: samples `{row['num_samples']}`, mean mask ratio `{row.get('mask_positive_ratio_mean', '')}`, "
        f"mean contrast `{row.get('contrast_std_mean', '')}`, mean glare `{row.get('glare_ratio_mean', '')}`, "
        f"mean baseline IoU `{row.get('baseline_fixed_iou_mean', '')}`"
    )


def _dataset_summary_line(name: str, row: dict[str, Any]) -> str:
    return (
        f"- `{name}`: samples `{row['num_samples']}`, mean mask ratio `{row.get('mask_positive_ratio_mean', '')}`, "
        f"mean contrast `{row.get('contrast_std_mean', '')}`, mean glare `{row.get('glare_ratio_mean', '')}`, "
        f"mean baseline IoU `{row.get('baseline_fixed_iou_mean', '')}`"
    )


def _split_summary_line(domain_name: str, summary_rows: list[dict[str, Any]]) -> str:
    rows = {row["scope_name"]: row for row in summary_rows if row.get("scope_type") == "domain_split"}
    parts = []
    for split_name in SPLITS:
        key = f"{domain_name}:{split_name}"
        row = rows.get(key)
        if row is None:
            continue
        parts.append(f"{split_name} `{row.get('num_samples', 0)}`")
    return f"- `{domain_name}` split counts: " + ", ".join(parts)


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {key: "" for key in ["mean", "median", "stdev", "min", "p10", "p25", "p50", "p75", "p90", "max"]}

    ordered = sorted(values)
    return {
        "mean": _round_or_blank(statistics.fmean(ordered)),
        "median": _round_or_blank(statistics.median(ordered)),
        "stdev": _round_or_blank(statistics.pstdev(ordered) if len(ordered) > 1 else 0.0),
        "min": _round_or_blank(ordered[0]),
        "p10": _round_or_blank(_percentile(ordered, 0.10)),
        "p25": _round_or_blank(_percentile(ordered, 0.25)),
        "p50": _round_or_blank(_percentile(ordered, 0.50)),
        "p75": _round_or_blank(_percentile(ordered, 0.75)),
        "p90": _round_or_blank(_percentile(ordered, 0.90)),
        "max": _round_or_blank(ordered[-1]),
    }


def _float_values(rows: list[dict[str, str]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key, "")
        if value in ("", None):
            continue
        try:
            values.append(float(value))
        except ValueError:
            continue
    return values


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    index = (len(values) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return values[lower]
    weight = index - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _pooled_std(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    var_a = statistics.pvariance(a)
    var_b = statistics.pvariance(b)
    pooled = ((len(a) * var_a) + (len(b) * var_b)) / max(len(a) + len(b), 1)
    return math.sqrt(pooled)


def _safe_mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _round_or_blank(value: float | None, digits: int = 6) -> str | float:
    if value is None:
        return ""
    return round(float(value), digits)


def _as_float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

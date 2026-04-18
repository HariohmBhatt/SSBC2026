from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from .pathing import ensure_dir, safe_relpath, write_json, workspace_root

if TYPE_CHECKING:
    from .evaluation import ManifestSample

SPLIT_NAMES = ("train", "val", "test")
DIFFICULTY_BUCKETS = ("easy", "medium", "hard")


@dataclass(slots=True)
class PairRecord:
    sample_id: str
    dataset: str
    domain: str
    group_id: str
    image_path: str
    mask_path: str
    stem: str
    image_name: str
    mask_name: str


def score_dataset_difficulty(
    datasets_root: Path,
    output_dir: Path,
    fixed_threshold: float = 0.5,
) -> dict[str, str]:
    from .evaluation import HeuristicScleraPredictor, ManifestSample
    from tqdm import tqdm

    records, discovery_summary = discover_t1_training_pairs(datasets_root)
    pair_index_path = output_dir / "pair_index.csv"
    _write_csv(pair_index_path, [asdict(record) for record in records])

    predictor = HeuristicScleraPredictor()
    rows: list[dict[str, Any]] = []

    for record in tqdm(records, desc="Scoring difficulty", unit="image"):
        image_array, mask_binary = _load_pair_arrays(record)
        sample = ManifestSample(
            sample_id=record.sample_id,
            dataset=record.dataset,
            split="source",
            image_path=Path(record.image_path),
            mask_path=Path(record.mask_path),
            image_relpath=record.image_path,
            mask_relpath=record.mask_path,
        )
        probability = predictor.predict_probability(image_array, sample)
        binary_pred = (probability >= fixed_threshold).astype(np.uint8)

        metric_row = _compute_metric_row(
            record=record,
            image_array=image_array,
            mask_binary=mask_binary,
            binary_pred=binary_pred,
        )
        rows.append(metric_row)

    _annotate_difficulty(rows)

    scores_path = output_dir / "image_difficulty_scores.csv"
    _write_csv(scores_path, rows)

    summary = _build_difficulty_summary(rows, discovery_summary, fixed_threshold)
    summary_path = output_dir / "difficulty_summary.json"
    write_json(summary_path, summary)

    return {
        "pair_index_csv": str(pair_index_path),
        "scores_csv": str(scores_path),
        "summary_json": str(summary_path),
    }


def generate_balanced_split_manifest(
    scores_csv: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 2026,
) -> dict[str, str]:
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    _validate_split_ratios(ratios)

    rows = _read_csv(scores_csv)
    if not rows:
        raise ValueError(f"No rows found in scores CSV: {scores_csv}")

    split_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "seed": seed,
        "ratios": ratios,
        "datasets": {},
    }

    rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_dataset[row["dataset"]].append(row)

    for dataset_name, dataset_rows in sorted(rows_by_dataset.items()):
        assignments, dataset_summary = _assign_dataset_splits(dataset_name, dataset_rows, ratios, seed)
        summary["datasets"][dataset_name] = dataset_summary
        split_rows.extend(assignments)

    split_rows = sorted(split_rows, key=lambda row: row["sample_id"])
    split_csv_path = output_dir / "split_assignments_70_15_15.csv"
    _write_csv(split_csv_path, split_rows)

    summary["overall"] = _summarize_split_rows(split_rows)
    summary_path = output_dir / "split_summary.json"
    write_json(summary_path, summary)

    return {
        "split_csv": str(split_csv_path),
        "summary_json": str(summary_path),
    }


def discover_t1_training_pairs(datasets_root: Path) -> tuple[list[PairRecord], dict[str, Any]]:
    training_root = datasets_root / "T1 Training"
    if not training_root.exists():
        raise FileNotFoundError(f"Expected dataset root at: {training_root}")

    records: list[PairRecord] = []
    summary: dict[str, Any] = {"datasets": {}, "matched_pairs": 0}
    root = workspace_root()

    for dataset_dir in sorted(path for path in training_root.iterdir() if path.is_dir()):
        dataset_name, domain = _canonical_dataset_name(dataset_dir.name)
        image_dir = dataset_dir / "Images"
        mask_dir = dataset_dir / "Masks"
        if not image_dir.exists() or not mask_dir.exists():
            continue

        image_files = _visible_files(image_dir)
        mask_files = _visible_files(mask_dir)
        image_lookup = {file_path.stem: file_path for file_path in image_files}
        mask_lookup = {_normalise_mask_stem(dataset_name, file_path.stem): file_path for file_path in mask_files}

        matched_stems = sorted(set(image_lookup).intersection(mask_lookup))
        unmatched_images = sorted(set(image_lookup).difference(mask_lookup))
        unmatched_masks = sorted(set(mask_lookup).difference(image_lookup))

        summary["datasets"][dataset_name] = {
            "source_dir": safe_relpath(dataset_dir, root),
            "domain": domain,
            "image_files": len(image_files),
            "mask_files": len(mask_files),
            "matched_pairs": len(matched_stems),
            "unmatched_images": len(unmatched_images),
            "unmatched_masks": len(unmatched_masks),
            "first_unmatched_images": unmatched_images[:10],
            "first_unmatched_masks": unmatched_masks[:10],
        }

        for stem in matched_stems:
            image_path = image_lookup[stem]
            mask_path = mask_lookup[stem]
            records.append(
                PairRecord(
                    sample_id=f"{dataset_name}:{stem}",
                    dataset=dataset_name,
                    domain=domain,
                    group_id=_derive_group_id(dataset_name, stem),
                    image_path=safe_relpath(image_path, root),
                    mask_path=safe_relpath(mask_path, root),
                    stem=stem,
                    image_name=image_path.name,
                    mask_name=mask_path.name,
                )
            )

    summary["matched_pairs"] = len(records)
    return sorted(records, key=lambda record: record.sample_id), summary


def _compute_metric_row(
    record: PairRecord,
    image_array: Any,
    mask_binary: Any,
    binary_pred: Any,
) -> dict[str, Any]:
    import numpy as np

    from .evaluation import _bbox_stats, _binary_confusion_metrics

    image_height, image_width = mask_binary.shape
    bbox_stats = _bbox_stats(mask_binary, prefix="gt")
    confusion = _binary_confusion_metrics(mask_binary, binary_pred, prefix="fixed")

    rgb = image_array.astype(np.float32) / 255.0
    gray = rgb.mean(axis=2)
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    saturation = np.where(maxc > 1e-6, (maxc - minc) / np.maximum(maxc, 1e-6), 0.0)

    positive_pixels = int(mask_binary.sum())
    total_pixels = int(mask_binary.size)
    mask_positive_ratio = positive_pixels / max(total_pixels, 1)
    bbox_area_ratio = (bbox_stats["gt_bbox_width"] * bbox_stats["gt_bbox_height"]) / max(total_pixels, 1)
    border_touch_count = int(mask_binary[0].any()) + int(mask_binary[-1].any()) + int(mask_binary[:, 0].any()) + int(mask_binary[:, -1].any())

    mid_x = image_width // 2
    left_pixels = int(mask_binary[:, :mid_x].sum())
    right_pixels = int(mask_binary[:, mid_x:].sum())
    left_right_balance = abs(left_pixels - right_pixels) / max(positive_pixels, 1)

    diff_x = np.diff(gray, axis=1)
    diff_y = np.diff(gray, axis=0)
    sharpness_var = float(diff_x.var() + diff_y.var())
    contrast_std = float(gray.std())

    inside_gray = gray[mask_binary == 1]
    outside_gray = gray[mask_binary == 0]
    inside_sat = saturation[mask_binary == 1]
    sclera_brightness_mean = float(inside_gray.mean()) if inside_gray.size else 0.0
    background_brightness_mean = float(outside_gray.mean()) if outside_gray.size else 0.0
    sclera_background_contrast = sclera_brightness_mean - background_brightness_mean
    glare_ratio = float(np.mean((inside_gray >= 0.92) & (inside_sat <= 0.20))) if inside_gray.size else 0.0

    perimeter = _mask_perimeter(mask_binary)
    boundary_complexity = (perimeter * perimeter) / max(4.0 * math.pi * positive_pixels, 1.0)

    fixed_f1 = float(confusion["fixed_f1"])
    fixed_iou = float(confusion["fixed_iou"])
    baseline_error = 1.0 - ((fixed_f1 + fixed_iou) / 2.0)

    return {
        "sample_id": record.sample_id,
        "dataset": record.dataset,
        "domain": record.domain,
        "group_id": record.group_id,
        "stem": record.stem,
        "image_path": record.image_path,
        "mask_path": record.mask_path,
        "image_width": image_width,
        "image_height": image_height,
        "mask_positive_pixels": positive_pixels,
        "mask_positive_ratio": round(mask_positive_ratio, 6),
        "mask_bbox_width_ratio": round(bbox_stats["gt_bbox_width"] / max(image_width, 1), 6),
        "mask_bbox_height_ratio": round(bbox_stats["gt_bbox_height"] / max(image_height, 1), 6),
        "mask_bbox_area_ratio": round(bbox_area_ratio, 6),
        "mask_border_touch_count": border_touch_count,
        "mask_left_right_balance": round(left_right_balance, 6),
        "sharpness_var": round(sharpness_var, 6),
        "contrast_std": round(contrast_std, 6),
        "sclera_brightness_mean": round(sclera_brightness_mean, 6),
        "background_brightness_mean": round(background_brightness_mean, 6),
        "sclera_background_contrast": round(sclera_background_contrast, 6),
        "glare_ratio": round(glare_ratio, 6),
        "boundary_complexity": round(boundary_complexity, 6),
        "baseline_fixed_f1": round(fixed_f1, 6),
        "baseline_fixed_iou": round(fixed_iou, 6),
        "baseline_error": round(baseline_error, 6),
    }


def _annotate_difficulty(rows: list[dict[str, Any]]) -> None:
    import numpy as np

    rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_dataset[row["dataset"]].append(row)

    for dataset_rows in rows_by_dataset.values():
        components = {
            "small_mask": 1.0 - _percentile_scores([float(row["mask_positive_ratio"]) for row in dataset_rows]),
            "tight_bbox": 1.0 - _percentile_scores([float(row["mask_bbox_area_ratio"]) for row in dataset_rows]),
            "border_touch": _percentile_scores([float(row["mask_border_touch_count"]) for row in dataset_rows]),
            "asymmetry": _percentile_scores([float(row["mask_left_right_balance"]) for row in dataset_rows]),
            "blur": 1.0 - _percentile_scores([float(row["sharpness_var"]) for row in dataset_rows]),
            "low_contrast": 1.0 - _percentile_scores([float(row["contrast_std"]) for row in dataset_rows]),
            "glare": _percentile_scores([float(row["glare_ratio"]) for row in dataset_rows]),
            "low_sclera_contrast": 1.0 - _percentile_scores([float(row["sclera_background_contrast"]) for row in dataset_rows]),
            "boundary_complexity": _percentile_scores([float(row["boundary_complexity"]) for row in dataset_rows]),
        }
        baseline_rank = _percentile_scores([float(row["baseline_error"]) for row in dataset_rows])

        for index, row in enumerate(dataset_rows):
            heuristic_score = (
                0.12 * components["small_mask"][index]
                + 0.08 * components["tight_bbox"][index]
                + 0.12 * components["border_touch"][index]
                + 0.08 * components["asymmetry"][index]
                + 0.14 * components["blur"][index]
                + 0.12 * components["low_contrast"][index]
                + 0.14 * components["glare"][index]
                + 0.12 * components["low_sclera_contrast"][index]
                + 0.08 * components["boundary_complexity"][index]
            )
            final_score = 0.35 * heuristic_score + 0.65 * baseline_rank[index]

            row["heuristic_score"] = round(float(heuristic_score), 6)
            row["baseline_difficulty_rank"] = round(float(baseline_rank[index]), 6)
            row["final_difficulty_score"] = round(float(final_score), 6)

        ordered = sorted(dataset_rows, key=lambda row: (float(row["final_difficulty_score"]), row["sample_id"]))
        bucket_sizes = _largest_remainder_targets(len(ordered), {"easy": 1 / 3, "medium": 1 / 3, "hard": 1 / 3})
        cursor = 0
        for bucket_name in DIFFICULTY_BUCKETS:
            next_cursor = cursor + bucket_sizes[bucket_name]
            for row in ordered[cursor:next_cursor]:
                row["difficulty_bucket"] = bucket_name
            cursor = next_cursor

        final_ranks = _percentile_scores([float(row["final_difficulty_score"]) for row in dataset_rows])
        for index, row in enumerate(dataset_rows):
            row["difficulty_percentile"] = round(float(final_ranks[index]), 6)


def _assign_dataset_splits(
    dataset_name: str,
    dataset_rows: list[dict[str, Any]],
    ratios: dict[str, float],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split_targets = _largest_remainder_targets(len(dataset_rows), ratios)
    bucket_totals = {bucket: sum(1 for row in dataset_rows if row["difficulty_bucket"] == bucket) for bucket in DIFFICULTY_BUCKETS}
    bucket_targets = {bucket: _largest_remainder_targets(bucket_totals[bucket], ratios) for bucket in DIFFICULTY_BUCKETS}

    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in dataset_rows:
        grouped_rows[row["group_id"]].append(row)

    groups: list[dict[str, Any]] = []
    for group_id, rows in grouped_rows.items():
        bucket_counts = {bucket: sum(1 for row in rows if row["difficulty_bucket"] == bucket) for bucket in DIFFICULTY_BUCKETS}
        groups.append(
            {
                "group_id": group_id,
                "rows": rows,
                "total": len(rows),
                "bucket_counts": bucket_counts,
                "seed_key": _stable_hash(f"{seed}:{dataset_name}:{group_id}"),
            }
        )

    groups.sort(key=lambda group: (-group["total"], -max(group["bucket_counts"].values()), group["seed_key"]))

    assigned_total = {split: 0 for split in SPLIT_NAMES}
    assigned_buckets = {split: {bucket: 0 for bucket in DIFFICULTY_BUCKETS} for split in SPLIT_NAMES}
    split_rows: list[dict[str, Any]] = []

    for group in groups:
        best_split = min(
            SPLIT_NAMES,
            key=lambda split: (
                _dataset_assignment_cost(split, group, assigned_total, assigned_buckets, split_targets, bucket_targets),
                _stable_hash(f"{seed}:{dataset_name}:{group['group_id']}:{split}"),
            ),
        )
        assigned_total[best_split] += int(group["total"])
        for bucket in DIFFICULTY_BUCKETS:
            assigned_buckets[best_split][bucket] += int(group["bucket_counts"][bucket])
        for row in group["rows"]:
            updated = dict(row)
            updated["split"] = best_split
            split_rows.append(updated)

    dataset_summary = {
        "split_targets": split_targets,
        "bucket_totals": bucket_totals,
        "bucket_targets": bucket_targets,
        "actual": _summarize_split_rows(split_rows),
    }
    return split_rows, dataset_summary


def _dataset_assignment_cost(
    candidate_split: str,
    group: dict[str, Any],
    assigned_total: dict[str, int],
    assigned_buckets: dict[str, dict[str, int]],
    split_targets: dict[str, int],
    bucket_targets: dict[str, dict[str, int]],
) -> float:
    score = 0.0
    for split_name in SPLIT_NAMES:
        projected_total = assigned_total[split_name] + (group["total"] if split_name == candidate_split else 0)
        total_delta = projected_total - split_targets[split_name]
        score += 3.0 * (total_delta * total_delta)
        if projected_total > split_targets[split_name]:
            overflow = projected_total - split_targets[split_name]
            score += 40.0 * (overflow * overflow)

        for bucket in DIFFICULTY_BUCKETS:
            projected_bucket = assigned_buckets[split_name][bucket] + (
                group["bucket_counts"][bucket] if split_name == candidate_split else 0
            )
            bucket_delta = projected_bucket - bucket_targets[bucket][split_name]
            score += 8.0 * (bucket_delta * bucket_delta)
            if projected_bucket > bucket_targets[bucket][split_name]:
                overflow = projected_bucket - bucket_targets[bucket][split_name]
                score += 60.0 * (overflow * overflow)
    return score


def _summarize_split_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "num_samples": len(rows),
        "splits": {},
    }
    for split_name in SPLIT_NAMES:
        split_rows = [row for row in rows if row.get("split") == split_name]
        summary["splits"][split_name] = {
            "num_samples": len(split_rows),
            "difficulty_buckets": {
                bucket: sum(1 for row in split_rows if row.get("difficulty_bucket") == bucket) for bucket in DIFFICULTY_BUCKETS
            },
        }
    return summary


def _build_difficulty_summary(rows: list[dict[str, Any]], discovery_summary: dict[str, Any], fixed_threshold: float) -> dict[str, Any]:
    import numpy as np

    rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_dataset[row["dataset"]].append(row)

    summary: dict[str, Any] = {
        "fixed_threshold": fixed_threshold,
        "matched_pairs": len(rows),
        "discovery": discovery_summary,
        "datasets": {},
    }
    for dataset_name, dataset_rows in sorted(rows_by_dataset.items()):
        summary["datasets"][dataset_name] = {
            "num_samples": len(dataset_rows),
            "difficulty_buckets": {
                bucket: sum(1 for row in dataset_rows if row["difficulty_bucket"] == bucket) for bucket in DIFFICULTY_BUCKETS
            },
            "mean_heuristic_score": round(float(np.mean([float(row["heuristic_score"]) for row in dataset_rows])), 6),
            "mean_baseline_error": round(float(np.mean([float(row["baseline_error"]) for row in dataset_rows])), 6),
            "mean_final_difficulty_score": round(
                float(np.mean([float(row["final_difficulty_score"]) for row in dataset_rows])),
                6,
            ),
            "mean_baseline_fixed_f1": round(float(np.mean([float(row["baseline_fixed_f1"]) for row in dataset_rows])), 6),
            "mean_baseline_fixed_iou": round(float(np.mean([float(row["baseline_fixed_iou"]) for row in dataset_rows])), 6),
        }
    return summary


def _load_pair_arrays(record: PairRecord) -> tuple[Any, Any]:
    import numpy as np

    from PIL import Image

    root = workspace_root()
    image_path = root / record.image_path
    mask_path = root / record.mask_path

    with Image.open(image_path) as image_handle:
        image = image_handle.convert("RGB")
        image_array = np.asarray(image)
        image_size = image.size
    with Image.open(mask_path) as mask_handle:
        mask = mask_handle.convert("L")
        if mask.size != image_size:
            mask = mask.resize(image_size, Image.Resampling.NEAREST)
        mask_binary = (np.asarray(mask) >= 128).astype(np.uint8)
    return image_array, mask_binary


def _visible_files(path: Path) -> list[Path]:
    return sorted(file_path for file_path in path.iterdir() if file_path.is_file() and not file_path.name.startswith("."))


def _canonical_dataset_name(raw_name: str) -> tuple[str, str]:
    lower = raw_name.lower()
    if "masd" in lower:
        return "MASD", "real"
    if "sbvpi" in lower:
        return "SBVPI", "real"
    if "syncroi" in lower or "synthetic" in lower:
        return "SynCROI", "synthetic"
    return raw_name, "unknown"


def _normalise_mask_stem(dataset_name: str, stem: str) -> str:
    if dataset_name == "SBVPI" and stem.endswith("_sclera"):
        return stem[: -len("_sclera")]
    return stem


def _derive_group_id(dataset_name: str, stem: str) -> str:
    if dataset_name == "MASD":
        parts = stem.split("_", 1)
        return parts[0] if parts else stem
    if dataset_name == "SBVPI":
        parts = stem.split("_", 1)
        return parts[0] if parts else stem
    return stem


def _mask_perimeter(mask_binary: Any) -> int:
    import numpy as np

    horizontal = int(np.abs(np.diff(mask_binary, axis=1)).sum())
    vertical = int(np.abs(np.diff(mask_binary, axis=0)).sum())
    border = int(mask_binary[0].sum() + mask_binary[-1].sum() + mask_binary[:, 0].sum() + mask_binary[:, -1].sum())
    return horizontal + vertical + border


def _percentile_scores(values: Iterable[float]) -> Any:
    import numpy as np

    array = np.asarray(list(values), dtype=np.float64)
    if len(array) == 0:
        return np.asarray([], dtype=np.float64)
    if len(array) == 1:
        return np.asarray([0.5], dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    percentiles = np.linspace(0.0, 1.0, num=len(array), endpoint=False, dtype=np.float64)
    percentiles += 0.5 / len(array)
    ranked = np.empty_like(percentiles)
    ranked[order] = percentiles
    return ranked


def _largest_remainder_targets(total: int, ratios: dict[str, float]) -> dict[str, int]:
    items = list(ratios.items())
    raw = [(name, total * ratio) for name, ratio in items]
    floor_targets = {name: int(math.floor(value)) for name, value in raw}
    remainder = total - sum(floor_targets.values())
    ranked = sorted(raw, key=lambda item: (item[1] - math.floor(item[1]), item[0]), reverse=True)
    for name, _ in ranked[:remainder]:
        floor_targets[name] += 1
    return floor_targets


def _validate_split_ratios(ratios: dict[str, float]) -> None:
    total = sum(ratios.values())
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")
    for name, value in ratios.items():
        if value <= 0.0:
            raise ValueError(f"Split ratio for {name} must be > 0, got {value}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def _stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

from PIL import Image

from .pathing import ensure_dir, safe_relpath, workspace_root, write_json


_GROUP_PATTERN = re.compile(r"^(?P<subject>\d+[A-Za-z])(?:[_-].*)?$")


@dataclass(slots=True)
class SampleRecord:
    sample_id: str
    dataset: str
    domain: str
    official_split: str
    public_split: str
    group_id: str
    image_path: str
    mask_path: str
    image_width: int
    image_height: int
    mask_width: int
    mask_height: int
    mask_mode: str
    file_name: str
    stem: str
    is_public: int
    is_private_candidate: int


def discover_stage1_two_class_datasets(datasets_root: Path) -> list[tuple[str, str, Path]]:
    datasets: list[tuple[str, str, Path]] = []
    if not datasets_root.exists():
        return datasets

    for top_level in sorted(p for p in datasets_root.iterdir() if p.is_dir()):
        lower_name = top_level.name.lower()
        if "sip" in lower_name:
            continue

        inner_dirs = [p for p in top_level.iterdir() if p.is_dir()]
        base = inner_dirs[0] if len(inner_dirs) == 1 else top_level
        train_images = base / "Training" / "Images"
        train_masks = base / "Training" / "Masks"
        if not (train_images.exists() and train_masks.exists()):
            continue

        dataset_name, domain = canonical_dataset_name(top_level.name)
        datasets.append((dataset_name, domain, base))

    return datasets


def canonical_dataset_name(raw_name: str) -> tuple[str, str]:
    lower = raw_name.lower()
    if "sbvpi" in lower:
        return "SBVPI", "real"
    if "synthetic" in lower:
        return "Synthetic", "synthetic"
    if "masd" in lower:
        return "MASD", "real"
    return raw_name, "unknown"


def derive_group_id(dataset_name: str, stem: str) -> str:
    if dataset_name.upper() in {"SBVPI", "MASD"}:
        match = _GROUP_PATTERN.match(stem)
        if match:
            return match.group("subject")
    return stem


def discover_records(datasets_root: Path) -> list[SampleRecord]:
    root = workspace_root()
    records: list[SampleRecord] = []
    for dataset_name, domain, base in discover_stage1_two_class_datasets(datasets_root):
        for official_split in ("Training", "Validation"):
            image_dir = base / official_split / "Images"
            mask_dir = base / official_split / "Masks"
            if not image_dir.exists() or not mask_dir.exists():
                continue

            image_files = sorted(p for p in image_dir.glob("*") if p.is_file())
            if not image_files:
                continue

            sample_mask_path = mask_dir / image_files[0].name
            with Image.open(image_files[0]) as sample_image, Image.open(sample_mask_path) as sample_mask:
                image_width, image_height = sample_image.width, sample_image.height
                mask_width, mask_height = sample_mask.width, sample_mask.height
                mask_mode = sample_mask.mode

            for image_path in image_files:
                mask_path = mask_dir / image_path.name
                if not mask_path.exists():
                    continue
                sample_id = f"{dataset_name}:{official_split}:{image_path.stem}"
                records.append(
                    SampleRecord(
                        sample_id=sample_id,
                        dataset=dataset_name,
                        domain=domain,
                        official_split=official_split,
                        public_split="private_candidate" if official_split == "Validation" else "unassigned",
                        group_id=derive_group_id(dataset_name, image_path.stem),
                        image_path=safe_relpath(image_path, root),
                        mask_path=safe_relpath(mask_path, root),
                        image_width=image_width,
                        image_height=image_height,
                        mask_width=mask_width,
                        mask_height=mask_height,
                        mask_mode=mask_mode,
                        file_name=image_path.name,
                        stem=image_path.stem,
                        is_public=1 if official_split == "Training" else 0,
                        is_private_candidate=1 if official_split == "Validation" else 0,
                    )
                )
    return records


def assign_public_splits(records: Iterable[SampleRecord], val_ratio: float = 0.1, seed: int = 2026) -> list[SampleRecord]:
    training_records = [record for record in records if record.official_split == "Training"]
    by_dataset: dict[str, dict[str, list[SampleRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in training_records:
        by_dataset[record.dataset][record.group_id].append(record)

    assigned: list[SampleRecord] = []
    for dataset_name, groups in by_dataset.items():
        group_ids = sorted(groups.keys(), key=lambda gid: _stable_hash(f"{seed}:{dataset_name}:{gid}"))
        total_samples = sum(len(groups[group_id]) for group_id in group_ids)
        target_val = max(1, round(total_samples * val_ratio)) if total_samples > 1 else 0
        val_count = 0

        for index, group_id in enumerate(group_ids):
            group_records = groups[group_id]
            remaining_groups = len(group_ids) - index - 1
            remaining_target = target_val - val_count
            choose_val = False
            if remaining_target > 0:
                if val_count + len(group_records) <= target_val:
                    choose_val = True
                elif val_count == 0:
                    choose_val = True
                elif remaining_groups == 0 and val_count < target_val:
                    choose_val = True

            public_split = "public_val" if choose_val else "public_train"
            if choose_val:
                val_count += len(group_records)

            for record in group_records:
                record.public_split = public_split
                assigned.append(record)

    private_candidates = [record for record in records if record.official_split != "Training"]
    return sorted(assigned + private_candidates, key=lambda row: row.sample_id)


def write_catalog(records: Iterable[SampleRecord], output_csv: Path, output_json: Path) -> None:
    rows = [asdict(record) for record in records]
    ensure_dir(output_csv.parent)
    fieldnames = list(SampleRecord.__annotations__.keys())
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_records(records)
    write_json(output_json, summary)


def write_split_manifests(records: Iterable[SampleRecord], output_dir: Path) -> dict[str, Path]:
    ensure_dir(output_dir)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        if record.public_split not in {"public_train", "public_val"}:
            continue
        grouped[record.public_split].append(asdict(record))

    outputs: dict[str, Path] = {}
    fieldnames = list(SampleRecord.__annotations__.keys())
    for split_name, rows in grouped.items():
        output_path = output_dir / f"{split_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: row["sample_id"]))
        outputs[split_name] = output_path
    return outputs


def summarize_records(records: Iterable[SampleRecord]) -> dict[str, object]:
    rows = list(records)
    summary: dict[str, object] = {
        "total_records": len(rows),
        "datasets": {},
    }
    datasets: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for record in rows:
        datasets[record.dataset][record.official_split] += 1
        datasets[record.dataset][record.public_split] += 1

    for dataset, counts in sorted(datasets.items()):
        summary["datasets"][dataset] = dict(sorted(counts.items()))
    return summary


def bootstrap_stage1_manifests(
    datasets_root: Path,
    output_dir: Path,
    catalog_csv_name: str = "catalog.csv",
    catalog_json_name: str = "catalog_summary.json",
    val_ratio: float = 0.1,
    seed: int = 2026,
) -> dict[str, Path]:
    raw_records = discover_records(datasets_root)
    assigned_records = assign_public_splits(raw_records, val_ratio=val_ratio, seed=seed)

    catalog_csv = output_dir / catalog_csv_name
    catalog_json = output_dir / catalog_json_name
    write_catalog(assigned_records, catalog_csv, catalog_json)
    split_paths = write_split_manifests(assigned_records, output_dir)
    split_paths["catalog"] = catalog_csv
    split_paths["catalog_summary"] = catalog_json
    return split_paths


def _stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()

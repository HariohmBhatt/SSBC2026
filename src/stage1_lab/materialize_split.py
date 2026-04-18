from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from .pathing import ensure_dir, resolve_path, safe_relpath, workspace_root, write_json

SPLITS = ("train", "val", "test")


def materialize_split_dataset(
    split_csv: Path,
    output_dir: Path,
    dataset_dir_name: str = "dataset_70_15_15",
) -> dict[str, str]:
    rows = _read_csv(split_csv)
    if not rows:
        raise ValueError(f"No rows found in split CSV: {split_csv}")

    root = workspace_root()
    materialized_root = ensure_dir(output_dir / dataset_dir_name)
    rows_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        split_name = row.get("split", "")
        if split_name not in SPLITS:
            raise ValueError(f"Unexpected split '{split_name}' in {split_csv}")
        rows_by_split[split_name].append(row)

    manifest_outputs: dict[str, str] = {}
    summary: dict[str, Any] = {
        "source_split_csv": str(split_csv),
        "materialized_root": str(materialized_root),
        "splits": {},
    }

    for split_name in SPLITS:
        split_rows = sorted(rows_by_split.get(split_name, []), key=lambda row: (row["dataset"], row["sample_id"]))
        images_dir = ensure_dir(materialized_root / split_name / "Images")
        masks_dir = ensure_dir(materialized_root / split_name / "Masks")
        manifest_rows: list[dict[str, Any]] = []

        for index, row in enumerate(split_rows, start=1):
            source_image_path = _resolve_existing_path(row.get("image_path"), root)
            source_mask_path = _resolve_existing_path(row.get("mask_path"), root)
            if source_image_path is None or not source_image_path.exists():
                raise FileNotFoundError(f"Missing source image: {row.get('image_path')}")
            if source_mask_path is None or not source_mask_path.exists():
                raise FileNotFoundError(f"Missing source mask: {row.get('mask_path')}")

            dataset_name = row["dataset"]
            difficulty_score_100 = max(0, min(100, round(float(row["final_difficulty_score"]) * 100.0)))
            base_name = f"{dataset_name}_{index:06d}_{difficulty_score_100}"

            image_ext = source_image_path.suffix.lower()
            renamed_image_name = f"{base_name}{image_ext}"
            renamed_mask_name = f"{base_name}.png"

            target_image_path = images_dir / renamed_image_name
            target_mask_path = masks_dir / renamed_mask_name

            shutil.copy2(source_image_path, target_image_path)
            shutil.copy2(source_mask_path, target_mask_path)

            manifest_row = dict(row)
            manifest_row.update(
                {
                    "difficulty_score_100": difficulty_score_100,
                    "source_image_path": row["image_path"],
                    "source_mask_path": row["mask_path"],
                    "renamed_image_name": renamed_image_name,
                    "renamed_mask_name": renamed_mask_name,
                    "renamed_image_path": safe_relpath(target_image_path, root),
                    "renamed_mask_path": safe_relpath(target_mask_path, root),
                }
            )
            manifest_rows.append(manifest_row)

        manifest_path = output_dir / f"{split_name}.csv"
        _write_csv(manifest_path, manifest_rows)
        manifest_outputs[f"{split_name}_csv"] = str(manifest_path)
        summary["splits"][split_name] = {
            "num_samples": len(manifest_rows),
            "images_dir": str(images_dir),
            "masks_dir": str(masks_dir),
        }

    summary_path = output_dir / "materialized_split_summary.json"
    write_json(summary_path, summary)
    manifest_outputs["summary_json"] = str(summary_path)
    manifest_outputs["dataset_root"] = str(materialized_root)
    return manifest_outputs


def _resolve_existing_path(path_str: str | None, root: Path) -> Path | None:
    resolved = resolve_path(path_str, root)
    if resolved is not None and resolved.exists():
        return resolved
    return None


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

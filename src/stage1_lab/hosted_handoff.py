from __future__ import annotations

import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .pathing import ensure_dir, resolve_path, safe_relpath, workspace_root, write_json

SPLITS = ("train", "val", "test")


def build_hosted_training_handoff(
    dataset_split_dir: Path,
    domain_analysis_dir: Path,
    output_dir: Path,
) -> dict[str, str]:
    root = workspace_root()
    train_rows = _read_csv(dataset_split_dir / "train.csv")
    val_rows = _read_csv(dataset_split_dir / "val.csv")
    test_rows = _read_csv(dataset_split_dir / "test.csv")
    all_rows = train_rows + val_rows + test_rows
    if not all_rows:
        raise ValueError("No split rows found for hosted handoff generation")

    handoff_root = ensure_dir(output_dir)
    manifests_dir = ensure_dir(handoff_root / "manifests")
    summaries_dir = ensure_dir(handoff_root / "summaries")

    exact_split_paths = {
        "exact_train_csv": _write_manifest(manifests_dir / "exact_train.csv", train_rows),
        "exact_val_csv": _write_manifest(manifests_dir / "exact_val.csv", val_rows),
        "exact_test_csv": _write_manifest(manifests_dir / "exact_test.csv", test_rows),
    }

    strategy_manifests = {
        "phase1_pretrain_train_synthetic_csv": _write_manifest(
            manifests_dir / "phase1_pretrain_train_synthetic.csv",
            [row for row in train_rows if row["domain"] == "synthetic"],
        ),
        "phase1_pretrain_val_synthetic_csv": _write_manifest(
            manifests_dir / "phase1_pretrain_val_synthetic.csv",
            [row for row in val_rows if row["domain"] == "synthetic"],
        ),
        "phase1_shadow_val_real_csv": _write_manifest(
            manifests_dir / "phase1_shadow_val_real.csv",
            [row for row in val_rows if row["domain"] == "real"],
        ),
        "phase2_finetune_train_real_csv": _write_manifest(
            manifests_dir / "phase2_finetune_train_real.csv",
            [row for row in train_rows if row["domain"] == "real"],
        ),
        "phase2_finetune_val_real_csv": _write_manifest(
            manifests_dir / "phase2_finetune_val_real.csv",
            [row for row in val_rows if row["domain"] == "real"],
        ),
        "final_test_all_csv": _write_manifest(manifests_dir / "final_test_all.csv", test_rows),
        "final_test_real_csv": _write_manifest(
            manifests_dir / "final_test_real.csv",
            [row for row in test_rows if row["domain"] == "real"],
        ),
        "final_test_synthetic_csv": _write_manifest(
            manifests_dir / "final_test_synthetic.csv",
            [row for row in test_rows if row["domain"] == "synthetic"],
        ),
        "final_test_masd_csv": _write_manifest(
            manifests_dir / "final_test_masd.csv",
            [row for row in test_rows if row["dataset"] == "MASD"],
        ),
        "final_test_sbvpi_csv": _write_manifest(
            manifests_dir / "final_test_sbvpi.csv",
            [row for row in test_rows if row["dataset"] == "SBVPI"],
        ),
    }

    copied_summaries = {}
    summary_files = [
        dataset_split_dir / "split_summary.json",
        dataset_split_dir / "materialized_split_summary.json",
        dataset_split_dir / "difficulty_summary.json",
        domain_analysis_dir / "real_vs_synthetic_report.md",
        domain_analysis_dir / "real_vs_synthetic_summary.csv",
        domain_analysis_dir / "real_vs_synthetic_overview.json",
    ]
    for source in summary_files:
        if source.exists():
            target = summaries_dir / source.name
            shutil.copy2(source, target)
            copied_summaries[source.stem] = str(target)

    strategy_doc_path = handoff_root / "HOSTED_TRAINING_STRATEGY.md"
    strategy_doc_path.write_text(_build_strategy_doc(all_rows), encoding="utf-8")

    overview = {
        "handoff_root": str(handoff_root),
        "strategy_doc": str(strategy_doc_path),
        "exact_split_manifests": exact_split_paths,
        "strategy_manifests": strategy_manifests,
        "copied_summaries": copied_summaries,
    }
    overview_path = handoff_root / "handoff_overview.json"
    write_json(overview_path, overview)

    outputs = {
        "strategy_doc": str(strategy_doc_path),
        "handoff_overview_json": str(overview_path),
        **exact_split_paths,
        **strategy_manifests,
        "handoff_root": str(handoff_root),
    }
    return outputs


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> str:
    payload = [_project_row(row) for row in rows]
    _write_csv(path, payload)
    return str(path)


def _project_row(row: dict[str, str]) -> dict[str, Any]:
    repo_image_path = row.get("renamed_image_path") or row.get("image_path", "")
    repo_mask_path = row.get("renamed_mask_path") or row.get("mask_path", "")
    dataset_root_relative_image_path = _dataset_root_relative_path(repo_image_path)
    dataset_root_relative_mask_path = _dataset_root_relative_path(repo_mask_path)
    return {
        "sample_id": row.get("sample_id", ""),
        "dataset": row.get("dataset", ""),
        "domain": row.get("domain", ""),
        "group_id": row.get("group_id", ""),
        "split": row.get("split", ""),
        "difficulty_bucket": row.get("difficulty_bucket", ""),
        "difficulty_score_100": row.get("difficulty_score_100", ""),
        "final_difficulty_score": row.get("final_difficulty_score", ""),
        "repo_relative_image_path": repo_image_path,
        "repo_relative_mask_path": repo_mask_path,
        "dataset_root_relative_image_path": dataset_root_relative_image_path,
        "dataset_root_relative_mask_path": dataset_root_relative_mask_path,
        "renamed_image_name": row.get("renamed_image_name", ""),
        "renamed_mask_name": row.get("renamed_mask_name", ""),
    }


def _dataset_root_relative_path(path_str: str) -> str:
    marker = "dataset_70_15_15/"
    normalised = path_str.replace("\\", "/")
    marker_index = normalised.find(marker)
    if marker_index >= 0:
        return normalised[marker_index + len(marker) :]
    return normalised


def _build_strategy_doc(rows: list[dict[str, str]]) -> str:
    split_domain_counts: dict[tuple[str, str], int] = Counter((row["split"], row["domain"]) for row in rows)
    split_dataset_counts: dict[tuple[str, str], int] = Counter((row["split"], row["dataset"]) for row in rows)
    dataset_counts: dict[str, int] = Counter(row["dataset"] for row in rows)
    domain_counts: dict[str, int] = Counter(row["domain"] for row in rows)

    total = len(rows)
    real_count = domain_counts.get("real", 0)
    synthetic_count = domain_counts.get("synthetic", 0)

    lines = [
        "# Hosted Training Strategy",
        "",
        "## Decision",
        "",
        "Use a two-phase training strategy:",
        "",
        "1. Phase 1 warm start on synthetic training data only.",
        "2. Phase 2 fine-tune on real training data only.",
        "3. Select checkpoints using real validation only.",
        "4. Report final results on the untouched test split, with separate metrics for MASD and SBVPI inside the real domain.",
        "",
        "This decision is hardcoded from the current statistical analysis.",
        "",
        "## Why This Strategy",
        "",
        f"- Total usable samples: `{total}`",
        f"- Real samples: `{real_count}`",
        f"- Synthetic samples: `{synthetic_count}`",
        "- Synthetic data is the majority of the corpus, so naive mixed training would be dominated by synthetic appearance.",
        "- The real-vs-synthetic analysis showed a large domain gap in sclera/background contrast, brightness, and proxy segmentation quality.",
        "- MASD and SBVPI are not equally difficult, so real-domain evaluation must remain per-dataset and not only aggregated.",
        "",
        "## Exact Splits To Use",
        "",
        f"- `exact_train.csv`: `{sum(1 for row in rows if row['split'] == 'train')}` samples",
        f"- `exact_val.csv`: `{sum(1 for row in rows if row['split'] == 'val')}` samples",
        f"- `exact_test.csv`: `{sum(1 for row in rows if row['split'] == 'test')}` samples",
        "",
        "Per split by domain:",
        f"- train: real `{split_domain_counts.get(('train', 'real'), 0)}`, synthetic `{split_domain_counts.get(('train', 'synthetic'), 0)}`",
        f"- val: real `{split_domain_counts.get(('val', 'real'), 0)}`, synthetic `{split_domain_counts.get(('val', 'synthetic'), 0)}`",
        f"- test: real `{split_domain_counts.get(('test', 'real'), 0)}`, synthetic `{split_domain_counts.get(('test', 'synthetic'), 0)}`",
        "",
        "Per split by dataset:",
        f"- train: MASD `{split_dataset_counts.get(('train', 'MASD'), 0)}`, SBVPI `{split_dataset_counts.get(('train', 'SBVPI'), 0)}`, SynCROI `{split_dataset_counts.get(('train', 'SynCROI'), 0)}`",
        f"- val: MASD `{split_dataset_counts.get(('val', 'MASD'), 0)}`, SBVPI `{split_dataset_counts.get(('val', 'SBVPI'), 0)}`, SynCROI `{split_dataset_counts.get(('val', 'SynCROI'), 0)}`",
        f"- test: MASD `{split_dataset_counts.get(('test', 'MASD'), 0)}`, SBVPI `{split_dataset_counts.get(('test', 'SBVPI'), 0)}`, SynCROI `{split_dataset_counts.get(('test', 'SynCROI'), 0)}`",
        "",
        "## Phase Manifests",
        "",
        "Use these exact manifests:",
        "",
        f"- Phase 1 train: `manifests/phase1_pretrain_train_synthetic.csv` (`{split_domain_counts.get(('train', 'synthetic'), 0)}` samples)",
        f"- Phase 1 synthetic validation: `manifests/phase1_pretrain_val_synthetic.csv` (`{split_domain_counts.get(('val', 'synthetic'), 0)}` samples)",
        f"- Phase 1 shadow real validation: `manifests/phase1_shadow_val_real.csv` (`{split_domain_counts.get(('val', 'real'), 0)}` samples)",
        f"- Phase 2 fine-tune train: `manifests/phase2_finetune_train_real.csv` (`{split_domain_counts.get(('train', 'real'), 0)}` samples)",
        f"- Phase 2 fine-tune validation: `manifests/phase2_finetune_val_real.csv` (`{split_domain_counts.get(('val', 'real'), 0)}` samples)",
        f"- Final test all: `manifests/final_test_all.csv` (`{sum(1 for row in rows if row['split'] == 'test')}` samples)",
        f"- Final test real: `manifests/final_test_real.csv` (`{split_domain_counts.get(('test', 'real'), 0)}` samples)",
        f"- Final test synthetic: `manifests/final_test_synthetic.csv` (`{split_domain_counts.get(('test', 'synthetic'), 0)}` samples)",
        f"- Final test MASD: `manifests/final_test_masd.csv` (`{split_dataset_counts.get(('test', 'MASD'), 0)}` samples)",
        f"- Final test SBVPI: `manifests/final_test_sbvpi.csv` (`{split_dataset_counts.get(('test', 'SBVPI'), 0)}` samples)",
        "",
        "## Hosted Environment Layout",
        "",
        "Expected layout after copying the actual materialized dataset and this handoff bundle to the GPU machine:",
        "",
        "```text",
        "workspace/",
        "├── dataset_70_15_15/",
        "│   ├── train/",
        "│   ├── val/",
        "│   └── test/",
        "└── hosted_training_handoff/",
        "    ├── HOSTED_TRAINING_STRATEGY.md",
        "    ├── manifests/",
        "    └── summaries/",
        "```",
        "",
        "The manifests include:",
        "- `dataset_root_relative_image_path`",
        "- `dataset_root_relative_mask_path`",
        "",
        "Use those columns with `dataset_70_15_15/` as the dataset root on the hosted machine.",
        "",
        "## Training Rules",
        "",
        "- Do not use synthetic validation to choose the final model.",
        "- Do not merge real and synthetic validation into one model-selection score.",
        "- Keep MASD and SBVPI metrics separate in every evaluation report.",
        "- If you later add mixed training, rebalance sampling explicitly so SynCROI does not dominate batches by raw count.",
        "",
        "## Minimal Execution Order",
        "",
        "1. Pretrain on `phase1_pretrain_train_synthetic.csv`.",
        "2. Monitor both `phase1_pretrain_val_synthetic.csv` and `phase1_shadow_val_real.csv` during warm start.",
        "3. Fine-tune from the warm-start checkpoint on `phase2_finetune_train_real.csv`.",
        "4. Select checkpoints only from `phase2_finetune_val_real.csv`.",
        "5. Run final evaluation on `final_test_all.csv`, then break out results for `final_test_masd.csv` and `final_test_sbvpi.csv`.",
        "",
        "Example commands with the bundled `train.py`:",
        "",
        "```bash",
        "python train.py \\",
        "  --dataset-root dataset_70_15_15 \\",
        "  --train-manifest hosted_training_handoff/manifests/phase1_pretrain_train_synthetic.csv \\",
        "  --val-manifest hosted_training_handoff/manifests/phase1_pretrain_val_synthetic.csv \\",
        "  --test-manifest hosted_training_handoff/manifests/phase1_shadow_val_real.csv \\",
        "  --output-dir runs/phase1_pretrain \\",
        "  --phase-name phase1_pretrain",
        "```",
        "",
        "```bash",
        "python train.py \\",
        "  --dataset-root dataset_70_15_15 \\",
        "  --train-manifest hosted_training_handoff/manifests/phase2_finetune_train_real.csv \\",
        "  --val-manifest hosted_training_handoff/manifests/phase2_finetune_val_real.csv \\",
        "  --test-manifest hosted_training_handoff/manifests/final_test_real.csv \\",
        "  --output-dir runs/phase2_finetune \\",
        "  --phase-name phase2_finetune",
        "```",
        "",
        "## Bundle Contents",
        "",
        "- This strategy document",
        "- Exact split manifests",
        "- Phase-specific manifests",
        "- Split summaries",
        "- Domain analysis report and final summary CSV",
        "- Minimal manifest-driven `train.py`",
    ]
    return "\n".join(lines) + "\n"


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

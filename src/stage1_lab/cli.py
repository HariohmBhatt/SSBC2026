from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .data import bootstrap_stage1_manifests
from .difficulty import generate_balanced_split_manifest, score_dataset_difficulty
from .evaluation import run_prediction_job
from .orchestration import load_orchestrator_config, render_prompt, run_once, save_prompt
from .pathing import resolve_path, workspace_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SSBC 2026 Stage 1 lab CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    bootstrap = subparsers.add_parser("bootstrap-stage1", help="Scan datasets and write Stage 1 public manifests")
    bootstrap.add_argument("--datasets-root", default="DATASETS", help="Path to datasets root")
    bootstrap.add_argument("--output-dir", default="manifests/stage1", help="Where to write the catalog and manifests")
    bootstrap.add_argument("--val-ratio", type=float, default=0.1, help="Public validation ratio from training data")
    bootstrap.add_argument("--seed", type=int, default=2026, help="Deterministic split seed")

    score = subparsers.add_parser("score-difficulty", help="Score difficulty for the T1 Training dataset layout")
    score.add_argument("--datasets-root", default="DATASETS", help="Path to datasets root")
    score.add_argument("--output-dir", default="artifacts/dataset_split", help="Where to write scoring CSV and JSON outputs")
    score.add_argument("--fixed-threshold", type=float, default=0.5, help="Fixed threshold for the heuristic baseline")

    split = subparsers.add_parser("generate-balanced-split", help="Create a group-aware 70/15/15 split CSV from difficulty scores")
    split.add_argument("--scores-csv", default="artifacts/dataset_split/image_difficulty_scores.csv", help="Difficulty scores CSV")
    split.add_argument("--output-dir", default="artifacts/dataset_split", help="Where to write split CSV and JSON outputs")
    split.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio")
    split.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    split.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio")
    split.add_argument("--seed", type=int, default=2026, help="Deterministic split seed")

    prompt = subparsers.add_parser("render-agent-prompt", help="Render the copy-paste Stage 1 research prompt")
    prompt.add_argument("--config", default="configs/stage1/orchestrator.example.yaml", help="Orchestrator config path")
    prompt.add_argument("--output", default="prompts/generated/stage1_research_prompt.md", help="Prompt output path")
    prompt.add_argument("--max-history", type=int, default=6, help="How many recent leaderboard rows to include")

    run = subparsers.add_parser("run-once", help="Plan and optionally execute one orchestration step")
    run.add_argument("--config", default="configs/stage1/orchestrator.example.yaml", help="Orchestrator config path")
    run.add_argument("--dry-run", action="store_true", help="Write the plan without executing train/eval commands")

    predict = subparsers.add_parser("predict", help="Run the detailed evaluation pipeline")
    predict.add_argument("--manifest", required=True, help="CSV manifest with image_path and optional mask_path")
    predict.add_argument("--output-dir", required=True, help="Output directory for masks and reports")
    predict.add_argument("--backend", default="heuristic", choices=["heuristic", "python_module", "torchscript"], help="Inference backend")
    predict.add_argument("--checkpoint-path", default="", help="Optional checkpoint path")
    predict.add_argument("--module-name", default="", help="Module for backend=python_module")
    predict.add_argument("--device", default="cpu", help="Inference device")
    predict.add_argument("--fixed-threshold", type=float, default=0.5, help="Binarisation threshold")
    predict.add_argument("--output-width", type=int, default=400, help="Output width")
    predict.add_argument("--output-height", type=int, default=300, help="Output height")
    predict.add_argument("--submission-training-label", default="", help="Optional submission tree label, e.g. Mixed or Synthetic")
    predict.add_argument("--experiment-name", default="stage1_run", help="Experiment name for reports")
    predict.add_argument("--no-save-pngs", action="store_true", help="Skip writing prediction PNGs")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "bootstrap-stage1":
        outputs = bootstrap_stage1_manifests(
            datasets_root=resolve_path(args.datasets_root) or workspace_root() / "DATASETS",
            output_dir=resolve_path(args.output_dir) or workspace_root() / "manifests" / "stage1",
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))
        return 0

    if args.command == "score-difficulty":
        outputs = score_dataset_difficulty(
            datasets_root=resolve_path(args.datasets_root) or workspace_root() / "DATASETS",
            output_dir=resolve_path(args.output_dir) or workspace_root() / "artifacts" / "dataset_split",
            fixed_threshold=args.fixed_threshold,
        )
        print(json.dumps(outputs, indent=2))
        return 0

    if args.command == "generate-balanced-split":
        outputs = generate_balanced_split_manifest(
            scores_csv=resolve_path(args.scores_csv) or workspace_root() / "artifacts" / "dataset_split" / "image_difficulty_scores.csv",
            output_dir=resolve_path(args.output_dir) or workspace_root() / "artifacts" / "dataset_split",
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        print(json.dumps(outputs, indent=2))
        return 0

    if args.command == "render-agent-prompt":
        config_path = resolve_path(args.config) or workspace_root() / "configs" / "stage1" / "orchestrator.example.yaml"
        config = load_orchestrator_config(config_path)
        prompt_text = render_prompt(config, config_path, max_history=args.max_history)
        output_path = resolve_path(args.output) or workspace_root() / "prompts" / "generated" / "stage1_research_prompt.md"
        save_prompt(prompt_text, output_path)
        print(str(output_path))
        return 0

    if args.command == "run-once":
        config_path = resolve_path(args.config) or workspace_root() / "configs" / "stage1" / "orchestrator.example.yaml"
        config = load_orchestrator_config(config_path)
        summary = run_once(config, config_path, dry_run=args.dry_run)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "predict":
        summary = run_prediction_job(
            manifest_path=resolve_path(args.manifest) or Path(args.manifest),
            output_dir=resolve_path(args.output_dir) or Path(args.output_dir),
            backend=args.backend,
            checkpoint_path=args.checkpoint_path or None,
            module_name=args.module_name or None,
            device=args.device,
            fixed_threshold=args.fixed_threshold,
            output_size=(args.output_width, args.output_height),
            save_pngs=not args.no_save_pngs,
            submission_training_label=args.submission_training_label or None,
            experiment_name=args.experiment_name,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    parser.error(f"Unhandled command: {args.command}")
    return 2

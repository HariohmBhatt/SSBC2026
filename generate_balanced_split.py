import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import argparse
import json

from stage1_lab.difficulty import generate_balanced_split_manifest
from stage1_lab.pathing import resolve_path, workspace_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a balanced split manifest from difficulty scores")
    parser.add_argument("--scores-csv", default="artifacts/dataset_split/image_difficulty_scores.csv", help="Difficulty scores CSV")
    parser.add_argument("--output-dir", default="artifacts/dataset_split", help="Where to write split CSV and JSON outputs")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic split seed")
    args = parser.parse_args()

    outputs = generate_balanced_split_manifest(
        scores_csv=resolve_path(args.scores_csv) or workspace_root() / "artifacts" / "dataset_split" / "image_difficulty_scores.csv",
        output_dir=resolve_path(args.output_dir) or workspace_root() / "artifacts" / "dataset_split",
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(outputs, indent=2))
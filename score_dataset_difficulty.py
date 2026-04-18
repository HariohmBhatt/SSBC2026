import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import argparse
import json

from stage1_lab.difficulty import score_dataset_difficulty
from stage1_lab.pathing import resolve_path, workspace_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score difficulty for the T1 Training dataset layout")
    parser.add_argument("--datasets-root", default="DATASETS", help="Path to datasets root")
    parser.add_argument("--output-dir", default="artifacts/dataset_split", help="Where to write scoring CSV and JSON outputs")
    parser.add_argument("--fixed-threshold", type=float, default=0.5, help="Fixed threshold for the heuristic baseline")
    args = parser.parse_args()

    outputs = score_dataset_difficulty(
        datasets_root=resolve_path(args.datasets_root) or workspace_root() / "DATASETS",
        output_dir=resolve_path(args.output_dir) or workspace_root() / "artifacts" / "dataset_split",
        fixed_threshold=args.fixed_threshold,
    )
    print(json.dumps(outputs, indent=2))

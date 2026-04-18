import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stage1_lab.domain_analysis import analyze_real_vs_synthetic
from stage1_lab.pathing import resolve_path, workspace_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze real vs synthetic dataset statistics")
    parser.add_argument(
        "--split-csv",
        default="artifacts/dataset_split/split_assignments_70_15_15.csv",
        help="Split assignments CSV with metrics and domain labels",
    )
    parser.add_argument(
        "--difficulty-summary-json",
        default="artifacts/dataset_split/difficulty_summary.json",
        help="Difficulty summary JSON with pairing and discovery metadata",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/domain_analysis",
        help="Where to write the final summary CSV and report",
    )
    args = parser.parse_args()

    outputs = analyze_real_vs_synthetic(
        split_csv=resolve_path(args.split_csv) or workspace_root() / "artifacts" / "dataset_split" / "split_assignments_70_15_15.csv",
        difficulty_summary_json=resolve_path(args.difficulty_summary_json) or workspace_root() / "artifacts" / "dataset_split" / "difficulty_summary.json",
        output_dir=resolve_path(args.output_dir) or workspace_root() / "artifacts" / "domain_analysis",
    )
    print(json.dumps(outputs, indent=2))

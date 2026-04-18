import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stage1_lab.materialize_split import materialize_split_dataset
from stage1_lab.pathing import resolve_path, workspace_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Materialize split CSVs into renamed image and mask folders")
    parser.add_argument("--split-csv", default="artifacts/dataset_split/split_assignments_70_15_15.csv", help="Exact split CSV")
    parser.add_argument("--output-dir", default="artifacts/dataset_split", help="Where to write split CSVs and copied files")
    parser.add_argument("--dataset-dir-name", default="dataset_70_15_15", help="Name of the output dataset folder")
    args = parser.parse_args()

    outputs = materialize_split_dataset(
        split_csv=resolve_path(args.split_csv) or workspace_root() / "artifacts" / "dataset_split" / "split_assignments_70_15_15.csv",
        output_dir=resolve_path(args.output_dir) or workspace_root() / "artifacts" / "dataset_split",
        dataset_dir_name=args.dataset_dir_name,
    )
    print(json.dumps(outputs, indent=2))

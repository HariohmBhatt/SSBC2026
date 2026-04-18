import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stage1_lab.hosted_handoff import build_hosted_training_handoff
from stage1_lab.pathing import resolve_path, workspace_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a hosted GPU training handoff bundle")
    parser.add_argument("--dataset-split-dir", default="artifacts/dataset_split", help="Directory containing train.csv, val.csv, and test.csv")
    parser.add_argument("--domain-analysis-dir", default="artifacts/domain_analysis", help="Directory containing real-vs-synthetic analysis outputs")
    parser.add_argument("--output-dir", default="artifacts/hosted_training_handoff", help="Where to write the hosted handoff bundle")
    args = parser.parse_args()

    outputs = build_hosted_training_handoff(
        dataset_split_dir=resolve_path(args.dataset_split_dir) or workspace_root() / "artifacts" / "dataset_split",
        domain_analysis_dir=resolve_path(args.domain_analysis_dir) or workspace_root() / "artifacts" / "domain_analysis",
        output_dir=resolve_path(args.output_dir) or workspace_root() / "artifacts" / "hosted_training_handoff",
    )
    print(json.dumps(outputs, indent=2))

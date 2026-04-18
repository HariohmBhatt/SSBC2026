import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stage1_lab.latex_report import build_latex_domain_strategy_report
from stage1_lab.pathing import resolve_path, workspace_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build LaTeX report assets from existing domain-analysis artifacts")
    parser.add_argument("--domain-analysis-dir", default="artifacts/domain_analysis", help="Directory containing domain analysis artifacts")
    parser.add_argument("--dataset-split-dir", default="artifacts/dataset_split", help="Directory containing split artifacts")
    parser.add_argument("--hosted-handoff-dir", default="artifacts/hosted_training_handoff", help="Directory containing hosted strategy notes")
    parser.add_argument(
        "--output-tex",
        default="artifacts/domain_analysis/real_vs_synthetic_training_strategy_report.tex",
        help="Destination TeX path",
    )
    args = parser.parse_args()

    outputs = build_latex_domain_strategy_report(
        domain_analysis_dir=resolve_path(args.domain_analysis_dir) or workspace_root() / "artifacts" / "domain_analysis",
        dataset_split_dir=resolve_path(args.dataset_split_dir) or workspace_root() / "artifacts" / "dataset_split",
        hosted_handoff_dir=resolve_path(args.hosted_handoff_dir) or workspace_root() / "artifacts" / "hosted_training_handoff",
        tex_path=resolve_path(args.output_tex) or workspace_root() / "artifacts" / "domain_analysis" / "real_vs_synthetic_training_strategy_report.tex",
    )
    print(json.dumps(outputs, indent=2))

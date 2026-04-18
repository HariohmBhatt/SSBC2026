from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one zip with dataset, handoff bundle, and train.py")
    parser.add_argument("--dataset-dir", default="artifacts/dataset_split/dataset_70_15_15", help="Materialized dataset directory")
    parser.add_argument("--handoff-dir", default="artifacts/hosted_training_handoff", help="Hosted handoff directory")
    parser.add_argument("--train-script", default="train.py", help="Train script path")
    parser.add_argument("--requirements-file", default="requirements_hosted_train.txt", help="Hosted training requirements file")
    parser.add_argument("--output-zip", default="artifacts/full_hosted_training_package.zip", help="Destination zip file")
    parser.add_argument("--package-root", default="hosted_training_package", help="Root folder name inside the zip")
    return parser.parse_args()


def add_path(zf: zipfile.ZipFile, source: Path, arc_base: str) -> None:
    if source.is_file():
        zf.write(source, arc_base)
        return
    for path in source.rglob("*"):
        if path.is_file():
            rel = path.relative_to(source)
            zf.write(path, f"{arc_base}/{rel.as_posix()}")


def main() -> int:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    handoff_dir = Path(args.handoff_dir).resolve()
    train_script = Path(args.train_script).resolve()
    requirements_file = Path(args.requirements_file).resolve()
    output_zip = Path(args.output_zip).resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    if output_zip.exists():
        output_zip.unlink()

    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        add_path(zf, dataset_dir, f"{args.package_root}/dataset_70_15_15")
        add_path(zf, handoff_dir, f"{args.package_root}/hosted_training_handoff")
        add_path(zf, train_script, f"{args.package_root}/train.py")
        add_path(zf, requirements_file, f"{args.package_root}/requirements_hosted_train.txt")

    summary = {
        "output_zip": str(output_zip),
        "dataset_dir": str(dataset_dir),
        "handoff_dir": str(handoff_dir),
        "train_script": str(train_script),
        "requirements_file": str(requirements_file),
        "package_root": args.package_root,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

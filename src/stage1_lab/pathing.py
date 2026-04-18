from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_path(path_str: str | Path | None, base_dir: Path | None = None) -> Path | None:
    if path_str in (None, ""):
        return None
    path = Path(path_str)
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else workspace_root()
    return (root / path).resolve()


def safe_relpath(path: Path, start: Path | None = None) -> str:
    root = start if start is not None else workspace_root()
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def read_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    import yaml

    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)

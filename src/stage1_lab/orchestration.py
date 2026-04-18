from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from string import Formatter
from typing import Any

from .pathing import ensure_dir, read_yaml, resolve_path, safe_relpath, workspace_root, write_json


DEFAULT_SEARCH_SPACE = {
    "model_family": ["sam_adapter", "clipseg_adapter", "grounded_sam"],
    "train_data_recipe": ["synthetic_only", "mixed_balanced", "mixed_real_heavy"],
    "loss_name": ["bce_dice", "focal_dice"],
    "lora_rank": [4, 8, 16],
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "batch_size": [4, 8],
    "epochs": [8, 12, 20],
    "threshold_strategy": ["fixed_0p50", "tuned_public_val"],
}


PROMPT_TEMPLATE = """You are the Stage 1 research planner for SSBC 2026 Track 1.

Your job:
- propose the next 3 experiments for a 2-class sclera-only setup
- stay strictly inside Stage 1 / Track 1
- do not use Track 2 ideas, external training data, or 4-class SIP data
- optimize for hidden-eval binary F1 and IoU, while also keeping probabilistic mask quality high
- choose experiments that either improve the last best run or deliberately branch into a new FM/VLM setup

Workspace facts:
- repo root: {workspace_root}
- public train manifest: {public_train_manifest}
- public val manifest: {public_val_manifest}
- private predictor path is intentionally external to the repo: {private_predictor_path}
- private manifest path is intentionally external to the repo: {private_manifest_path}

Search space:
{search_space_json}

Recent results:
{recent_results_json}

Return JSON only with this schema:
{{
  "planner_rationale": "short paragraph",
  "experiments": [
    {{
      "name": "short_slug",
      "goal": "what hypothesis this run tests",
      "model_family": "one allowed model family",
      "train_data_recipe": "one allowed recipe",
      "loss_name": "one allowed loss",
      "lora_rank": 8,
      "learning_rate": 0.0003,
      "batch_size": 4,
      "epochs": 12,
      "threshold_strategy": "fixed_0p50 or tuned_public_val",
      "changes_from_best": ["bullet", "bullet"],
      "risk": "main failure mode to watch"
    }}
  ]
}}

Rules:
- prefer one exploit run, one adjacent exploration run, and one branch-new run
- if the leaderboard is empty, seed the board with one synthetic-only run, one mixed-balanced run, and one mixed-real-heavy run
- keep names filesystem-safe and concise
"""


@dataclass(slots=True)
class RunSpec:
    run_id: str
    created_at: str
    model_family: str
    train_data_recipe: str
    loss_name: str
    lora_rank: int
    learning_rate: float
    batch_size: int
    epochs: int
    threshold_strategy: str
    goal: str
    risk: str
    planner: str


def load_orchestrator_config(config_path: Path) -> dict[str, Any]:
    config = read_yaml(config_path)
    config.setdefault("workspace_root", str(workspace_root()))
    config.setdefault("artifacts_root", "artifacts/orchestrator")
    config.setdefault("public_train_manifest", "manifests/stage1/public_train.csv")
    config.setdefault("public_val_manifest", "manifests/stage1/public_val.csv")
    config.setdefault("search_space", DEFAULT_SEARCH_SPACE)
    config.setdefault("private_eval", {})
    config.setdefault("training", {})
    return config


def leaderboard_path(config: dict[str, Any], config_path: Path) -> Path:
    base_dir = resolve_path(config.get("workspace_root", "."), config_path.parent) or workspace_root()
    return resolve_path(Path(config["artifacts_root"]) / "leaderboard.jsonl", base_dir) or base_dir / "artifacts" / "orchestrator" / "leaderboard.jsonl"


def load_leaderboard(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def plan_runs(config: dict[str, Any], count: int = 3) -> list[RunSpec]:
    lb_path = resolve_path(Path(config["artifacts_root"]) / "leaderboard.jsonl") or workspace_root() / "artifacts" / "orchestrator" / "leaderboard.jsonl"
    leaderboard = load_leaderboard(lb_path)
    search_space = config.get("search_space", DEFAULT_SEARCH_SPACE)

    if not leaderboard:
        seeds = [
            dict(model_family="sam_adapter", train_data_recipe="synthetic_only", loss_name="bce_dice", lora_rank=4, learning_rate=3e-4, batch_size=8, epochs=12, threshold_strategy="tuned_public_val", goal="Baseline FM adaptation on synthetic-only data.", risk="Overfits synthetic texture priors."),
            dict(model_family="sam_adapter", train_data_recipe="mixed_balanced", loss_name="bce_dice", lora_rank=8, learning_rate=3e-4, batch_size=4, epochs=12, threshold_strategy="tuned_public_val", goal="Balanced synthetic/real Stage 1 run.", risk="Real data signal may remain under-weighted."),
            dict(model_family="clipseg_adapter", train_data_recipe="mixed_real_heavy", loss_name="focal_dice", lora_rank=8, learning_rate=1e-4, batch_size=4, epochs=20, threshold_strategy="tuned_public_val", goal="Bias search toward real images while keeping FM backbone frozen-heavy.", risk="Might underfit due to conservative updates."),
        ]
        return [_make_run_spec(seed, planner="heuristic_seed") for seed in seeds[:count]]

    best = max(leaderboard, key=lambda row: row.get("primary_score", float("-inf")))
    experiments: list[dict[str, Any]] = []
    experiments.append(
        dict(
            model_family=best.get("model_family", "sam_adapter"),
            train_data_recipe=best.get("train_data_recipe", "mixed_balanced"),
            loss_name=best.get("loss_name", "bce_dice"),
            lora_rank=_next_value(search_space["lora_rank"], int(best.get("lora_rank", 8))),
            learning_rate=best.get("learning_rate", 3e-4),
            batch_size=best.get("batch_size", 4),
            epochs=best.get("epochs", 12),
            threshold_strategy="tuned_public_val",
            goal="Exploit the best run with one controlled capacity increase.",
            risk="Extra trainable rank may overfit the public split.",
        )
    )
    experiments.append(
        dict(
            model_family=best.get("model_family", "sam_adapter"),
            train_data_recipe=_alternate_value(search_space["train_data_recipe"], str(best.get("train_data_recipe", "mixed_balanced"))),
            loss_name=_alternate_value(search_space["loss_name"], str(best.get("loss_name", "bce_dice"))),
            lora_rank=best.get("lora_rank", 8),
            learning_rate=_alternate_value(search_space["learning_rate"], float(best.get("learning_rate", 3e-4))),
            batch_size=best.get("batch_size", 4),
            epochs=best.get("epochs", 12),
            threshold_strategy="tuned_public_val",
            goal="Test whether the best run is bottlenecked by data recipe or loss.",
            risk="Search move may be too small to reveal a new regime.",
        )
    )
    experiments.append(
        dict(
            model_family=_alternate_value(search_space["model_family"], str(best.get("model_family", "sam_adapter"))),
            train_data_recipe="mixed_real_heavy",
            loss_name="focal_dice",
            lora_rank=8,
            learning_rate=1e-4,
            batch_size=4,
            epochs=max(int(best.get("epochs", 12)), 20),
            threshold_strategy="tuned_public_val",
            goal="Branch into a fresh FM/VLM family while protecting real-image performance.",
            risk="Implementation quality may dominate architecture choice.",
        )
    )
    return [_make_run_spec(experiment, planner="heuristic_adaptive") for experiment in experiments[:count]]


def render_prompt(config: dict[str, Any], config_path: Path, max_history: int = 6) -> str:
    leaderboard = load_leaderboard(leaderboard_path(config, config_path))
    recent = leaderboard[-max_history:]
    private_eval = config.get("private_eval", {})
    resolved_workspace = resolve_path(config["workspace_root"], config_path.parent) or workspace_root()
    return PROMPT_TEMPLATE.format(
        workspace_root=str(resolved_workspace),
        public_train_manifest=str(resolve_path(config["public_train_manifest"], resolved_workspace) or config["public_train_manifest"]),
        public_val_manifest=str(resolve_path(config["public_val_manifest"], resolved_workspace) or config["public_val_manifest"]),
        private_predictor_path=str(resolve_path(private_eval.get("predictor_path"), resolved_workspace) or private_eval.get("predictor_path", "<set outside repo>")),
        private_manifest_path=str(resolve_path(private_eval.get("manifest_path"), resolved_workspace) or private_eval.get("manifest_path", "<set outside repo>")),
        search_space_json=json.dumps(config.get("search_space", DEFAULT_SEARCH_SPACE), indent=2),
        recent_results_json=json.dumps(recent, indent=2),
    )


def save_prompt(prompt_text: str, output_path: Path) -> Path:
    ensure_dir(output_path.parent)
    output_path.write_text(prompt_text, encoding="utf-8")
    return output_path


def append_leaderboard_record(path: Path, record: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def run_once(config: dict[str, Any], config_path: Path, dry_run: bool = False) -> dict[str, Any]:
    resolved_workspace = resolve_path(config["workspace_root"], config_path.parent) or workspace_root()
    artifacts_root = resolve_path(config["artifacts_root"], resolved_workspace) or resolved_workspace / "artifacts" / "orchestrator"
    plans_dir = ensure_dir(artifacts_root / "plans")
    runs_dir = ensure_dir(artifacts_root / "runs")

    planned = plan_runs(config, count=1)[0]
    run_dir = ensure_dir(runs_dir / planned.run_id)
    plan_path = plans_dir / f"{planned.run_id}.json"
    plan_payload = asdict(planned)
    write_json(plan_path, plan_payload)
    write_json(run_dir / "plan.json", plan_payload)

    summary: dict[str, Any] = {
        **plan_payload,
        "status": "planned" if dry_run else "started",
        "run_dir": safe_relpath(run_dir),
    }

    train_template = str(config.get("training", {}).get("command_template", "")).strip()
    eval_template = str(config.get("private_eval", {}).get("command_template", "")).strip()
    format_values = {
        **plan_payload,
        "run_dir": str(run_dir),
        "public_train_manifest": str(resolve_path(config["public_train_manifest"], resolved_workspace)),
        "public_val_manifest": str(resolve_path(config["public_val_manifest"], resolved_workspace)),
        "predictor_path": str(resolve_path(config.get("private_eval", {}).get("predictor_path"), resolved_workspace) or ""),
        "manifest_path": str(resolve_path(config.get("private_eval", {}).get("manifest_path"), resolved_workspace) or ""),
        "eval_output_dir": str(run_dir / "private_eval"),
    }

    if train_template:
        train_command = train_template.format(**format_values)
        summary["train_command"] = train_command
        if not dry_run:
            _run_shell(train_command, cwd=resolved_workspace)
            summary["status"] = "trained"

    if eval_template:
        eval_command = eval_template.format(**format_values)
        summary["eval_command"] = eval_command
        if not dry_run:
            _run_shell(eval_command, cwd=resolved_workspace)
            summary_json = run_dir / "private_eval" / "reports" / "overall_summary.json"
            if summary_json.exists():
                with summary_json.open("r", encoding="utf-8") as handle:
                    eval_summary = json.load(handle)
                summary["evaluation"] = eval_summary
                summary["primary_score"] = eval_summary.get("primary_score")
            summary["status"] = "evaluated"

    write_json(run_dir / "summary.json", summary)
    append_leaderboard_record(leaderboard_path(config, config_path), summary)
    return summary


def _run_shell(command: str, cwd: Path) -> None:
    subprocess.run(command, cwd=str(cwd), shell=True, check=True)


def _make_run_spec(payload: dict[str, Any], planner: str) -> RunSpec:
    now = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = payload["goal"].lower().replace(" ", "-")
    slug = "".join(ch for ch in slug if ch.isalnum() or ch == "-")[:48].strip("-") or planner
    run_id = f"{now}-{payload['model_family']}-{payload['train_data_recipe']}-{payload['loss_name']}-{payload['lora_rank']}r"
    return RunSpec(
        run_id=run_id,
        created_at=now,
        model_family=str(payload["model_family"]),
        train_data_recipe=str(payload["train_data_recipe"]),
        loss_name=str(payload["loss_name"]),
        lora_rank=int(payload["lora_rank"]),
        learning_rate=float(payload["learning_rate"]),
        batch_size=int(payload["batch_size"]),
        epochs=int(payload["epochs"]),
        threshold_strategy=str(payload["threshold_strategy"]),
        goal=str(payload["goal"]),
        risk=str(payload["risk"]),
        planner=planner,
    )


def _alternate_value(options: list[Any], current: Any) -> Any:
    for option in options:
        if option != current:
            return option
    return current


def _next_value(options: list[Any], current: Any) -> Any:
    if current not in options:
        return options[0]
    index = options.index(current)
    return options[min(index + 1, len(options) - 1)]

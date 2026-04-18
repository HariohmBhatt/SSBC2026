# SSBC 2026 Stage 1 Lab

This repo is the engineering scaffold for SSBC 2026 Track 1 only.
It is built to support repeatable model development, honest hidden evaluation, and portable execution across local machines, Colab, and hosted GPU environments.

The system is centered on three ideas:

- deterministic public manifests for day-to-day development
- a sealed evaluator outside the repo for honest hidden scoring
- an orchestration layer that can plan, train, predict, and evaluate in a reproducible way

## What this setup solves

- keeps the Stage 1 workflow separate from Track 2 and SIP / 4-class experiments
- gives you a public train/val loop for fast engineering iteration
- prevents accidental leakage of hidden test masks into the main repo workflow
- standardizes prediction naming for hidden inference runs
- produces detailed CSV- and JSON-based reports that are useful for engineering analysis, not just a single scalar score

## Current status

Implemented now:

- Stage 1 public manifest generation from 2-class datasets only
- repo-local `predict.py` for development-time inference and scoring
- external sealed evaluator in `../ssbc2026_private_eval/`
- hidden manifest with fixed `test_000001.*` naming
- dry-run orchestration planner and prompt renderer
- Mermaid-based architecture mindmap tooling

Not implemented yet:

- the real Stage 1 FM/VLM `train.py`
- the real FM/VLM inference backend that writes hidden predictions
- automated SSBC final ZIP packaging

## System at a glance

There are two execution zones.

1. Main repo zone: training, manifests, orchestration, public evaluation, docs
2. Sealed eval zone: hidden test images, hidden masks, hidden manifest, external scorer

The expected engineering loop is:

1. bootstrap manifests from official Stage 1 datasets
2. train on public train
3. tune on public val
4. run hidden inference on renamed hidden images
5. score the hidden predictions with the external evaluator
6. log metrics and use them to choose the next experiment

## Directory layout

### Main repo

Key paths:

- `README.md`: this guide
- `requirements.txt`: Python dependencies for the Stage 1 scaffold
- `pyproject.toml`: editable package install metadata
- `prepare_stage1.py`: bootstrap public manifests from local datasets
- `predict.py`: repo-local evaluation CLI
- `orchestrate.py`: orchestration CLI
- `configs/stage1/orchestrator.example.yaml`: run-anywhere orchestration config
- `prompts/stage1_research_orchestrator.md`: base planning prompt
- `prompts/generated/`: rendered prompt outputs
- `manifests/stage1/`: generated catalogs and public split manifests
- `src/stage1_lab/`: core Python package
- `docs/mindmaps/`: Mermaid mindmap source and rendered output
- `artifacts/orchestrator/`: run plans, run summaries, leaderboard rows
- `outputs/`: local evaluator outputs

### External sealed evaluator

This is intentionally outside the repo:

- `../ssbc2026_private_eval/test_images/`: hidden evaluation images
- `../ssbc2026_private_eval/test_masks/`: hidden evaluation masks
- `../ssbc2026_private_eval/manifests/stage1_hidden_eval.csv`: mapping between hidden names and source metadata
- `../ssbc2026_private_eval/predict.py`: multicore hidden evaluator
- `../ssbc2026_private_eval/README.md`: private evaluator usage

## Dataset assumptions

The current setup expects datasets in `DATASETS/` with structures like:

```text
DATASETS/
├── SBVPI-sclera/
│   └── SBVPI_Sclera/
│       ├── Training/
│       │   ├── Images/
│       │   └── Masks/
│       └── Validation/
│           ├── Images/
│           └── Masks/
└── Synthetic_Sclera/
    └── Synthetic_Sclera/
        ├── Training/
        │   ├── Images/
        │   └── Masks/
        └── Validation/
            ├── Images/
            └── Masks/
```

Important constraints:

- only 2-class sclera datasets are used by default
- SIP / 4-class datasets are ignored
- official `Training/` folders are split into public train / public val
- official `Validation/` folders are preserved as hidden-eval candidates

## Installation

### Python environment

From the repo root:

```bash
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

If you need PyTorch for your eventual real model:

```bash
# Example only; pick the wheel matching your runtime
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Mermaid tooling

Mermaid is configured locally through `package.json` and rendered with the local CLI:

```bash
npm install
```

Render the system mindmap:

```bash
npm run mindmap:render
```

## Verified setup commands

These are the commands that were actually run to validate the scaffold.

### 1. Bootstrap public manifests

```bash
python prepare_stage1.py --datasets-root DATASETS --output-dir manifests/stage1 --val-ratio 0.1 --seed 2026
```

Generated files:

- `manifests/stage1/catalog.csv`
- `manifests/stage1/catalog_summary.json`
- `manifests/stage1/public_train.csv`
- `manifests/stage1/public_val.csv`

What this command does:

- scans `DATASETS/`
- keeps only 2-class Stage 1 datasets
- groups SBVPI by subject-eye identifier to reduce leakage
- writes a deterministic split using the provided seed

### 2. Render the Stage 1 planning prompt

```bash
python orchestrate.py render-agent-prompt --config configs/stage1/orchestrator.example.yaml --output prompts/generated/stage1_research_prompt.md
```

Output:

- `prompts/generated/stage1_research_prompt.md`

What this command does:

- reads orchestration config
- reads recent leaderboard history if present
- renders a copy-paste prompt for a planning agent

### 3. Create one dry-run orchestration plan

```bash
python orchestrate.py run-once --config configs/stage1/orchestrator.example.yaml --dry-run
```

What this command does:

- chooses a heuristic next run if no model-driven planner is attached
- writes the planned run payload under `artifacts/orchestrator/`
- prints the exact training and hidden-eval commands that would be executed

### 4. Run a repo-local prediction smoke test

```bash
python predict.py \
  --manifest manifests/stage1/public_val_smoke.csv \
  --output-dir outputs/heuristic_smoke \
  --backend heuristic \
  --device cpu \
  --experiment-name heuristic_smoke
```

What this command does:

- loads images from the manifest
- runs the built-in heuristic predictor
- writes probabilistic masks, binarised masks, CSV reports, and JSON summary

### 5. Run the sealed hidden evaluator

```bash
python ../ssbc2026_private_eval/predict.py \
  --predictions-dir ../ssbc2026_private_eval/test_masks \
  --output-dir ../ssbc2026_private_eval/smoke_eval \
  --workers 8 \
  --executor process
```

This exact smoke test uses the hidden masks as predictions, so it validates the scoring pipeline itself.

## Public manifest flow

The manifest bootstrap command writes several artifacts with different purposes.

### `catalog.csv`

Master inventory of everything discovered from 2-class datasets.
Includes both official training samples and official validation samples.

### `catalog_summary.json`

High-level counts by dataset and split.

### `public_train.csv`

Rows used for normal training.

### `public_val.csv`

Rows used for development-time validation.

### `public_val_smoke.csv`

A small smoke manifest useful for fast local testing.

## Main repo CLI commands

### Prepare public manifests

```bash
python prepare_stage1.py --datasets-root DATASETS --output-dir manifests/stage1 --val-ratio 0.1 --seed 2026
```

### Show orchestration help

```bash
python orchestrate.py --help
```

### Render the agent prompt

```bash
python orchestrate.py render-agent-prompt --config configs/stage1/orchestrator.example.yaml
```

### Plan one run without execution

```bash
python orchestrate.py run-once --config configs/stage1/orchestrator.example.yaml --dry-run
```

### Execute one orchestration step

```bash
python orchestrate.py run-once --config configs/stage1/orchestrator.example.yaml
```

### Run repo-local scoring

```bash
python predict.py \
  --manifest manifests/stage1/public_val.csv \
  --output-dir outputs/public_val_eval \
  --backend heuristic \
  --device cpu \
  --experiment-name public_val_eval
```

### Example Python-module backend scoring

```bash
python predict.py \
  --manifest manifests/stage1/public_val.csv \
  --output-dir outputs/model_eval \
  --backend python_module \
  --module-name stage1_lab.example_backend \
  --device cpu \
  --experiment-name model_eval
```

## External hidden evaluator commands

The external evaluator accepts a flat folder of predicted masks whose stems match the hidden naming convention.

### Basic usage

```bash
python ../ssbc2026_private_eval/predict.py \
  --predictions-dir path/to/test_prediction_folder \
  --output-dir path/to/eval_output \
  --workers 8
```

### Strict filename validation

```bash
python ../ssbc2026_private_eval/predict.py \
  --predictions-dir path/to/test_prediction_folder \
  --output-dir path/to/eval_output \
  --workers 8 \
  --strict-filenames \
  --missing-policy fail
```

### Thread-based execution

```bash
python ../ssbc2026_private_eval/predict.py \
  --predictions-dir path/to/test_prediction_folder \
  --output-dir path/to/eval_output \
  --executor thread \
  --workers 8
```

### Serial debugging mode

```bash
python ../ssbc2026_private_eval/predict.py \
  --predictions-dir path/to/test_prediction_folder \
  --output-dir path/to/eval_output \
  --executor serial
```

## Hidden filename contract

The hidden evaluation assets are renamed to a fixed convention.

Examples:

- `test_000001.png`
- `test_000002.png`
- `test_001208.png`

Your hidden inference writer must produce a flat folder like:

```text
artifacts/orchestrator/runs/<run_id>/test_predictions/
├── test_000001.png
├── test_000002.jpg
├── test_000003.png
└── ...
```

Important rules:

- only the stem is used for matching
- common image extensions are accepted
- `.png` wins when duplicate stems exist
- if a prediction is missing and `--missing-policy zeros` is used, the evaluator scores it as an all-zero mask

## Orchestration config contract

`configs/stage1/orchestrator.example.yaml` controls how planning, training, and sealed evaluation connect.

### Key fields

- `workspace_root`: repo root relative to the config file
- `artifacts_root`: where run plans and summaries are stored
- `public_train_manifest`: manifest passed to training
- `public_val_manifest`: manifest passed to training and public validation
- `private_eval.predictor_path`: path to the sealed evaluator
- `private_eval.command_template`: command for hidden scoring
- `training.command_template`: command for training plus hidden prediction export

### Current training command expectation

The scaffold expects your future `train.py` to support these arguments:

- `--train-manifest`
- `--val-manifest`
- `--run-dir`
- `--model-family`
- `--train-data-recipe`
- `--loss-name`
- `--lora-rank`
- `--learning-rate`
- `--batch-size`
- `--epochs`
- `--hidden-test-images-dir`
- `--prediction-output-dir`

That means the real trainer should both train a model and write hidden predictions to:

- `artifacts/orchestrator/runs/<run_id>/test_predictions/`

## Repo-local evaluator outputs

`predict.py` writes:

- `masks/<dataset>/Predictions/*.png`
- `masks/<dataset>/Binarised/*.png`
- `reports/per_image_metrics.csv`
- `reports/dataset_summary.csv`
- `reports/overall_summary.json`
- optionally `submission_ready/<Synthetic|Mixed>/<dataset>/...`

### Repo-local per-image metrics include

- probability distribution statistics
- fixed-threshold and best-threshold binary metrics
- AP, PR-AUC, Brier, log loss
- GT and prediction area ratios
- centroids and bounding boxes
- dataset and sample identifiers

## External evaluator outputs

`../ssbc2026_private_eval/predict.py` writes:

- `reports/per_image_metrics.csv`
- `reports/dataset_summary.csv`
- `reports/overall_summary.json`
- `reports/missing_predictions.csv`
- `reports/duplicate_predictions.csv`
- `reports/unexpected_predictions.csv`

### External per-image metrics include

- file existence and filename audit fields
- prediction mode, extension, size, MD5 hash
- GT geometry, predicted geometry, bbox IoU, centroid distances
- fixed-threshold metrics and best-threshold metrics
- precision, recall, specificity, NPV, FPR, FNR, FDR
- accuracy, balanced accuracy, F1, Dice, IoU, MCC, Cohen kappa
- AP, ROC-AUC, PR-AUC, Brier, MAE, log loss, ECE
- probability entropy, quantiles, occupancy ratios, FG/BG separation

## Agent-planning workflow

The planning loop is intentionally simple and portable.

### Built-in flow

1. render a planning prompt
2. inspect current leaderboard rows
3. choose exploit / explore / branch-new experiments
4. convert the plan into a training command and a hidden-eval command
5. store run metadata in `artifacts/orchestrator/`

### Copy-paste agent flow

1. run `python orchestrate.py render-agent-prompt --config configs/stage1/orchestrator.example.yaml`
2. open `prompts/generated/stage1_research_prompt.md`
3. paste it into your planning model
4. use the returned JSON to guide the next run configuration
5. launch training so it writes hidden predictions using `test_000001.*` naming
6. run the external evaluator on that prediction folder

## Mermaid mindmap

Mindmap source:

- `docs/mindmaps/stage1_system.mmd`

Rendered output:

- `docs/mindmaps/stage1_system.svg`

Render command:

```bash
npm run mindmap:render
```

## Colab and hosted environment notes

- keep this repo lightweight; the dataset folder is ignored by git
- mount datasets outside the repo if the environment is ephemeral
- use absolute paths if the runtime changes working directories
- put hidden evaluation assets on a path not exposed to the planning agent
- install the appropriate PyTorch wheel separately for the target GPU runtime
- prefer writing predictions to a flat folder to avoid path bugs in hosted notebooks

## Compute guidance

- Stage 1 minimum workable: `1x16 GB` GPU, `32 GB` RAM, `200 GB` SSD
- Stage 1 recommended: `1x24 GB` GPU, `64 GB` RAM, `500 GB` SSD
- Stage 1 strong setup: `1x48 GB` or `2x24 GB`
- Stage 2 recommended later: `1x24 GB` minimum, ideally `2x24 GB` or `1x48 GB`

## Troubleshooting

### Public manifests did not generate

Check that the 2-class datasets exist under `DATASETS/` and still contain `Training/Images`, `Training/Masks`, `Validation/Images`, and `Validation/Masks`.

### Hidden evaluator says files are missing

Make sure your prediction folder is flat and uses stems like `test_000001`, `test_000002`, and so on.

### Hidden evaluator metrics are unexpectedly low

Check:

- wrong naming convention
- wrong image size or aspect ratio before resize
- grayscale inversion or non-binary thresholding issues
- predictions written into nested folders instead of the flat root folder

### Orchestrator paths look wrong

Check `workspace_root` in `configs/stage1/orchestrator.example.yaml`.

## Next engineering tasks

1. implement the real Track 1 `train.py`
2. attach a real FM/VLM inference backend to hidden prediction export
3. add submission ZIP packaging with SSBC folder structure
4. add run registry utilities for comparing public-val and hidden-eval history

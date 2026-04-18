# Initial Stage 1 Scaffold And Hosted Training Setup

## Summary

This commit establishes the Stage 1 engineering scaffold for SSBC 2026 Track 1 and adds the first hosted training implementation for sclera segmentation.

The repo now includes:

- dataset preparation and split generation utilities
- domain analysis and PDF/LaTeX reporting scripts
- orchestration and prompting scaffolding
- public prediction and evaluation entry points
- the core `src/stage1_lab/` package
- documentation and mindmap assets
- a hosted `train.py` built for the Stage 1 `400x300` input constraint

## Why This Commit Matters

This is the baseline repository setup needed to make Stage 1 work reproducible and portable. It separates dataset preparation, public evaluation, orchestration, and hosted training into a structure that can support repeated experiments without mixing hidden evaluation concerns into normal development.

It also incorporates the current dataset-domain conclusion that synthetic data should be used for warm start while real data should drive fine-tuning and checkpoint selection.

## Main Functional Additions

### Stage 1 Project Scaffold

- Adds the repo README, Python packaging metadata, dependency manifests, prompts, configs, and documentation assets.
- Adds the `src/stage1_lab/` package with data, evaluation, orchestration, pathing, reporting, and hosted handoff support.

### Dataset And Split Utilities

- Adds scripts to prepare Stage 1 manifests.
- Adds balanced split and dataset materialization helpers.
- Adds dataset difficulty scoring and domain analysis scripts.

### Reporting

- Adds report builders for PDF and LaTeX outputs.
- Adds the real-vs-synthetic analysis pipeline and related reporting support.

### Training And Inference

- Adds `predict.py` for public inference/evaluation workflows.
- Replaces the placeholder `train.py` with a hosted training implementation using a pretrained ConvNeXt-Base encoder, FPN-style decoder, and auxiliary edge head.
- The trainer is aligned to the competition image size constraint of `400x300` and supports:
  - manifest-driven loading
  - mixed precision training
  - AdamW and OneCycle scheduling
  - BCE, Dice, and boundary-aware loss
  - optional threshold tuning
  - checkpoint resume and phase-2 initialization
  - epoch-by-epoch metrics logging under the run directory
  - per-dataset reporting for MASD and SBVPI when labels are available

### Hosted Handoff Support

- Adds hosted handoff bundle generation and strategy documents for moving Stage 1 training to external GPU environments.
- Keeps the hosted flow aligned with the current domain-analysis recommendation:
  - synthetic pretrain
  - real-only fine-tune
  - real-validation checkpoint selection

## Logging And Reproducibility

The hosted trainer writes structured run outputs including:

- `config.json`
- `history.csv`
- `history.json`
- `metrics_epoch_XXX.json`
- `train.log`
- `best.pt`
- `last.pt`
- `summary.json`
- optional prediction artifacts and test metrics

This makes it possible to compare runs consistently and keep a clear audit trail of experiment settings and results.

## Files Intentionally Not Included

- `DATASETS/T1 Training.dvc` is not included because the current worktree showed an inconsistent add/delete state for that dataset pointer and it is not required for the code scaffold itself.

## Suggested Next Steps

- Run a quick syntax and smoke validation of `train.py` and `predict.py`.
- Generate and verify manifests on the target dataset layout.
- Execute the two-stage hosted training flow and confirm run artifacts are written as expected.
- Add benchmark and ablation tracking once the first training runs complete.

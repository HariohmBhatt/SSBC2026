# Dataset Split Generation

This document is the single reference for building a difficulty-aware `70:15:15` dataset split for the sclera segmentation data under `DATASETS/T1 Training/`.

## What the pipeline does

The new pipeline does not create train, val, or test directories.
It only writes CSV and JSON artifacts so you can inspect the results before using them anywhere else.

It performs four steps:

1. discovers valid image-mask pairs from `DATASETS/T1 Training/`
2. ignores unmatched files automatically
3. scores each image using image-processing heuristics plus a simple segmentation baseline
4. creates a group-aware, difficulty-balanced `70:15:15` split manifest CSV

## Files added

- `score_dataset_difficulty.py`
- `generate_balanced_split.py`
- `src/stage1_lab/difficulty.py`

## Output artifacts

The default output directory is `artifacts/dataset_split/`.

It will contain:

- `pair_index.csv`: all matched image-mask pairs used by the pipeline
- `image_difficulty_scores.csv`: one row per usable image with raw metrics and difficulty scores
- `difficulty_summary.json`: dataset counts, unmatched-file summary, and score summary
- `split_assignments_70_15_15.csv`: one row per image with `train`, `val`, or `test` assignment
- `split_summary.json`: actual split counts and difficulty-bucket counts
- `train.csv`: materialized train manifest with renamed file paths
- `val.csv`: materialized validation manifest with renamed file paths
- `test.csv`: materialized test manifest with renamed file paths
- `dataset_70_15_15/`: copied and renamed split dataset tree
- `materialized_split_summary.json`: summary of the materialized dataset tree

## Difficulty definition

Each image gets:

- heuristic difficulty from mask geometry and image quality features
- baseline difficulty from a simple sclera heuristic predictor scored against the mask
- final difficulty score:

```text
final_difficulty_score = 0.35 * heuristic_score + 0.65 * baseline_difficulty_rank
```

Each dataset is bucketed separately into:

- `easy`
- `medium`
- `hard`

This keeps real and synthetic distributions from collapsing into one global ranking.

## Leakage control

The split script is group-aware.

Groups are:

- `MASD`: subject prefix before the first `_`
- `SBVPI`: eye prefix before the first `_`, such as `10L` or `10R`
- `SynCROI`: one image per group

That means a group is assigned to only one split.

## Step 1: install dependencies

From the repo root:

```bash
pip install -r requirements.txt
```

## Step 2: compute difficulty scores

From the repo root:

```bash
python score_dataset_difficulty.py --datasets-root DATASETS --output-dir artifacts/dataset_split
```

This writes:

- `artifacts/dataset_split/pair_index.csv`
- `artifacts/dataset_split/image_difficulty_scores.csv`
- `artifacts/dataset_split/difficulty_summary.json`

## Step 3: generate the balanced split manifest

When you are ready to assign train, val, and test labels:

```bash
python generate_balanced_split.py --scores-csv artifacts/dataset_split/image_difficulty_scores.csv --output-dir artifacts/dataset_split --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --seed 2026
```

This writes:

- `artifacts/dataset_split/split_assignments_70_15_15.csv`
- `artifacts/dataset_split/split_summary.json`

## What to inspect before using the split

Open `difficulty_summary.json` and confirm:

- matched-pair counts per dataset look correct
- unmatched files are acceptable
- baseline scores are sensible for each dataset

Open `split_summary.json` and confirm:

- split sizes are near `70:15:15`
- each split contains `easy`, `medium`, and `hard`
- counts are balanced enough for your use case

## Important note about your current data

The current `DATASETS/T1 Training/` tree contains unmatched files.
The scripts intentionally use only matched image-mask pairs.

## Typical workflow

1. run the difficulty scorer
2. inspect the CSV and JSON outputs
3. run the balanced split generator
4. use `split_assignments_70_15_15.csv` as the source manifest for downstream training code

## Step 4: materialize the renamed split dataset

To create separate split manifests plus copied and renamed images and masks:

```bash
python materialize_split_dataset.py --split-csv artifacts/dataset_split/split_assignments_70_15_15.csv --output-dir artifacts/dataset_split --dataset-dir-name dataset_70_15_15
```

This writes:

- `artifacts/dataset_split/train.csv`
- `artifacts/dataset_split/val.csv`
- `artifacts/dataset_split/test.csv`
- `artifacts/dataset_split/dataset_70_15_15/train/Images/*`
- `artifacts/dataset_split/dataset_70_15_15/train/Masks/*`
- `artifacts/dataset_split/dataset_70_15_15/val/Images/*`
- `artifacts/dataset_split/dataset_70_15_15/val/Masks/*`
- `artifacts/dataset_split/dataset_70_15_15/test/Images/*`
- `artifacts/dataset_split/dataset_70_15_15/test/Masks/*`

## Renaming convention

Images are renamed to:

```text
{datasetName}_{sequentialNumberPerSplit}_{difficultyScoreOutOf100}{originalImageExtension}
```

Example:

```text
SBVPI_000123_43.jpg
```

Masks use the same basename and are always saved as `.png`:

```text
SBVPI_000123_43.png
```

## Example columns in `image_difficulty_scores.csv`

- `sample_id`
- `dataset`
- `group_id`
- `image_path`
- `mask_path`
- `heuristic_score`
- `baseline_error`
- `baseline_difficulty_rank`
- `final_difficulty_score`
- `difficulty_bucket`

## Example columns in `split_assignments_70_15_15.csv`

- all columns from `image_difficulty_scores.csv`
- `split`

## If you want to rerun from scratch

Delete only the output files inside `artifacts/dataset_split/` and rerun the commands above.
The source dataset tree is never modified by these scripts.

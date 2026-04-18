from __future__ import annotations

import csv
import importlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn import metrics as skmetrics
from tqdm import tqdm

from .pathing import ensure_dir, resolve_path, safe_relpath, workspace_root, write_json


@dataclass(slots=True)
class ManifestSample:
    sample_id: str
    dataset: str
    split: str
    image_path: Path
    mask_path: Path | None
    image_relpath: str
    mask_relpath: str


class PredictorProtocol:
    def predict_probability(self, image_rgb: np.ndarray, sample: ManifestSample) -> np.ndarray:
        raise NotImplementedError


class HeuristicScleraPredictor(PredictorProtocol):
    def predict_probability(self, image_rgb: np.ndarray, sample: ManifestSample) -> np.ndarray:
        rgb = image_rgb.astype(np.float32) / 255.0
        intensity = rgb.mean(axis=2)
        maxc = rgb.max(axis=2)
        minc = rgb.min(axis=2)
        saturation = np.where(maxc > 1e-6, (maxc - minc) / np.maximum(maxc, 1e-6), 0.0)
        whiteness = 1.0 - saturation
        red = rgb[..., 0]
        green = rgb[..., 1]
        blue = rgb[..., 2]
        cool_balance = 1.0 - np.abs(red - blue)
        score = 0.40 * intensity + 0.35 * whiteness + 0.15 * maxc + 0.10 * cool_balance
        score = np.clip(score, 0.0, 1.0)
        score -= score.min()
        denom = score.max() - score.min()
        if denom > 1e-8:
            score /= denom
        return score


class PythonModulePredictor(PredictorProtocol):
    def __init__(self, module_name: str, checkpoint_path: str | None, device: str) -> None:
        module = importlib.import_module(module_name)
        if hasattr(module, "load_predictor"):
            self._predictor = module.load_predictor(checkpoint_path=checkpoint_path, device=device)
        elif hasattr(module, "Predictor"):
            self._predictor = module.Predictor(checkpoint_path=checkpoint_path, device=device)
        elif hasattr(module, "predict_probability"):
            self._predictor = module
        else:
            raise ValueError(
                f"Module {module_name} must define load_predictor(...), Predictor(...), or predict_probability(...)."
            )

    def predict_probability(self, image_rgb: np.ndarray, sample: ManifestSample) -> np.ndarray:
        if hasattr(self._predictor, "predict_probability"):
            prediction = self._predictor.predict_probability(image_rgb, sample)
        else:
            prediction = self._predictor(image_rgb, sample)
        return _coerce_probability_map(prediction)


class TorchScriptPredictor(PredictorProtocol):
    def __init__(self, checkpoint_path: str, device: str) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Torch is required for the torchscript backend.") from exc

        self._torch = torch
        self._device = torch.device(device)
        self._module = torch.jit.load(checkpoint_path, map_location=self._device)
        self._module.eval()

    def predict_probability(self, image_rgb: np.ndarray, sample: ManifestSample) -> np.ndarray:
        tensor = self._torch.from_numpy(image_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self._device)
        with self._torch.no_grad():
            output = self._module(tensor)
        if isinstance(output, (list, tuple)):
            output = output[0]
        output = output.squeeze().detach().cpu().numpy()
        return _coerce_probability_map(output)


def make_predictor(
    backend: str,
    checkpoint_path: str | None,
    module_name: str | None,
    device: str,
) -> PredictorProtocol:
    if backend == "heuristic":
        return HeuristicScleraPredictor()
    if backend == "python_module":
        if not module_name:
            raise ValueError("--module-name is required for backend=python_module")
        return PythonModulePredictor(module_name=module_name, checkpoint_path=checkpoint_path, device=device)
    if backend == "torchscript":
        if not checkpoint_path:
            raise ValueError("--checkpoint-path is required for backend=torchscript")
        return TorchScriptPredictor(checkpoint_path=checkpoint_path, device=device)
    raise ValueError(f"Unsupported backend: {backend}")


def load_manifest(manifest_path: Path, base_dir: Path | None = None) -> list[ManifestSample]:
    rows: list[ManifestSample] = []
    root = base_dir if base_dir is not None else manifest_path.parent
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            image_path = _resolve_manifest_path(row.get("image_path"), root)
            if image_path is None:
                raise ValueError(f"Missing image_path at manifest row {index + 2}")
            mask_path = _resolve_manifest_path(row.get("mask_path"), root)
            dataset = row.get("dataset", "default") or "default"
            split = row.get("split") or row.get("public_split") or row.get("official_split") or "unknown"
            sample_id = row.get("sample_id") or f"{dataset}:{image_path.stem}"
            rows.append(
                ManifestSample(
                    sample_id=sample_id,
                    dataset=dataset,
                    split=split,
                    image_path=image_path,
                    mask_path=mask_path,
                    image_relpath=row.get("image_path", image_path.name),
                    mask_relpath=row.get("mask_path", ""),
                )
            )
    return rows


def _resolve_manifest_path(path_str: str | None, base_dir: Path) -> Path | None:
    if path_str in (None, ""):
        return None
    resolved = resolve_path(path_str, base_dir)
    if resolved is not None and resolved.exists():
        return resolved
    fallback = resolve_path(path_str, workspace_root())
    return fallback if fallback is not None else resolved


def run_prediction_job(
    manifest_path: Path,
    output_dir: Path,
    backend: str,
    checkpoint_path: str | None = None,
    module_name: str | None = None,
    device: str = "cpu",
    fixed_threshold: float = 0.5,
    output_size: tuple[int, int] = (400, 300),
    save_pngs: bool = True,
    submission_training_label: str | None = None,
    experiment_name: str = "stage1_run",
) -> dict[str, Any]:
    predictor = make_predictor(backend=backend, checkpoint_path=checkpoint_path, module_name=module_name, device=device)
    samples = load_manifest(manifest_path, base_dir=manifest_path.parent)
    reports_dir = ensure_dir(output_dir / "reports")
    masks_root = ensure_dir(output_dir / "masks")
    submission_root = ensure_dir(output_dir / "submission_ready") if submission_training_label else None

    per_image_rows: list[dict[str, Any]] = []
    dataset_buckets: dict[str, list[dict[str, Any]]] = {}

    for sample_index, sample in enumerate(tqdm(samples, desc="Predicting"), start=1):
        image = Image.open(sample.image_path).convert("RGB")
        image_array = np.asarray(image)
        infer_start = time.perf_counter()
        probability = predictor.predict_probability(image_array, sample)
        infer_seconds = time.perf_counter() - infer_start
        probability = _resize_probability(probability, output_size)
        probability_uint8 = np.clip(np.round(probability * 255.0), 0, 255).astype(np.uint8)
        binary_fixed = (probability >= fixed_threshold).astype(np.uint8)

        gt_mask = None
        gt_binary = None
        gt_resized = 0
        if sample.mask_path and sample.mask_path.exists():
            gt_mask = Image.open(sample.mask_path).convert("L")
            if gt_mask.size != output_size:
                gt_resized = 1
                gt_mask = gt_mask.resize(output_size, Image.Resampling.NEAREST)
            gt_binary = (np.asarray(gt_mask) >= 128).astype(np.uint8)

        if save_pngs:
            dataset_dir = ensure_dir(masks_root / sample.dataset)
            predictions_dir = ensure_dir(dataset_dir / "Predictions")
            binarised_dir = ensure_dir(dataset_dir / "Binarised")
            Image.fromarray(probability_uint8, mode="L").save(predictions_dir / f"{sample.image_path.stem}.png")
            Image.fromarray((binary_fixed * 255).astype(np.uint8), mode="L").save(binarised_dir / f"{sample.image_path.stem}.png")

            if submission_root is not None and submission_training_label:
                sub_dataset = ensure_dir(submission_root / submission_training_label / sample.dataset)
                sub_pred = ensure_dir(sub_dataset / "Predictions")
                sub_bin = ensure_dir(sub_dataset / "Binarised")
                Image.fromarray(probability_uint8, mode="L").save(sub_pred / f"{sample.image_path.stem}.png")
                Image.fromarray((binary_fixed * 255).astype(np.uint8), mode="L").save(sub_bin / f"{sample.image_path.stem}.png")

        row = build_per_image_row(
            sample=sample,
            sample_index=sample_index,
            experiment_name=experiment_name,
            backend=backend,
            checkpoint_path=checkpoint_path,
            device=device,
            probability=probability,
            probability_uint8=probability_uint8,
            binary_fixed=binary_fixed,
            gt_binary=gt_binary,
            fixed_threshold=fixed_threshold,
            infer_seconds=infer_seconds,
            image_size=image.size,
            output_size=output_size,
            gt_resized=gt_resized,
        )
        per_image_rows.append(row)
        dataset_buckets.setdefault(sample.dataset, []).append(row)

    per_image_path = reports_dir / "per_image_metrics.csv"
    _write_csv(per_image_path, per_image_rows)

    dataset_summary_rows = [summarize_rows(rows, dataset_name=name) for name, rows in sorted(dataset_buckets.items())]
    _write_csv(reports_dir / "dataset_summary.csv", dataset_summary_rows)

    overall_summary = summarize_rows(per_image_rows, dataset_name="overall")
    if overall_summary.get("mean_fixed_f1") is not None:
        overall_summary["primary_score"] = overall_summary["mean_fixed_f1"]
    else:
        overall_summary["primary_score"] = overall_summary["mean_prob_mean"]

    metadata = {
        "experiment_name": experiment_name,
        "backend": backend,
        "checkpoint_path": checkpoint_path,
        "module_name": module_name,
        "device": device,
        "fixed_threshold": fixed_threshold,
        "manifest_path": str(manifest_path),
        "output_dir": str(output_dir),
        "num_samples": len(samples),
        "per_image_csv": str(per_image_path),
    }
    write_json(reports_dir / "run_metadata.json", metadata)
    write_json(reports_dir / "overall_summary.json", overall_summary)
    return overall_summary


def build_per_image_row(
    sample: ManifestSample,
    sample_index: int,
    experiment_name: str,
    backend: str,
    checkpoint_path: str | None,
    device: str,
    probability: np.ndarray,
    probability_uint8: np.ndarray,
    binary_fixed: np.ndarray,
    gt_binary: np.ndarray | None,
    fixed_threshold: float,
    infer_seconds: float,
    image_size: tuple[int, int],
    output_size: tuple[int, int],
    gt_resized: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "experiment_name": experiment_name,
        "sample_index": sample_index,
        "sample_id": sample.sample_id,
        "dataset": sample.dataset,
        "split": sample.split,
        "image_path": sample.image_relpath,
        "mask_path": sample.mask_relpath,
        "backend": backend,
        "checkpoint_path": checkpoint_path or "",
        "device": device,
        "image_width": image_size[0],
        "image_height": image_size[1],
        "output_width": output_size[0],
        "output_height": output_size[1],
        "gt_resized": gt_resized,
        "inference_seconds": round(infer_seconds, 6),
        "fixed_threshold": fixed_threshold,
    }
    row.update(_probability_distribution_stats(probability))
    row.update(_binary_area_stats(binary_fixed, prefix="pred_fixed"))
    row.update(_bbox_stats(binary_fixed, prefix="pred_fixed"))

    if gt_binary is not None:
        best_prob_stats = _probabilistic_metrics(gt_binary, probability)
        best_threshold = float(best_prob_stats["prob_best_threshold"])
        binary_best = (probability >= best_threshold).astype(np.uint8)

        row.update(_binary_area_stats(gt_binary, prefix="gt"))
        row.update(_bbox_stats(gt_binary, prefix="gt"))
        row.update(_binary_confusion_metrics(gt_binary, binary_fixed, prefix="fixed"))
        row.update(_binary_confusion_metrics(gt_binary, binary_best, prefix="best"))
        row.update(best_prob_stats)
        row["abs_area_error_fixed"] = abs(row["pred_fixed_positive_ratio"] - row["gt_positive_ratio"])
        row["abs_area_error_best"] = abs(row["pred_best_positive_ratio"] - row["gt_positive_ratio"])
    else:
        row["prob_best_threshold"] = ""
        row["pred_best_positive_ratio"] = ""
        row["pred_best_positive_pixels"] = ""
        row["abs_area_error_fixed"] = ""
        row["abs_area_error_best"] = ""

    return row


def summarize_rows(rows: list[dict[str, Any]], dataset_name: str) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "dataset": dataset_name,
        "num_samples": len(rows),
    }
    if not rows:
        return summary

    numeric_fields = [
        "inference_seconds",
        "prob_mean",
        "pred_fixed_positive_ratio",
        "gt_positive_ratio",
        "fixed_f1",
        "fixed_iou",
        "fixed_precision",
        "fixed_recall",
        "fixed_specificity",
        "best_f1",
        "best_iou",
        "prob_best_f1",
        "prob_average_precision",
        "prob_pr_auc",
        "prob_brier",
        "prob_log_loss",
    ]
    for field in numeric_fields:
        values = [float(row[field]) for row in rows if row.get(field) not in ("", None)]
        summary[f"mean_{field}"] = round(float(np.mean(values)), 6) if values else None
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _resize_probability(probability: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    probability = _coerce_probability_map(probability)
    if probability.shape[::-1] == output_size:
        return np.clip(probability, 0.0, 1.0)
    image = Image.fromarray(np.clip(np.round(probability * 255.0), 0, 255).astype(np.uint8), mode="L")
    resized = image.resize(output_size, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _coerce_probability_map(probability: Any) -> np.ndarray:
    array = np.asarray(probability, dtype=np.float32)
    if array.ndim == 3:
        if array.shape[0] == 1:
            array = array[0]
        elif array.shape[-1] == 1:
            array = array[..., 0]
        else:
            array = array.mean(axis=-1)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D probability map, got shape {array.shape}")
    if array.max() > 1.0 or array.min() < 0.0:
        array_min = float(array.min())
        array_max = float(array.max())
        if array_max - array_min > 1e-8:
            array = (array - array_min) / (array_max - array_min)
        else:
            array = np.zeros_like(array)
    return np.clip(array, 0.0, 1.0)


def _probability_distribution_stats(probability: np.ndarray) -> dict[str, float]:
    flat = probability.ravel()
    quantiles = np.quantile(flat, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "prob_min": round(float(flat.min()), 6),
        "prob_max": round(float(flat.max()), 6),
        "prob_mean": round(float(flat.mean()), 6),
        "prob_std": round(float(flat.std()), 6),
        "prob_p01": round(float(quantiles[0]), 6),
        "prob_p05": round(float(quantiles[1]), 6),
        "prob_p10": round(float(quantiles[2]), 6),
        "prob_p25": round(float(quantiles[3]), 6),
        "prob_p50": round(float(quantiles[4]), 6),
        "prob_p75": round(float(quantiles[5]), 6),
        "prob_p90": round(float(quantiles[6]), 6),
        "prob_p95": round(float(quantiles[7]), 6),
        "prob_p99": round(float(quantiles[8]), 6),
    }


def _binary_area_stats(mask: np.ndarray, prefix: str) -> dict[str, float | int]:
    positive_pixels = int(mask.sum())
    total_pixels = int(mask.size)
    return {
        f"{prefix}_positive_pixels": positive_pixels,
        f"{prefix}_positive_ratio": round(positive_pixels / max(total_pixels, 1), 6),
    }


def _bbox_stats(mask: np.ndarray, prefix: str) -> dict[str, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return {
            f"{prefix}_bbox_xmin": -1,
            f"{prefix}_bbox_ymin": -1,
            f"{prefix}_bbox_xmax": -1,
            f"{prefix}_bbox_ymax": -1,
            f"{prefix}_bbox_width": 0,
            f"{prefix}_bbox_height": 0,
        }
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    return {
        f"{prefix}_bbox_xmin": xmin,
        f"{prefix}_bbox_ymin": ymin,
        f"{prefix}_bbox_xmax": xmax,
        f"{prefix}_bbox_ymax": ymax,
        f"{prefix}_bbox_width": xmax - xmin + 1,
        f"{prefix}_bbox_height": ymax - ymin + 1,
    }


def _binary_confusion_metrics(gt_binary: np.ndarray, pred_binary: np.ndarray, prefix: str) -> dict[str, float | int]:
    gt_flat = gt_binary.ravel().astype(np.uint8)
    pred_flat = pred_binary.ravel().astype(np.uint8)
    tp = int(np.sum((gt_flat == 1) & (pred_flat == 1)))
    tn = int(np.sum((gt_flat == 0) & (pred_flat == 0)))
    fp = int(np.sum((gt_flat == 0) & (pred_flat == 1)))
    fn = int(np.sum((gt_flat == 1) & (pred_flat == 0)))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    balanced_accuracy = (recall + specificity) / 2.0
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-8)
    iou = tp / max(tp + fp + fn, 1)
    dice = (2.0 * tp) / max((2 * tp) + fp + fn, 1)
    positive_stats = _binary_area_stats(pred_binary, prefix=f"pred_{prefix}")
    return {
        f"{prefix}_tp": tp,
        f"{prefix}_tn": tn,
        f"{prefix}_fp": fp,
        f"{prefix}_fn": fn,
        f"{prefix}_precision": round(precision, 6),
        f"{prefix}_recall": round(recall, 6),
        f"{prefix}_specificity": round(specificity, 6),
        f"{prefix}_accuracy": round(accuracy, 6),
        f"{prefix}_balanced_accuracy": round(balanced_accuracy, 6),
        f"{prefix}_f1": round(f1, 6),
        f"{prefix}_iou": round(iou, 6),
        f"{prefix}_dice": round(dice, 6),
        **positive_stats,
        **_bbox_stats(pred_binary, prefix=f"pred_{prefix}"),
    }


def _probabilistic_metrics(gt_binary: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    gt_flat = gt_binary.ravel().astype(np.uint8)
    prob_flat = np.clip(probability.ravel().astype(np.float32), 1e-6, 1.0 - 1e-6)
    precision_curve, recall_curve, thresholds = skmetrics.precision_recall_curve(gt_flat, prob_flat, pos_label=1)
    f1_curve = (2 * precision_curve * recall_curve) / np.maximum(precision_curve + recall_curve, 1e-8)
    best_index = int(np.argmax(f1_curve))
    best_threshold = float(thresholds[min(best_index, len(thresholds) - 1)]) if len(thresholds) else 0.5
    best_binary = (prob_flat >= best_threshold).astype(np.uint8)

    fg_probs = prob_flat[gt_flat == 1]
    bg_probs = prob_flat[gt_flat == 0]
    pr_auc = np.trapz(precision_curve[::-1], recall_curve[::-1]) if len(precision_curve) > 1 else 0.0
    brier = float(np.mean((prob_flat - gt_flat) ** 2))
    mae = float(np.mean(np.abs(prob_flat - gt_flat)))
    log_loss = float(-(gt_flat * np.log(prob_flat) + (1 - gt_flat) * np.log(1 - prob_flat)).mean())
    average_precision = float(skmetrics.average_precision_score(gt_flat, prob_flat))
    best_precision = float(skmetrics.precision_score(gt_flat, best_binary, zero_division=0))
    best_recall = float(skmetrics.recall_score(gt_flat, best_binary, zero_division=0))
    best_f1 = float(skmetrics.f1_score(gt_flat, best_binary, zero_division=0))
    best_iou = float(skmetrics.jaccard_score(gt_flat, best_binary, zero_division=0))
    return {
        "prob_best_threshold": round(best_threshold, 6),
        "prob_best_precision": round(best_precision, 6),
        "prob_best_recall": round(best_recall, 6),
        "prob_best_f1": round(best_f1, 6),
        "prob_average_precision": round(average_precision, 6),
        "prob_pr_auc": round(float(pr_auc), 6),
        "prob_brier": round(brier, 6),
        "prob_mae": round(mae, 6),
        "prob_log_loss": round(log_loss, 6),
        "prob_fg_mean": round(float(fg_probs.mean()) if fg_probs.size else 0.0, 6),
        "prob_bg_mean": round(float(bg_probs.mean()) if bg_probs.size else 0.0, 6),
        "prob_fg_bg_gap": round(float((fg_probs.mean() if fg_probs.size else 0.0) - (bg_probs.mean() if bg_probs.size else 0.0)), 6),
    }

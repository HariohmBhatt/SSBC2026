from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except ImportError as exc:
    raise RuntimeError(
        "This trainer requires PyTorch. Install torch/torchvision in the hosted environment."
    ) from exc

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from pd_sam2_model import PDSAM2, gaussian_heatmap


COMPETITION_WIDTH = 400
COMPETITION_HEIGHT = 300
PROMPT_CLASS_NAMES = ("sclera", "iris", "skin", "eyelid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PD-SAM2 hosted trainer for SSBC 2026")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--test-manifest", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--phase-name", default="phase1_pretrain", choices=["phase1_pretrain", "phase2_finetune"])
    parser.add_argument("--image-size", type=int, default=400)
    parser.add_argument("--image-width", type=int, default=COMPETITION_WIDTH)
    parser.add_argument("--image-height", type=int, default=COMPETITION_HEIGHT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument(
        "--oom-fallback-batch-size",
        type=int,
        default=4,
        help="Fallback micro-batch for OOM recovery; pair with accumulation 4 to keep effective batch 16.",
    )
    parser.add_argument(
        "--oom-fallback-accumulation-steps",
        type=int,
        default=4,
        help="Fallback accumulation for OOM recovery when switching to micro-batch 4.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--amp-dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16"],
        help="Mixed precision dtype. Uses bfloat16 by default when CUDA supports it.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable native Hugging Face gradient checkpointing on SAM2 and DINO branches.",
    )
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-preds", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", default="")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-learning-rate", type=float, default=1e-4)
    parser.add_argument("--decoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--bce-loss-weight", type=float, default=1.0)
    parser.add_argument("--dice-loss-weight", type=float, default=1.0)
    parser.add_argument("--edge-loss-weight", type=float, default=0.35)
    parser.add_argument("--aux-loss-weight", type=float, default=0.5)
    parser.add_argument("--prop-loss-weight", type=float, default=0.10)
    parser.add_argument("--iou-loss-weight", type=float, default=0.05)
    parser.add_argument("--oversample-sbvpi", type=float, default=1.35)
    parser.add_argument("--threshold-min", type=float, default=0.30)
    parser.add_argument("--threshold-max", type=float, default=0.70)
    parser.add_argument("--threshold-steps", type=int, default=17)
    parser.add_argument("--tune-threshold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tta-horizontal-flip", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--model-name", default="PD-SAM2")
    parser.add_argument("--sam-model-name", default="facebook/sam2.1-hiera-base-plus")
    parser.add_argument("--dino-model-name", default="facebook/dinov3-vitb16-pretrain")
    parser.add_argument("--sam-input-size", type=int, default=1024)
    parser.add_argument("--dino-input-size", type=int, default=448)
    parser.add_argument("--prompt-heatmap-size", type=int, default=28)
    parser.add_argument("--prompt-nms-radius", type=int, default=8)
    parser.add_argument("--prompt-hidden-channels", type=int, default=256)
    parser.add_argument("--sam-decoder-channels", type=int, default=256)
    parser.add_argument("--sam-f1-channels", type=int, default=96)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--decoder-lora-rank", type=int, default=8)
    parser.add_argument("--decoder-lora-alpha", type=float, default=16.0)
    parser.add_argument("--decoder-lora-dropout", type=float, default=0.05)

    args = parser.parse_args()
    if args.image_width != COMPETITION_WIDTH or args.image_height != COMPETITION_HEIGHT:
        raise ValueError("This hosted trainer is fixed to 400x300 (W x H).")
    if args.image_size != COMPETITION_WIDTH:
        print(f"[warning] --image-size={args.image_size} ignored; using 400x300.", file=sys.stderr)
    if args.batch_size < 1 or args.accumulation_steps < 1:
        raise ValueError("--batch-size and --accumulation-steps must be >= 1")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("pd_sam2_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def read_manifest(path: Path, limit: int = 0) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:limit] if limit > 0 else rows


def manifest_domain_summary(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for row in rows:
        key = str(row.get("dataset", "unknown") or "unknown")
        out[key] = out.get(key, 0) + 1
    return out


def infer_phase_kind(phase_name: str) -> str:
    return "finetuning" if phase_name == "phase2_finetune" else "pretraining"


def sanitize_stem(text: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in text)
    return safe.strip("._") or "sample"


def extract_sclera_centroid(mask_np: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def extract_iris_pseudo_point(image_np: np.ndarray, mask_np: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = image_np[y0:y1, x0:x1].astype(np.float32).mean(axis=2)
    crop_mask = mask_np[y0:y1, x0:x1] > 0
    if crop_mask.sum() == 0:
        return None
    masked = np.where(crop_mask, crop, 1e6)
    flat_idx = int(np.argmin(masked))
    yy, xx = divmod(flat_idx, masked.shape[1])
    return float(x0 + xx), float(y0 + yy)


def extract_eyelid_pseudo_point(mask_np: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        return None
    top_y = int(ys.min())
    top_x = float(xs[ys == top_y].mean()) if np.any(ys == top_y) else float(xs.mean())
    return top_x, float(top_y)


def extract_skin_pseudo_point(mask_np: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        return None
    cx = float(xs.mean())
    cy = max(0.0, float(ys.min()) - 10.0)
    return cx, cy


def build_prompt_targets(
    image_np: np.ndarray,
    mask_np: np.ndarray,
    dataset_name: str,
    heatmap_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    width, height = mask_np.shape[1], mask_np.shape[0]
    points = [
        extract_sclera_centroid(mask_np),
        extract_iris_pseudo_point(image_np, mask_np),
        extract_skin_pseudo_point(mask_np),
        extract_eyelid_pseudo_point(mask_np),
    ]
    valid = [1.0, 1.0, 1.0, 1.0]
    if dataset_name.upper() == "SYNCROI":
        valid = [1.0, 0.0, 0.0, 0.0]
    targets: List[torch.Tensor] = []
    for point, keep in zip(points, valid):
        if keep <= 0.0 or point is None:
            targets.append(torch.zeros(heatmap_size, heatmap_size, dtype=torch.float32))
            continue
        x = point[0] * heatmap_size / max(width, 1)
        y = point[1] * heatmap_size / max(height, 1)
        targets.append(gaussian_heatmap((heatmap_size, heatmap_size), (x, y), sigma=1.5))
    return torch.stack(targets, dim=0), torch.tensor(valid, dtype=torch.float32)


class ManifestSegmentationDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        dataset_root: Path,
        heatmap_size: int,
        train_mode: bool,
        phase_kind: str,
        hardness_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.rows = list(rows)
        self.dataset_root = dataset_root
        self.heatmap_size = heatmap_size
        self.train_mode = train_mode
        self.phase_kind = phase_kind
        self.hardness_weights = hardness_weights or {}

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_path(self, row: Dict[str, str], image: bool) -> Path:
        key = "dataset_root_relative_image_path" if image else "dataset_root_relative_mask_path"
        alt = "repo_relative_image_path" if image else "repo_relative_mask_path"
        path = row.get(key) or row.get(alt) or row.get("image_path" if image else "mask_path")
        if not path:
            raise KeyError(f"Missing manifest path column for {'image' if image else 'mask'}")
        resolved = self.dataset_root / str(path)
        if not resolved.exists():
            raise FileNotFoundError(str(resolved))
        return resolved

    def _phase1_augment(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.15:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 0.8)))
        if random.random() < 0.20:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.90, 1.15))
        if random.random() < 0.20:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.90, 1.10))
        return image, mask


    def _paste_specular(self, image: Image.Image, mask_np: np.ndarray) -> Image.Image:
        ys, xs = np.where(mask_np > 0)
        if len(xs) == 0:
            return image
        draw = ImageDraw.Draw(image, mode="RGBA")
        cx = int(random.choice(xs.tolist()))
        cy = int(random.choice(ys.tolist()))
        radius = random.randint(2, 6)
        alpha = int(random.uniform(0.3, 0.6) * 255)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(255, 255, 255, alpha))
        return image.convert("RGB")

    def _paste_eyelid_strip(self, image: Image.Image, mask_np: np.ndarray) -> Image.Image:
        ys, xs = np.where(mask_np > 0)
        if len(xs) == 0:
            return image
        arr = np.asarray(image).copy()
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        strip_h = random.randint(2, 8)
        y = random.randint(y0, max(y0, y1 - 1))
        color = np.array([196, 158, 132], dtype=np.uint8)
        arr[y : min(arr.shape[0], y + strip_h), x0:x1] = color
        return Image.fromarray(arr)

    def _phase2_augment(self, image: Image.Image, mask: Image.Image, dataset_name: str) -> Tuple[Image.Image, Image.Image]:
        image, mask = self._phase1_augment(image, mask)
        p = 0.40 if dataset_name.upper() == "SBVPI" else 0.20
        if random.random() < p:
            arr = np.asarray(image).astype(np.float32)
            arr[..., 0] = np.clip(arr[..., 0] * random.uniform(1.0, 1.8), 0.0, 255.0)
            gammas = np.array([random.uniform(0.7, 1.4) for _ in range(3)], dtype=np.float32)
            arr = 255.0 * np.power(np.clip(arr / 255.0, 0.0, 1.0), gammas.reshape(1, 1, 3))
            image = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
        mask_np = (np.asarray(mask) >= 128).astype(np.uint8)
        if random.random() < 0.10:
            image = self._paste_specular(image, mask_np)
        if random.random() < 0.10:
            image = self._paste_eyelid_strip(image, mask_np)
        return image, mask

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.rows[index]
        image_path = self._resolve_path(row, image=True)
        mask_path = self._resolve_path(row, image=False)
        with Image.open(image_path) as img_handle:
            image = img_handle.convert("RGB")
        with Image.open(mask_path) as mask_handle:
            mask = mask_handle.convert("L")
        image = image.resize((COMPETITION_WIDTH, COMPETITION_HEIGHT), Image.Resampling.BILINEAR)
        mask = mask.resize((COMPETITION_WIDTH, COMPETITION_HEIGHT), Image.Resampling.NEAREST)
        dataset_name = str(row.get("dataset", "unknown") or "unknown")
        if self.train_mode:
            if self.phase_kind == "pretraining":
                image, mask = self._phase1_augment(image, mask)
            else:
                image, mask = self._phase2_augment(image, mask, dataset_name)
        image_np = np.asarray(image, dtype=np.uint8)
        mask_np = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        prompt_target, prompt_valid = build_prompt_targets(image_np, mask_np.astype(np.uint8), dataset_name, self.heatmap_size)
        sample_id = str(row.get("sample_id") or image_path.stem)
        return {
            "image": torch.from_numpy(image_np.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous(),
            "mask": torch.from_numpy(mask_np).unsqueeze(0).contiguous(),
            "prompt_target": prompt_target,
            "prompt_valid": prompt_valid,
            "sample_weight": float(self.hardness_weights.get(sample_id, 1.0)),
            "sample_id": sample_id,
            "dataset": dataset_name,
            "domain": str(row.get("domain", "unknown") or "unknown"),
            "split": str(row.get("split", "") or ""),
            "group_id": str(row.get("group_id", "") or ""),
            "difficulty_bucket": str(row.get("difficulty_bucket", "") or ""),
            "image_rel": str(row.get("dataset_root_relative_image_path") or row.get("repo_relative_image_path") or ""),
            "mask_rel": str(row.get("dataset_root_relative_mask_path") or row.get("repo_relative_mask_path") or ""),
        }


def collate_metadata(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "prompt_target": torch.stack([item["prompt_target"] for item in batch], dim=0),
        "prompt_valid": torch.stack([item["prompt_valid"] for item in batch], dim=0),
        "sample_weight": torch.tensor([item["sample_weight"] for item in batch], dtype=torch.float32),
        **{key: [item[key] for item in batch] for key in ["sample_id", "dataset", "domain", "split", "group_id", "difficulty_bucket", "image_rel", "mask_rel"]},
    }


def compute_hardness_weights(rows: Sequence[Dict[str, str]], dataset_root: Path, output_dir: Path) -> Dict[str, float]:
    cache_path = output_dir / "phase2_hardness_weights.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    scores: List[Tuple[str, float]] = []
    for row in rows:
        image_rel = row.get("dataset_root_relative_image_path") or row.get("repo_relative_image_path") or row.get("image_path")
        if not image_rel:
            continue
        image_path = dataset_root / str(image_rel)
        if not image_path.exists():
            continue
        with Image.open(image_path) as handle:
            arr = np.asarray(handle.convert("RGB"), dtype=np.float32)
        score = float(arr[..., 0].mean() - arr[..., 1].mean())
        scores.append((str(row.get("sample_id") or image_path.stem), score))
    if not scores:
        return {}
    values = np.array([score for _, score in scores], dtype=np.float32)
    threshold = float(np.percentile(values, 95.0))
    weights = {sample_id: (2.0 if score >= threshold else 1.0) for sample_id, score in scores}
    cache_path.write_text(json.dumps(weights, indent=2), encoding="utf-8")
    return weights


def build_sampler(rows: Sequence[Dict[str, str]], phase_kind: str, oversample_sbvpi: float, hardness_weights: Dict[str, float]):
    if phase_kind != "finetuning":
        return None
    weights = []
    for row in rows:
        dataset = str(row.get("dataset", "") or "").upper()
        sample_id = str(row.get("sample_id") or "")
        weight = oversample_sbvpi if dataset == "SBVPI" else 1.0
        weight *= hardness_weights.get(sample_id, 1.0)
        weights.append(weight)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def build_loaders(
    args: argparse.Namespace,
    dataset_root: Path,
    train_rows: Sequence[Dict[str, str]],
    val_rows: Sequence[Dict[str, str]],
    test_rows: Sequence[Dict[str, str]],
    phase_kind: str,
    hardness_weights: Optional[Dict[str, float]] = None,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    common_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "persistent_workers": args.persistent_workers and args.num_workers > 0,
        "collate_fn": collate_metadata,
    }
    train_ds = ManifestSegmentationDataset(train_rows, dataset_root, args.prompt_heatmap_size, True, phase_kind, hardness_weights)
    val_ds = ManifestSegmentationDataset(val_rows, dataset_root, args.prompt_heatmap_size, False, phase_kind)
    test_ds = ManifestSegmentationDataset(test_rows, dataset_root, args.prompt_heatmap_size, False, phase_kind) if test_rows else None
    sampler = build_sampler(train_rows, phase_kind, args.oversample_sbvpi, hardness_weights or {})
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=False, **common_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, **common_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, **common_kwargs) if test_ds is not None else None
    return train_loader, val_loader, test_loader


def boundary_target(mask: torch.Tensor) -> torch.Tensor:
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=mask.dtype, device=mask.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=mask.dtype, device=mask.device).view(1, 1, 3, 3)
    gx = F.conv2d(mask, sobel_x, padding=1)
    gy = F.conv2d(mask, sobel_y, padding=1)
    return (torch.sqrt(gx * gx + gy * gy + 1e-6) > 0).to(mask.dtype)


def soft_dice_loss_from_probs(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


class PDSAM2Criterion(nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.mse = nn.MSELoss(reduction="none")

    def _weighted_bce(self, logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        loss = self.bce(logits, targets).mean(dim=(1, 2, 3))
        return (loss * weights).mean()

    def _weighted_dice(self, probs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        loss = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
        return (loss * weights).mean()

    def _prompt_loss(self, logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, c, h, w = logits.shape
        if targets.shape[-2:] != (h, w):
            targets = F.interpolate(targets, size=(h, w), mode="bilinear", align_corners=False)
        log_probs = F.log_softmax(logits.flatten(2), dim=-1)
        target_probs = targets.flatten(2)
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        kl = F.kl_div(log_probs, target_probs, reduction="none").sum(dim=-1)
        denom = valid.sum().clamp_min(1.0)
        return (kl * valid).sum() / denom

    def forward(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        mask = batch["mask"]
        sample_weight = batch["sample_weight"].to(mask.device)
        hq_logits = outputs["hq_mask_logits"]
        aux_logits = outputs["aux_mask_logits"]
        edge_logits = outputs["edge_logits"]
        hq_probs = torch.sigmoid(hq_logits)
        aux_probs = torch.sigmoid(aux_logits)
        edge_tgt = boundary_target(mask)

        hq_bce = self._weighted_bce(hq_logits, mask, sample_weight)
        hq_dice = self._weighted_dice(hq_probs, mask, sample_weight)
        aux_bce = self._weighted_bce(aux_logits, mask, sample_weight)
        aux_dice = self._weighted_dice(aux_probs, mask, sample_weight)
        edge_bce = self._weighted_bce(edge_logits, edge_tgt, sample_weight)
        edge_dice = self._weighted_dice(torch.sigmoid(edge_logits), edge_tgt, sample_weight)
        edge_loss = 0.7 * edge_bce + 0.3 * edge_dice
        prompt_loss = self._prompt_loss(outputs["prompt_logits"], batch["prompt_target"].to(mask.device), batch["prompt_valid"].to(mask.device))

        actual_iou = ((hq_probs * mask).sum(dim=(1, 2, 3)) + 1e-6) / ((hq_probs + mask - hq_probs * mask).sum(dim=(1, 2, 3)) + 1e-6)
        pred_iou = outputs.get("iou_scores")
        if pred_iou is None:
            iou_loss = torch.zeros((), device=mask.device)
        else:
            pred_iou = pred_iou.reshape(pred_iou.shape[0], -1)[:, 0]
            iou_loss = (self.mse(pred_iou, actual_iou) * sample_weight).mean()

        total = (
            self.args.bce_loss_weight * hq_bce
            + self.args.dice_loss_weight * hq_dice
            + self.args.aux_loss_weight * (self.args.bce_loss_weight * aux_bce + self.args.dice_loss_weight * aux_dice)
            + self.args.edge_loss_weight * edge_loss
            + self.args.prop_loss_weight * prompt_loss
            + self.args.iou_loss_weight * iou_loss
        )
        return total, {
            "loss": float(total.detach().item()),
            "hq_bce": float(hq_bce.detach().item()),
            "hq_dice": float(hq_dice.detach().item()),
            "aux_bce": float(aux_bce.detach().item()),
            "aux_dice": float(aux_dice.detach().item()),
            "edge_loss": float(edge_loss.detach().item()),
            "prompt_loss": float(prompt_loss.detach().item()),
            "iou_loss": float(iou_loss.detach().item()),
        }


class AUCHistogram:
    def __init__(self, bins: int = 512) -> None:
        self.bins = bins
        self.pos_hist = np.zeros(self.bins, dtype=np.float64)
        self.neg_hist = np.zeros(self.bins, dtype=np.float64)

    def update(self, probs: torch.Tensor, targets: torch.Tensor) -> None:
        p = probs.detach().float().cpu().numpy().reshape(-1)
        t = (targets.detach().float().cpu().numpy().reshape(-1) >= 0.5).astype(np.uint8)
        idx = np.clip((p * (self.bins - 1)).astype(np.int64), 0, self.bins - 1)
        if t.any():
            self.pos_hist += np.bincount(idx[t == 1], minlength=self.bins)
        if (~t.astype(bool)).any():
            self.neg_hist += np.bincount(idx[t == 0], minlength=self.bins)

    def compute(self) -> Optional[float]:
        pos_total = float(self.pos_hist.sum())
        neg_total = float(self.neg_hist.sum())
        if pos_total <= 0.0 or neg_total <= 0.0:
            return None
        tps = np.cumsum(self.pos_hist[::-1])
        fps = np.cumsum(self.neg_hist[::-1])
        tpr = tps / pos_total
        fpr = fps / neg_total
        return float(np.trapz(tpr, fpr))


class ThresholdTuner:
    def __init__(self, thresholds: Sequence[float]) -> None:
        self.thresholds = torch.tensor(list(thresholds), dtype=torch.float32)
        n = len(self.thresholds)
        self.tp = torch.zeros(n, dtype=torch.float64)
        self.fp = torch.zeros(n, dtype=torch.float64)
        self.fn = torch.zeros(n, dtype=torch.float64)

    def update(self, probs: torch.Tensor, targets: torch.Tensor) -> None:
        th = self.thresholds.to(device=probs.device).view(-1, 1, 1, 1, 1)
        p = probs.unsqueeze(0) >= th
        t = targets.unsqueeze(0) >= 0.5
        self.tp += (p & t).sum(dim=(1, 2, 3, 4)).detach().cpu().to(torch.float64)
        self.fp += (p & ~t).sum(dim=(1, 2, 3, 4)).detach().cpu().to(torch.float64)
        self.fn += (~p & t).sum(dim=(1, 2, 3, 4)).detach().cpu().to(torch.float64)

    def best(self) -> Tuple[float, Dict[str, float]]:
        eps = 1e-6
        f1 = (2.0 * self.tp + eps) / (2.0 * self.tp + self.fp + self.fn + eps)
        iou = (self.tp + eps) / (self.tp + self.fp + self.fn + eps)
        precision = (self.tp + eps) / (self.tp + self.fp + eps)
        recall = (self.tp + eps) / (self.tp + self.fn + eps)
        idx = int(torch.argmax(f1).item())
        return float(self.thresholds[idx].item()), {"binary_f1": float(f1[idx].item()), "iou": float(iou[idx].item()), "precision": float(precision[idx].item()), "recall": float(recall[idx].item())}


class RunningMetrics:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.loss_sum = 0.0
        self.count = 0
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.soft_inter = 0.0
        self.soft_union = 0.0
        self.soft_f1_denom = 0.0
        self.auc = AUCHistogram()

    def update(self, loss: float, probs: torch.Tensor, targets: torch.Tensor) -> None:
        preds = (probs >= self.threshold).float()
        targets = (targets >= 0.5).float()
        self.tp += float((preds * targets).sum().item())
        self.fp += float((preds * (1.0 - targets)).sum().item())
        self.fn += float(((1.0 - preds) * targets).sum().item())
        self.loss_sum += float(loss)
        self.count += int(targets.shape[0])
        soft_inter = float((probs * targets).sum().item())
        probs_sum = float(probs.sum().item())
        targets_sum = float(targets.sum().item())
        self.soft_inter += soft_inter
        self.soft_union += probs_sum + targets_sum - soft_inter
        self.soft_f1_denom += probs_sum + targets_sum
        self.auc.update(probs, targets)

    def compute(self) -> Dict[str, Optional[float]]:
        eps = 1e-6
        precision = (self.tp + eps) / (self.tp + self.fp + eps)
        recall = (self.tp + eps) / (self.tp + self.fn + eps)
        iou = (self.tp + eps) / (self.tp + self.fp + self.fn + eps)
        f1 = (2.0 * self.tp + eps) / (2.0 * self.tp + self.fp + self.fn + eps)
        prob_iou = (self.soft_inter + eps) / (self.soft_union + eps)
        prob_f1 = (2.0 * self.soft_inter + eps) / (self.soft_f1_denom + eps)
        return {"loss": self.loss_sum / max(self.count, 1), "binary_f1": f1, "f1": f1, "iou": iou, "precision": precision, "recall": recall, "prob_f1": prob_f1, "probabilistic_f1": prob_f1, "prob_iou": prob_iou, "probabilistic_iou": prob_iou, "auc": self.auc.compute()}


def per_image_metrics(prob: np.ndarray, mask: np.ndarray, threshold: float) -> Dict[str, Optional[float]]:
    pred = (prob >= threshold).astype(np.uint8)
    mask = (mask >= 0.5).astype(np.uint8)
    tp = float(np.logical_and(pred == 1, mask == 1).sum())
    fp = float(np.logical_and(pred == 1, mask == 0).sum())
    fn = float(np.logical_and(pred == 0, mask == 1).sum())
    eps = 1e-6
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    binary_f1 = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    soft_inter = float((prob * mask).sum())
    prob_sum = float(prob.sum())
    mask_sum = float(mask.sum())
    prob_iou = (soft_inter + eps) / (prob_sum + mask_sum - soft_inter + eps)
    prob_f1 = (2.0 * soft_inter + eps) / (prob_sum + mask_sum + eps)
    auc_meter = AUCHistogram(bins=256)
    auc_meter.update(torch.from_numpy(prob), torch.from_numpy(mask.astype(np.float32)))
    return {"binary_f1": binary_f1, "f1": binary_f1, "iou": iou, "precision": precision, "recall": recall, "prob_f1": prob_f1, "probabilistic_f1": prob_f1, "prob_iou": prob_iou, "probabilistic_iou": prob_iou, "auc": auc_meter.compute()}


def summarize_per_image_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    names = ["binary_f1", "f1", "iou", "precision", "recall", "prob_f1", "probabilistic_f1", "prob_iou", "probabilistic_iou", "auc"]
    out: Dict[str, Any] = {"count": len(rows)}
    for name in names:
        vals = [float(row[name]) for row in rows if row.get(name) is not None and not math.isnan(float(row[name]))]
        out[name] = float(np.mean(vals)) if vals else None
    return out


def flatten_metrics(prefix: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                flat[f"{prefix}_{key}_{child_key}"] = child_value
        else:
            flat[f"{prefix}_{key}"] = value
    return flat


def create_thresholds(args: argparse.Namespace) -> List[float]:
    return list(np.linspace(args.threshold_min, args.threshold_max, args.threshold_steps, dtype=np.float32))


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        configured = getattr(autocast_context, "amp_dtype", "auto")
        dtype = torch.float16
        if configured == "bfloat16":
            dtype = torch.bfloat16
        elif configured == "auto" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def save_mask_png(path: Path, array01: np.ndarray) -> None:
    if array01.shape != (COMPETITION_HEIGHT, COMPETITION_WIDTH):
        image = Image.fromarray(np.clip(array01 * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
        image = image.resize((COMPETITION_WIDTH, COMPETITION_HEIGHT), Image.Resampling.BILINEAR)
        image.save(path)
        return
    Image.fromarray(np.clip(array01 * 255.0, 0.0, 255.0).astype(np.uint8), mode="L").save(path)


def build_prediction_stem(batch: Dict[str, Any], index: int) -> str:
    return sanitize_stem(str(batch["sample_id"][index]))


def predict_hq_probs(model: nn.Module, images: torch.Tensor, amp_enabled: bool, device: torch.device, tta_horizontal_flip: bool) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    with autocast_context(device, amp_enabled):
        outputs = model(images)
        probs = torch.sigmoid(outputs["hq_mask_logits"])
    if not tta_horizontal_flip:
        return probs, outputs
    flipped = torch.flip(images, dims=[3])
    with autocast_context(device, amp_enabled):
        flip_outputs = model(flipped)
        flip_probs = torch.sigmoid(torch.flip(flip_outputs["hq_mask_logits"], dims=[3]))
    return 0.5 * (probs + flip_probs), outputs


def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: PDSAM2Criterion, device: torch.device, amp_enabled: bool, threshold: float, tune_threshold: bool, thresholds: Sequence[float], save_preds_dir: Optional[Path], collect_per_image: bool, tta_horizontal_flip: bool) -> Dict[str, Any]:
    model.eval()
    global_metrics = RunningMetrics(threshold=threshold)
    per_dataset_metrics: Dict[str, RunningMetrics] = {}
    per_domain_metrics: Dict[str, RunningMetrics] = {}
    tuner = ThresholdTuner(thresholds) if tune_threshold else None
    per_image_rows: List[Dict[str, Any]] = []
    prob_dir = ensure_dir(save_preds_dir / "probabilities") if save_preds_dir is not None else None
    bin_dir = ensure_dir(save_preds_dir / "binary") if save_preds_dir is not None else None
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            batch_gpu = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}
            probs, outputs = predict_hq_probs(model, images, amp_enabled, device, tta_horizontal_flip)
            loss, _ = criterion(outputs, batch_gpu)
            masks = batch_gpu["mask"]
            global_metrics.update(float(loss.item()) * images.shape[0], probs, masks)
            if tuner is not None:
                tuner.update(probs, masks)
            probs_cpu = probs.detach().float().cpu()
            masks_cpu = masks.detach().float().cpu()
            for i in range(images.shape[0]):
                dataset_name = batch["dataset"][i]
                domain_name = batch["domain"][i]
                per_dataset_metrics.setdefault(dataset_name, RunningMetrics(threshold=threshold)).update(float(loss.item()), probs_cpu[i : i + 1], masks_cpu[i : i + 1])
                per_domain_metrics.setdefault(domain_name, RunningMetrics(threshold=threshold)).update(float(loss.item()), probs_cpu[i : i + 1], masks_cpu[i : i + 1])
                if collect_per_image or save_preds_dir is not None:
                    prob_np = probs_cpu[i, 0].numpy()
                    mask_np = masks_cpu[i, 0].numpy()
                    row = {"sample_id": batch["sample_id"][i], "dataset": dataset_name, "domain": domain_name, "split": batch["split"][i], "group_id": batch["group_id"][i], "difficulty_bucket": batch["difficulty_bucket"][i], "image_path": batch["image_rel"][i], "mask_path": batch["mask_rel"][i], "threshold": threshold}
                    row.update(per_image_metrics(prob_np, mask_np, threshold))
                    per_image_rows.append(row)
                if save_preds_dir is not None and prob_dir is not None and bin_dir is not None:
                    stem = build_prediction_stem(batch, i)
                    prob_np = probs_cpu[i, 0].numpy()
                    bin_np = (prob_np >= threshold).astype(np.float32)
                    save_mask_png(prob_dir / f"{stem}.png", prob_np)
                    save_mask_png(bin_dir / f"{stem}.png", bin_np)
    global_summary = global_metrics.compute()
    selected_threshold = threshold
    if tuner is not None:
        selected_threshold, tuned = tuner.best()
        global_summary.update({"tuned_threshold": selected_threshold, "tuned_binary_f1": tuned["binary_f1"], "tuned_f1": tuned["binary_f1"], "tuned_iou": tuned["iou"], "tuned_precision": tuned["precision"], "tuned_recall": tuned["recall"]})
    return {"metrics": global_summary, "per_dataset": {name: metric.compute() for name, metric in per_dataset_metrics.items()}, "per_domain": {name: metric.compute() for name, metric in per_domain_metrics.items()}, "per_image_rows": per_image_rows, "selected_threshold": selected_threshold}


def run_train_epoch(model: nn.Module, loader: DataLoader, criterion: PDSAM2Criterion, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler, scaler: torch.cuda.amp.GradScaler, device: torch.device, amp_enabled: bool, accumulation_steps: int, max_grad_norm: float, threshold: float) -> Dict[str, Any]:
    model.train()
    metrics = RunningMetrics(threshold=threshold)
    optimizer.zero_grad(set_to_none=True)
    steps_in_epoch = 0
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        batch_gpu = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}
        with autocast_context(device, amp_enabled):
            outputs = model(images)
            loss, _ = criterion(outputs, batch_gpu)
            loss_for_backward = loss / accumulation_steps
        scaler.scale(loss_for_backward).backward()
        if step % accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            steps_in_epoch += 1
        metrics.update(float(loss.item()) * images.shape[0], torch.sigmoid(outputs["hq_mask_logits"]).detach(), batch_gpu["mask"].detach())
    summary = metrics.compute()
    summary["optimizer_steps"] = steps_in_epoch
    return summary


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler, scaler: torch.cuda.amp.GradScaler, epoch: int, best_metric: float, best_threshold: float, args: argparse.Namespace, extra: Optional[Dict[str, Any]] = None) -> None:
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "best_metric": best_metric, "best_threshold": best_threshold, "args": vars(args), **(extra or {})}, path)


def maybe_resume(args: argparse.Namespace, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler, scaler: torch.cuda.amp.GradScaler, device: torch.device, logger: logging.Logger) -> Tuple[int, float, float]:
    start_epoch = 1
    best_metric = -float("inf")
    best_threshold = 0.5
    if args.resume:
        payload = torch.load(args.resume, map_location=device)
        model.load_state_dict(payload["model"], strict=False)
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_metric = float(payload.get("best_metric", best_metric))
        best_threshold = float(payload.get("best_threshold", best_threshold))
        logger.info("Resumed checkpoint %s", args.resume)
        return start_epoch, best_metric, best_threshold
    if infer_phase_kind(args.phase_name) == "finetuning":
        init_path = Path(args.init_checkpoint).resolve() if args.init_checkpoint else None
        if init_path is None or not init_path.exists():
            raise FileNotFoundError("Finetuning requires --init-checkpoint from phase-1 pretraining.")
        payload = torch.load(init_path, map_location=device)
        model.load_state_dict(payload["model"], strict=False)
        best_threshold = float(payload.get("best_threshold", best_threshold))
        logger.info("Initialized finetuning from %s", str(init_path))
    return start_epoch, best_metric, best_threshold


def group_summary(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    groups = sorted({str(row.get(key, "unknown") or "unknown") for row in rows})
    return {name: summarize_per_image_rows([row for row in rows if str(row.get(key, "unknown") or "unknown") == name]) for name in groups}


def initialize_lazy_modules(model: nn.Module, device: torch.device, logger: logging.Logger) -> None:
    try:
        dummy = torch.zeros((1, 3, COMPETITION_HEIGHT, COMPETITION_WIDTH), device=device, dtype=torch.float32)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(dummy)
        if was_training:
            model.train()
    except Exception as exc:
        logger.warning("Lazy module initialization forward failed: %s", exc)


def count_parameters(parameters: Iterable[torch.nn.Parameter]) -> int:
    total = 0
    for param in parameters:
        try:
            total += int(param.numel())
        except ValueError:
            continue
    return total


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    train_manifest = Path(args.train_manifest).resolve()
    val_manifest = Path(args.val_manifest).resolve()
    test_manifest = Path(args.test_manifest).resolve() if args.test_manifest else None
    output_dir = ensure_dir(Path(args.output_dir).resolve())
    logger = setup_logger(output_dir / "train.log")
    device = resolve_device(args.device)
    phase_kind = infer_phase_kind(args.phase_name)
    autocast_context.amp_dtype = args.amp_dtype
    train_rows = read_manifest(train_manifest, args.limit_train)
    val_rows = read_manifest(val_manifest, args.limit_val)
    test_rows = read_manifest(test_manifest, args.limit_test) if test_manifest else []
    if not train_rows or not val_rows:
        raise ValueError("Train and val manifests must be non-empty")
    hardness_weights = compute_hardness_weights(train_rows, dataset_root, output_dir) if phase_kind == "finetuning" else {}
    train_loader, val_loader, test_loader = build_loaders(args, dataset_root, train_rows, val_rows, test_rows, phase_kind, hardness_weights)

    model = PDSAM2(args).to(device)
    initialize_lazy_modules(model, device, logger)
    criterion = PDSAM2Criterion(args)
    named_params = list(model.named_parameters())
    param_groups = [
        {"params": [p for n, p in named_params if p.requires_grad and "hq_head" in n], "lr": args.learning_rate, "weight_decay": args.weight_decay},
        {"params": [p for n, p in named_params if p.requires_grad and "prompt_proposer" in n], "lr": args.learning_rate, "weight_decay": args.weight_decay},
        {"params": [p for n, p in named_params if p.requires_grad and ("vision_encoder" in n or "mask_decoder" in n)], "lr": args.lora_learning_rate, "weight_decay": args.weight_decay},
        {"params": [p for n, p in named_params if p.requires_grad and all(tag not in n for tag in ["hq_head", "prompt_proposer", "vision_encoder", "mask_decoder"])], "lr": args.decoder_learning_rate, "weight_decay": args.weight_decay},
    ]
    param_groups = [group for group in param_groups if group["params"]]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(len(train_loader) / args.accumulation_steps)
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[group["lr"] for group in param_groups], total_steps=total_steps, pct_start=args.warmup_ratio, anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    start_epoch, best_metric, best_threshold = maybe_resume(args, model, optimizer, scheduler, scaler, device, logger)

    total_params = count_parameters(model.parameters())
    trainable_params = count_parameters([p for p in model.parameters() if p.requires_grad])
    config = vars(args).copy()
    config.update({"resolved_dataset_root": str(dataset_root), "resolved_train_manifest": str(train_manifest), "resolved_val_manifest": str(val_manifest), "resolved_test_manifest": str(test_manifest) if test_manifest else "", "phase_kind": phase_kind, "train_dataset_counts": manifest_domain_summary(train_rows), "val_dataset_counts": manifest_domain_summary(val_rows), "test_dataset_counts": manifest_domain_summary(test_rows), "total_parameters": total_params, "trainable_parameters": trainable_params, "lora_modules": model.lora_modules})
    write_json(output_dir / "config.json", config)

    logger.info("Starting %s on %s", args.phase_name, device)
    logger.info("Train=%d Val=%d Test=%d", len(train_rows), len(val_rows), len(test_rows))
    logger.info("Trainable params: %d / %d", trainable_params, total_params)
    if device.type == "cuda":
        resolved_amp = args.amp_dtype
        if resolved_amp == "auto":
            resolved_amp = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        logger.info("AMP dtype: %s", resolved_amp)
        logger.info(
            "Memory guidance: SAM2 1024^2 at batch 8 can peak around 22-26 GB without checkpointing and ~12-14 GB with checkpointing."
        )
        logger.info(
            "OOM fallback: switch from batch_size=%d accumulation_steps=%d to batch_size=%d accumulation_steps=%d to keep effective batch 16.",
            args.batch_size,
            args.accumulation_steps,
            args.oom_fallback_batch_size,
            args.oom_fallback_accumulation_steps,
        )
    thresholds = create_thresholds(args)
    history_rows: List[Dict[str, Any]] = []
    history_json_rows: List[Dict[str, Any]] = []
    shadow_loader = test_loader if phase_kind == "pretraining" and test_loader is not None else None
    selector_loader = shadow_loader if shadow_loader is not None else val_loader
    selector_name = "shadow_real_val" if shadow_loader is not None else "val"
    best_epoch = 0

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        try:
            train_metrics = run_train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, args.amp, args.accumulation_steps, args.max_grad_norm, best_threshold)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and device.type == "cuda":
                logger.error(
                    "CUDA OOM during training. Retry with --batch-size %d --accumulation-steps %d to keep effective batch 16.",
                    args.oom_fallback_batch_size,
                    args.oom_fallback_accumulation_steps,
                )
            raise
        selector_eval = evaluate_loader(model, selector_loader, criterion, device, args.amp, best_threshold, args.tune_threshold, thresholds, None, False, False)
        epoch_threshold = float(selector_eval["selected_threshold"]) if args.tune_threshold else best_threshold
        if args.tune_threshold and abs(epoch_threshold - best_threshold) > 1e-8:
            selector_eval = evaluate_loader(model, selector_loader, criterion, device, args.amp, epoch_threshold, False, thresholds, None, False, False)
        aux_val_eval = evaluate_loader(model, val_loader, criterion, device, args.amp, epoch_threshold, False, thresholds, None, False, False) if shadow_loader is not None else None
        selector_metric = float(selector_eval["metrics"].get("binary_f1", selector_eval["metrics"].get("f1", 0.0)))
        improved = selector_metric > best_metric
        if improved:
            best_metric = selector_metric
            best_threshold = epoch_threshold
            best_epoch = epoch
            save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, best_metric, best_threshold, args, {"selector_name": selector_name})
        save_checkpoint(output_dir / "last.pt", model, optimizer, scheduler, scaler, epoch, best_metric, best_threshold, args, {"selector_name": selector_name})
        if args.save_every_epoch:
            save_checkpoint(output_dir / f"epoch_{epoch:03d}.pt", model, optimizer, scheduler, scaler, epoch, best_metric, best_threshold, args, {"selector_name": selector_name})
        epoch_record = {"epoch": epoch, "learning_rate": current_lr(optimizer), "epoch_seconds": time.time() - epoch_start, "threshold": epoch_threshold, **flatten_metrics("train", train_metrics), **flatten_metrics(selector_name, selector_eval["metrics"]), "best_threshold_so_far": best_threshold, "best_metric_so_far": best_metric, "improved": improved}
        if aux_val_eval is not None:
            epoch_record.update(flatten_metrics("val", aux_val_eval["metrics"]))
        epoch_json: Dict[str, Any] = {"epoch": epoch, "train": train_metrics, selector_name: selector_eval["metrics"], f"{selector_name}_per_dataset": selector_eval["per_dataset"], f"{selector_name}_per_domain": selector_eval["per_domain"], "best_threshold_so_far": best_threshold, "best_metric_so_far": best_metric, "improved": improved}
        if aux_val_eval is not None:
            epoch_json["val"] = aux_val_eval["metrics"]
            epoch_json["val_per_dataset"] = aux_val_eval["per_dataset"]
            epoch_json["val_per_domain"] = aux_val_eval["per_domain"]
        history_rows.append(epoch_record)
        history_json_rows.append(epoch_json)
        write_csv(output_dir / "history.csv", history_rows)
        write_json(output_dir / "history.json", history_json_rows)
        write_json(output_dir / f"metrics_epoch_{epoch:03d}.json", epoch_json)
        logger.info(json.dumps(epoch_record, default=float))

    best_ckpt = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"], strict=False)
    best_threshold = float(best_ckpt.get("best_threshold", best_threshold))
    summary: Dict[str, Any] = {"phase_name": args.phase_name, "phase_kind": phase_kind, "dataset_root": str(dataset_root), "train_manifest": str(train_manifest), "val_manifest": str(val_manifest), "test_manifest": str(test_manifest) if test_manifest else "", "output_dir": str(output_dir), "device": str(device), "model_name": args.model_name, "resolved_model_name": args.sam_model_name, "image_width": COMPETITION_WIDTH, "image_height": COMPETITION_HEIGHT, "best_epoch": best_epoch, "best_selector_metric": best_metric, "best_threshold": best_threshold, "selector_name": selector_name, "train_samples": len(train_rows), "val_samples": len(val_rows), "test_samples": len(test_rows), "train_dataset_counts": manifest_domain_summary(train_rows), "val_dataset_counts": manifest_domain_summary(val_rows), "test_dataset_counts": manifest_domain_summary(test_rows), "total_parameters": total_params, "trainable_parameters": trainable_params, "artifacts": {"config_json": str(output_dir / "config.json"), "history_csv": str(output_dir / "history.csv"), "history_json": str(output_dir / "history.json"), "train_log": str(output_dir / "train.log"), "best_checkpoint": str(output_dir / "best.pt"), "last_checkpoint": str(output_dir / "last.pt"), "summary_json": str(output_dir / "summary.json")}}

    final_val_eval = evaluate_loader(model, val_loader, criterion, device, args.amp, best_threshold, False, thresholds, (output_dir / "val_predictions") if args.save_preds else None, args.save_preds, args.tta_horizontal_flip)
    summary["final_val_metrics"] = final_val_eval["metrics"]
    summary["final_val_per_dataset"] = final_val_eval["per_dataset"]
    summary["final_val_per_domain"] = final_val_eval["per_domain"]
    if test_loader is not None:
        test_pred_dir = output_dir / "test_predictions"
        final_test_eval = evaluate_loader(model, test_loader, criterion, device, args.amp, best_threshold, False, thresholds, test_pred_dir if args.save_preds else None, True, args.tta_horizontal_flip)
        per_image_rows = final_test_eval["per_image_rows"]
        write_csv(output_dir / "test_per_image_metrics.csv", per_image_rows)
        test_metrics = {"threshold": best_threshold, "micro": final_test_eval["metrics"], "micro_per_dataset": final_test_eval["per_dataset"], "micro_per_domain": final_test_eval["per_domain"], "macro_all": summarize_per_image_rows(per_image_rows), "macro_by_dataset": group_summary(per_image_rows, "dataset"), "macro_by_domain": group_summary(per_image_rows, "domain"), "macro_real": summarize_per_image_rows([row for row in per_image_rows if str(row.get("domain", "")).lower() == "real"]), "macro_synthetic": summarize_per_image_rows([row for row in per_image_rows if str(row.get("domain", "")).lower() == "synthetic"]), "macro_MASD": summarize_per_image_rows([row for row in per_image_rows if str(row.get("dataset", "")).upper() == "MASD"]), "macro_SBVPI": summarize_per_image_rows([row for row in per_image_rows if str(row.get("dataset", "")).upper() == "SBVPI"]), "artifacts": {"per_image_csv": str(output_dir / "test_per_image_metrics.csv"), "probability_masks_dir": str(test_pred_dir / "probabilities"), "binary_masks_dir": str(test_pred_dir / "binary")}}
        write_json(output_dir / "test_metrics.json", test_metrics)
        summary["test_metrics"] = test_metrics
    write_json(output_dir / "summary.json", summary)
    logger.info("Run complete: %s", str(output_dir / "summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

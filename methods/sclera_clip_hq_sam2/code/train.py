from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import inspect
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps

try:
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode
except Exception:
    TF = None
    InterpolationMode = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except ImportError as exc:
    raise RuntimeError("This train.py requires PyTorch.") from exc


COMP_W = 400
COMP_H = 300
SAM2_SIZE = 1024
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DOMAIN_TO_INDEX = {"SYNCROI": 0, "MASD": 1, "SBVPI": 2}
INDEX_TO_DOMAIN = {v: k for k, v in DOMAIN_TO_INDEX.items()}
TEXT_GROUPS = {
    "sclera": [
        "white sclera region of a human eye",
        "visible sclera tissue around the iris",
        "the white part of the eye",
    ],
    "iris_pupil": [
        "dark iris and black pupil",
        "colored iris region, not sclera",
    ],
    "eyelid_skin": [
        "eyelid skin and eyelashes, not sclera",
        "skin around the eye",
    ],
    "background": [
        "background outside the eye",
        "non-eye image background",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hosted-ready ScleraCLIP-HQ-SAM2 trainer for SSBC2026 Track 1"
    )
    parser.add_argument("--dataset-root", default="", help="Dataset root directory")
    parser.add_argument("--train-manifest", default="", help="Phase train manifest CSV")
    parser.add_argument("--val-manifest", default="", help="Phase validation manifest CSV")
    parser.add_argument("--test-manifest", default="", help="Optional final test manifest CSV")
    parser.add_argument("--shadow-val-manifest", default="", help="Optional phase-1 shadow real val CSV")
    parser.add_argument("--replay-manifest", default="", help="Optional SynCROI replay manifest for phase 2")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--phase-name",
        default="phase1_pretrain",
        choices=["phase1_pretrain", "phase2_finetune"],
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--resume", default="")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-preds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--sam2-model-name", default="facebook/sam2.1-hiera-base-plus")
    parser.add_argument("--sam2-input-size", type=int, default=SAM2_SIZE)
    parser.add_argument("--mock-backbone", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--allow-backbone-fallback", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--debug-sync-cuda", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--debug-lora-grads", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--domain-lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--domain-gate-hidden-dim", type=int, default=256)
    parser.add_argument("--decoder-channels", type=int, default=256)
    parser.add_argument("--refinement-channels", type=int, default=128)
    parser.add_argument("--native-stem-channels", type=int, default=32)
    parser.add_argument("--decoder-dropout", type=float, default=0.10)

    parser.add_argument("--text-bank-path", default="")
    parser.add_argument("--clip-text-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--text-temperature", type=float, default=0.07)
    parser.add_argument("--random-text-bank-in-smoke", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--decoder-learning-rate", type=float, default=2e-4)
    parser.add_argument("--text-learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-learning-rate", type=float, default=1e-4)
    parser.add_argument("--domain-lora-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=-1.0)

    parser.add_argument("--bce-loss-weight", type=float, default=1.0)
    parser.add_argument("--dice-loss-weight", type=float, default=1.0)
    parser.add_argument("--edge-loss-weight", type=float, default=0.35)
    parser.add_argument("--aux-1-4-loss-weight", type=float, default=0.30)
    parser.add_argument("--aux-1-8-loss-weight", type=float, default=0.20)
    parser.add_argument("--text-loss-weight", type=float, default=0.10)
    parser.add_argument("--domain-loss-weight", type=float, default=0.05)
    parser.add_argument("--consistency-loss-weight", type=float, default=0.05)
    parser.add_argument("--consistency-start-epoch", type=int, default=5)

    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--phase2-target-masd", type=float, default=0.45)
    parser.add_argument("--phase2-target-sbvpi", type=float, default=0.40)
    parser.add_argument("--phase2-target-syncroi", type=float, default=0.15)

    parser.add_argument("--threshold-min", type=float, default=0.30)
    parser.add_argument("--threshold-max", type=float, default=0.70)
    parser.add_argument("--threshold-step", type=float, default=0.025)
    parser.add_argument("--threshold-fine-radius", type=float, default=0.03)
    parser.add_argument("--threshold-fine-step", type=float, default=0.005)
    parser.add_argument("--calibrate-threshold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tta-horizontal-flip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-postprocess", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--log-every-batches", type=int, default=50)

    parser.add_argument("--post-min-component-area", type=int, default=20)
    parser.add_argument("--post-fill-hole-area", type=int, default=50)
    parser.add_argument("--post-closing-radius", type=int, default=1)

    parser.add_argument("--smoke", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--smoke-generate-data", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--smoke-samples", type=int, default=8)
    parser.add_argument("--smoke-threshold-calibration", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.phase_name == "phase1_pretrain":
        args.ema_decay = 0.999 if args.ema_decay <= 0 else args.ema_decay
        args.epochs = 20 if args.epochs == 20 else args.epochs
        args.lora_learning_rate = 1e-4 if parser.get_default("lora_learning_rate") == args.lora_learning_rate else args.lora_learning_rate
        args.domain_lora_learning_rate = 1e-4 if parser.get_default("domain_lora_learning_rate") == args.domain_lora_learning_rate else args.domain_lora_learning_rate
        args.decoder_learning_rate = 2e-4 if parser.get_default("decoder_learning_rate") == args.decoder_learning_rate else args.decoder_learning_rate
        args.text_learning_rate = 2e-4 if parser.get_default("text_learning_rate") == args.text_learning_rate else args.text_learning_rate
        args.warmup_ratio = 0.05 if parser.get_default("warmup_ratio") == args.warmup_ratio else args.warmup_ratio
    else:
        args.ema_decay = 0.9995 if args.ema_decay <= 0 else args.ema_decay
        if parser.get_default("lora_learning_rate") == args.lora_learning_rate:
            args.lora_learning_rate = 5e-5
        if parser.get_default("domain_lora_learning_rate") == args.domain_lora_learning_rate:
            args.domain_lora_learning_rate = 8e-5
        if parser.get_default("decoder_learning_rate") == args.decoder_learning_rate:
            args.decoder_learning_rate = 1e-4
        if parser.get_default("text_learning_rate") == args.text_learning_rate:
            args.text_learning_rate = 1e-4
        if parser.get_default("warmup_ratio") == args.warmup_ratio:
            args.warmup_ratio = 0.03
        if parser.get_default("epochs") == args.epochs:
            args.epochs = 30
    if args.smoke:
        args.limit_train = args.limit_train or min(args.smoke_samples, 6)
        args.limit_val = args.limit_val or min(max(2, args.smoke_samples // 2), 4)
        args.limit_test = args.limit_test or min(max(2, args.smoke_samples // 2), 4)
    return args


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
    try:
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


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
    logger = logging.getLogger("sclera_clip_hq_sam2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sanitize_stem(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in text).strip("._") or "sample"


def manifest_rows(path: Path, limit: int = 0) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:limit] if limit and limit > 0 else rows


def infer_dataset_name(row: Dict[str, str], image_rel: str) -> str:
    dataset = str(row.get("dataset", "") or "").strip()
    if dataset:
        return dataset.upper()
    name = image_rel.upper()
    if "MASD" in name:
        return "MASD"
    if "SBVPI" in name:
        return "SBVPI"
    return "SYNCROI"


def infer_domain_name(dataset_name: str, row: Dict[str, str]) -> str:
    domain = str(row.get("domain", "") or "").strip().lower()
    if domain:
        return domain
    return "real" if dataset_name in {"MASD", "SBVPI"} else "synthetic"


def resolve_manifest_path(p: str) -> Optional[Path]:
    if not p:
        return None
    return Path(p).expanduser().resolve()


def locate_default_text_bank(output_dir: Path) -> Path:
    return output_dir / "text_bank.pt"


def hosted_manifest_neighbor(manifest_path: Optional[Path], filename: str) -> Optional[Path]:
    if manifest_path is None:
        return None
    candidates = [
        manifest_path.parent / filename,
        manifest_path.parent.parent / "manifests" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def auto_wire_phase_manifests(args: argparse.Namespace) -> argparse.Namespace:
    train_manifest = resolve_manifest_path(args.train_manifest)
    val_manifest = resolve_manifest_path(args.val_manifest)
    test_manifest = resolve_manifest_path(args.test_manifest)
    shadow_manifest = resolve_manifest_path(args.shadow_val_manifest)
    replay_manifest = resolve_manifest_path(args.replay_manifest)

    if args.phase_name == "phase1_pretrain":
        if shadow_manifest is None:
            shadow_manifest = hosted_manifest_neighbor(train_manifest or val_manifest, "phase1_shadow_val_real.csv")
        if test_manifest is None and shadow_manifest is not None:
            test_manifest = shadow_manifest
    else:
        if replay_manifest is None and args.replay_ratio > 0:
            replay_manifest = hosted_manifest_neighbor(train_manifest or val_manifest, "phase1_pretrain_train_synthetic.csv")
        if test_manifest is None:
            test_manifest = hosted_manifest_neighbor(train_manifest or val_manifest, "final_test_all.csv")

    args.train_manifest = str(train_manifest) if train_manifest else args.train_manifest
    args.val_manifest = str(val_manifest) if val_manifest else args.val_manifest
    args.test_manifest = str(test_manifest) if test_manifest else args.test_manifest
    args.shadow_val_manifest = str(shadow_manifest) if shadow_manifest else args.shadow_val_manifest
    args.replay_manifest = str(replay_manifest) if replay_manifest else args.replay_manifest
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.smoke and args.smoke_generate_data:
        return
    for field in ("dataset_root", "train_manifest", "val_manifest"):
        if not getattr(args, field):
            raise ValueError(f"--{field.replace('_', '-')} is required unless --smoke --smoke-generate-data is used")
    if args.sam2_input_size != 1024:
        raise ValueError("This pipeline is fixed to SAM2 native 1024 input")
    if args.batch_size < 1 or args.accumulation_steps < 1:
        raise ValueError("--batch-size and --accumulation-steps must be >= 1")


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_grad_scaler(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision == "fp16"
    return torch.amp.GradScaler("cuda", enabled=enabled)


def tensor_memory_gb(device: torch.device) -> Dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "cuda_allocated_gb": float(torch.cuda.memory_allocated(device) / (1024**3)),
        "cuda_reserved_gb": float(torch.cuda.memory_reserved(device) / (1024**3)),
        "cuda_max_allocated_gb": float(torch.cuda.max_memory_allocated(device) / (1024**3)),
    }


def normalize_image_np(image_np: np.ndarray) -> np.ndarray:
    return (image_np - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)


def pil_to_tensor_rgb01(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


def pil_mask_to_tensor(mask: Image.Image) -> torch.Tensor:
    arr = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def resize_and_pad(image: Image.Image, out_size: Tuple[int, int], fill: int | Tuple[int, int, int], interpolation: int) -> Tuple[Image.Image, Dict[str, int]]:
    out_w, out_h = out_size
    in_w, in_h = image.size
    scale = min(out_w / max(in_w, 1), out_h / max(in_h, 1))
    new_w = max(1, int(round(in_w * scale)))
    new_h = max(1, int(round(in_h * scale)))
    left = (out_w - new_w) // 2
    top = (out_h - new_h) // 2
    resized = image.resize((new_w, new_h), interpolation)
    canvas = Image.new(image.mode, (out_w, out_h), fill)
    canvas.paste(resized, (left, top))
    return canvas, {
        "in_w": in_w,
        "in_h": in_h,
        "new_w": new_w,
        "new_h": new_h,
        "pad_left": left,
        "pad_top": top,
        "out_w": out_w,
        "out_h": out_h,
    }


def make_affine_params() -> Tuple[float, Tuple[int, int], float, Tuple[float, float]]:
    angle = random.uniform(-15.0, 15.0)
    translate = (
        int(round(random.uniform(-0.08, 0.08) * COMP_W)),
        int(round(random.uniform(-0.08, 0.08) * COMP_H)),
    )
    scale = random.uniform(0.85, 1.15)
    shear = (random.uniform(-5.0, 5.0), 0.0)
    return angle, translate, scale, shear


def affine_matrix_inverse(
    center: Tuple[float, float], angle: float, translate: Tuple[float, float], scale: float, shear_x: float
) -> Tuple[float, float, float, float, float, float]:
    cx, cy = center
    angle = math.radians(angle)
    shear_x = math.radians(shear_x)
    a = scale * math.cos(angle)
    b = -scale * math.sin(angle + shear_x)
    d = scale * math.sin(angle)
    e = scale * math.cos(angle + shear_x)
    c = cx + translate[0] - a * cx - b * cy
    f = cy + translate[1] - d * cx - e * cy
    mat = np.array([[a, b, c], [d, e, f], [0.0, 0.0, 1.0]], dtype=np.float64)
    inv = np.linalg.inv(mat)
    return (
        float(inv[0, 0]),
        float(inv[0, 1]),
        float(inv[0, 2]),
        float(inv[1, 0]),
        float(inv[1, 1]),
        float(inv[1, 2]),
    )


def apply_geometric_aug(image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
    if random.random() < 0.5:
        image = ImageOps.mirror(image)
        mask = ImageOps.mirror(mask)
    angle, translate, scale, shear = make_affine_params()
    image = ImageOps.pad(image, (COMP_W, COMP_H), color=(0, 0, 0), method=Image.Resampling.BILINEAR)
    mask = ImageOps.pad(mask, (COMP_W, COMP_H), color=0, method=Image.Resampling.NEAREST)
    if TF is not None and InterpolationMode is not None:
        image = TF.affine(
            image,
            angle=angle,
            translate=translate,
            scale=scale,
            shear=shear,
            interpolation=InterpolationMode.BILINEAR,
            fill=(0, 0, 0),
        )
        mask = TF.affine(
            mask,
            angle=angle,
            translate=translate,
            scale=scale,
            shear=shear,
            interpolation=InterpolationMode.NEAREST,
            fill=0,
        )
    else:
        coeffs = affine_matrix_inverse((COMP_W * 0.5, COMP_H * 0.5), angle, translate, scale, shear[0])
        image = image.transform((COMP_W, COMP_H), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
        mask = mask.transform((COMP_W, COMP_H), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.NEAREST, fillcolor=0)
    if random.random() < 0.10:
        coeffs = [
            1 + random.uniform(-0.03, 0.03), random.uniform(-0.02, 0.02), random.uniform(-6, 6),
            random.uniform(-0.02, 0.02), 1 + random.uniform(-0.03, 0.03), random.uniform(-6, 6),
            random.uniform(-0.0002, 0.0002), random.uniform(-0.0002, 0.0002),
        ]
        image = image.transform((COMP_W, COMP_H), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
        mask = mask.transform((COMP_W, COMP_H), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.NEAREST, fillcolor=0)
    return image, mask


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    import io

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def add_noise(image: Image.Image, sigma: float) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32)
    arr = np.clip(arr + np.random.normal(0.0, sigma, size=arr.shape), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def clahe_like(image: Image.Image) -> Image.Image:
    y = image.convert("L")
    y = ImageOps.equalize(y)
    eq_rgb = Image.merge("RGB", (y, y, y))
    return Image.blend(eq_rgb, image, alpha=0.65)


def add_eyelash_lines(image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for _ in range(random.randint(1, 3)):
        x0 = random.randint(0, COMP_W - 1)
        y0 = random.randint(0, COMP_H // 2)
        x1 = x0 + random.randint(-50, 50)
        y1 = y0 + random.randint(10, 40)
        draw.line((x0, y0, x1, y1), fill=(random.randint(0, 30),) * 3, width=random.randint(1, 3))
    return canvas, mask


def add_specular(image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
    overlay = Image.new("L", (COMP_W, COMP_H), 0)
    draw = ImageDraw.Draw(overlay)
    x = random.randint(0, COMP_W - 1)
    y = random.randint(0, COMP_H - 1)
    r = random.randint(4, 18)
    draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=random.uniform(3, 8)))
    bright = ImageEnhance.Brightness(image).enhance(random.uniform(1.1, 1.35))
    return Image.composite(bright, image, overlay), mask


def add_occluding_lid(image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
    img = image.copy()
    m = mask.copy()
    img_draw = ImageDraw.Draw(img)
    mask_draw = ImageDraw.Draw(m)
    upper = random.random() < 0.5
    h = random.randint(18, 48)
    if upper:
        poly = [(0, 0), (COMP_W, 0), (COMP_W, h + random.randint(-10, 10)), (0, h + random.randint(-10, 10))]
    else:
        poly = [(0, COMP_H - h), (COMP_W, COMP_H - h + random.randint(-10, 10)), (COMP_W, COMP_H), (0, COMP_H)]
    shade = random.randint(0, 45)
    img_draw.polygon(poly, fill=(shade, shade, shade))
    mask_draw.polygon(poly, fill=0)
    return img, m


def apply_photometric_aug(image: Image.Image) -> Image.Image:
    if random.random() < 0.50:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.50:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.40:
        image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
    if random.random() < 0.20:
        image = add_noise(image, sigma=random.uniform(3.0, 12.0))
    if random.random() < 0.15:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.5)))
    if random.random() < 0.10:
        image = image.filter(ImageFilter.BoxBlur(radius=random.uniform(0.5, 1.2)))
    if random.random() < 0.25:
        image = jpeg_roundtrip(image, quality=random.randint(45, 95))
    if random.random() < 0.15:
        image = clahe_like(image)
    gamma = random.uniform(0.75, 1.35)
    lut = [min(255, max(0, int(round(((i / 255.0) ** gamma) * 255.0)))) for i in range(256)]
    return image.point(lut * 3)


@dataclass
class SampleRecord:
    row: Dict[str, str]
    image_path: Path
    mask_path: Path
    dataset_name: str
    domain_name: str


class ManifestSegmentationDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, str]], dataset_root: Path, train_mode: bool) -> None:
        self.rows = list(rows)
        self.dataset_root = dataset_root
        self.train_mode = train_mode

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_rel(self, row: Dict[str, str], keys: Sequence[str], kind: str) -> str:
        for key in keys:
            value = str(row.get(key, "") or "").strip()
            if value:
                return value
        raise KeyError(f"Missing {kind} path. Expected one of {keys}")

    def _resolve_paths(self, row: Dict[str, str]) -> SampleRecord:
        image_rel = self._resolve_rel(row, ["dataset_root_relative_image_path", "repo_relative_image_path", "image_path"], "image")
        mask_rel = self._resolve_rel(row, ["dataset_root_relative_mask_path", "repo_relative_mask_path", "mask_path"], "mask")
        dataset_name = infer_dataset_name(row, image_rel)
        domain_name = infer_domain_name(dataset_name, row)
        image_path = (self.dataset_root / image_rel).resolve()
        mask_path = (self.dataset_root / mask_rel).resolve()
        if not image_path.exists() or not mask_path.exists():
            alt_image = (self.dataset_root / Path(image_rel).name).resolve()
            alt_mask = (self.dataset_root / Path(mask_rel).name).resolve()
            if image_path.exists() and mask_path.exists():
                pass
            elif alt_image.exists() and alt_mask.exists():
                image_path, mask_path = alt_image, alt_mask
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        return SampleRecord(row=row, image_path=image_path, mask_path=mask_path, dataset_name=dataset_name, domain_name=domain_name)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self._resolve_paths(self.rows[index])
        with Image.open(record.image_path) as img_handle:
            image = img_handle.convert("RGB")
        with Image.open(record.mask_path) as mask_handle:
            mask = mask_handle.convert("L")

        image = ImageOps.pad(image, (COMP_W, COMP_H), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
        mask = ImageOps.pad(mask, (COMP_W, COMP_H), method=Image.Resampling.NEAREST, color=0)

        if self.train_mode:
            image, mask = apply_geometric_aug(image, mask)
            image = apply_photometric_aug(image)
            if random.random() < 0.15:
                image, mask = add_eyelash_lines(image, mask)
            if random.random() < 0.10:
                image, mask = add_specular(image, mask)
            if random.random() < 0.10:
                image, mask = add_occluding_lid(image, mask)

        sam_image, sam_meta = resize_and_pad(image, (SAM2_SIZE, SAM2_SIZE), fill=(0, 0, 0), interpolation=Image.Resampling.BILINEAR)
        sam_mask, _ = resize_and_pad(mask, (SAM2_SIZE, SAM2_SIZE), fill=0, interpolation=Image.Resampling.NEAREST)
        image_400 = image.resize((COMP_W, COMP_H), Image.Resampling.BILINEAR)
        mask_400 = mask.resize((COMP_W, COMP_H), Image.Resampling.NEAREST)

        rgb01 = np.asarray(image_400, dtype=np.float32) / 255.0
        sam_np = np.asarray(sam_image, dtype=np.float32) / 255.0
        sam_norm = normalize_image_np(sam_np)
        row = record.row
        domain_index = DOMAIN_TO_INDEX[record.dataset_name]
        return {
            "image_400": pil_to_tensor_rgb01(image_400),
            "sam_pixel_values": torch.from_numpy(sam_norm).permute(2, 0, 1).contiguous(),
            "mask_400": pil_mask_to_tensor(mask_400),
            "mask_1024": pil_mask_to_tensor(sam_mask),
            "sample_id": str(row.get("sample_id") or record.image_path.stem),
            "dataset": record.dataset_name,
            "domain": record.domain_name,
            "domain_index": domain_index,
            "split": str(row.get("split", "") or ""),
            "group_id": str(row.get("group_id", "") or ""),
            "difficulty_bucket": str(row.get("difficulty_bucket", "") or ""),
            "image_rel": str(row.get("dataset_root_relative_image_path") or row.get("repo_relative_image_path") or ""),
            "mask_rel": str(row.get("dataset_root_relative_mask_path") or row.get("repo_relative_mask_path") or ""),
            "sam_meta": sam_meta,
        }


def collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image_400": torch.stack([item["image_400"] for item in batch], dim=0),
        "sam_pixel_values": torch.stack([item["sam_pixel_values"] for item in batch], dim=0),
        "mask_400": torch.stack([item["mask_400"] for item in batch], dim=0),
        "mask_1024": torch.stack([item["mask_1024"] for item in batch], dim=0),
        "sample_id": [item["sample_id"] for item in batch],
        "dataset": [item["dataset"] for item in batch],
        "domain": [item["domain"] for item in batch],
        "domain_index": torch.tensor([item["domain_index"] for item in batch], dtype=torch.long),
        "split": [item["split"] for item in batch],
        "group_id": [item["group_id"] for item in batch],
        "difficulty_bucket": [item["difficulty_bucket"] for item in batch],
        "image_rel": [item["image_rel"] for item in batch],
        "mask_rel": [item["mask_rel"] for item in batch],
        "sam_meta": [item["sam_meta"] for item in batch],
    }


def manifest_summary(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for row in rows:
        dataset = infer_dataset_name(row, str(row.get("dataset_root_relative_image_path", "") or ""))
        out[dataset] = out.get(dataset, 0) + 1
    return out


def build_phase2_rows(train_rows: Sequence[Dict[str, str]], replay_rows: Sequence[Dict[str, str]], replay_ratio: float, seed: int = 2026) -> List[Dict[str, str]]:
    if replay_ratio <= 0 or not replay_rows:
        return list(train_rows)
    replay_count = max(1, int(round(len(train_rows) * replay_ratio / max(1e-6, 1.0 - replay_ratio))))
    rng = random.Random(seed)
    replay_rows_list = list(replay_rows)
    if replay_count <= len(replay_rows_list):
        sampled = rng.sample(replay_rows_list, replay_count)
    else:
        sampled = [rng.choice(replay_rows_list) for _ in range(replay_count)]
    return list(train_rows) + sampled


def build_sampler(rows: Sequence[Dict[str, str]], phase_name: str, num_samples: int, args: argparse.Namespace):
    if phase_name != "phase2_finetune":
        return None
    counts = {"MASD": 0, "SBVPI": 0, "SYNCROI": 0}
    names: List[str] = []
    for row in rows:
        name = infer_dataset_name(row, str(row.get("dataset_root_relative_image_path", "") or ""))
        counts[name] = counts.get(name, 0) + 1
        names.append(name)
    targets = {
        "MASD": args.phase2_target_masd,
        "SBVPI": args.phase2_target_sbvpi,
        "SYNCROI": args.phase2_target_syncroi,
    }
    weights = []
    for name in names:
        count = max(1, counts.get(name, 1))
        weights.append(targets.get(name, 0.0) / count)
    return WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True)


def build_loaders(
    args: argparse.Namespace,
    dataset_root: Path,
    train_rows: Sequence[Dict[str, str]],
    val_rows: Sequence[Dict[str, str]],
    selector_rows: Sequence[Dict[str, str]],
    test_rows: Sequence[Dict[str, str]],
) -> Tuple[DataLoader, DataLoader, DataLoader, Optional[DataLoader]]:
    common = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "persistent_workers": args.persistent_workers and args.num_workers > 0,
        "collate_fn": collate_batch,
    }
    train_dataset = ManifestSegmentationDataset(train_rows, dataset_root=dataset_root, train_mode=True)
    val_dataset = ManifestSegmentationDataset(val_rows, dataset_root=dataset_root, train_mode=False)
    selector_dataset = ManifestSegmentationDataset(selector_rows, dataset_root=dataset_root, train_mode=False)
    test_dataset = ManifestSegmentationDataset(test_rows, dataset_root=dataset_root, train_mode=False) if test_rows else None
    train_num_samples = len(train_rows if args.phase_name == "phase1_pretrain" else [*train_rows])
    sampler = build_sampler(train_rows, args.phase_name, train_num_samples, args)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=False, **common)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, **common)
    selector_loader = DataLoader(selector_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, **common) if test_dataset is not None else None
    return train_loader, val_loader, selector_loader, test_loader


class DomainAdaptiveLoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, domain_rank: int, alpha: float, dropout: float, num_domains: int = 3) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = rank
        self.domain_rank = domain_rank
        self.alpha = alpha
        self.scaling = alpha / max(rank, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.weight = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.shared_a = nn.Parameter(torch.zeros(rank, self.in_features))
        self.shared_b = nn.Parameter(torch.zeros(self.out_features, rank))
        self.domain_a = nn.Parameter(torch.zeros(num_domains, domain_rank, self.in_features))
        self.domain_b = nn.Parameter(torch.zeros(num_domains, self.out_features, domain_rank))
        nn.init.kaiming_uniform_(self.shared_a, a=math.sqrt(5))
        nn.init.zeros_(self.shared_b)
        nn.init.kaiming_uniform_(self.domain_a, a=math.sqrt(5))
        nn.init.zeros_(self.domain_b)
        self.adapters_enabled = True
        self.current_domain_probs: Optional[torch.Tensor] = None

    def set_adapter_state(self, enabled: bool, domain_probs: Optional[torch.Tensor]) -> None:
        self.adapters_enabled = enabled
        self.current_domain_probs = domain_probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        if not self.adapters_enabled:
            return base
        dropped = self.dropout(x)
        shared = F.linear(F.linear(dropped, self.shared_a), self.shared_b) * self.scaling
        if self.current_domain_probs is None:
            return base + shared
        orig_shape = x.shape
        batch = orig_shape[0]
        flat = dropped.reshape(batch, -1, self.in_features)
        mixed = torch.zeros(batch, flat.shape[1], self.out_features, device=x.device, dtype=flat.dtype)
        probs = self.current_domain_probs.to(device=x.device, dtype=flat.dtype)
        per_sample_probs = probs.shape[0] == batch
        mean_probs = probs.mean(dim=0)
        for domain_index in range(self.domain_a.shape[0]):
            upd = F.linear(F.linear(flat, self.domain_a[domain_index]), self.domain_b[domain_index])
            if per_sample_probs:
                weight = probs[:, domain_index].view(batch, 1, 1)
            else:
                weight = mean_probs[domain_index].view(1, 1, 1)
            mixed = mixed + upd * weight
        mixed = mixed.reshape(*orig_shape[:-1], self.out_features) * self.scaling
        return base + shared + mixed


def should_adapt_module(name: str) -> bool:
    lowered = name.lower()
    patterns = ["q_proj", "k_proj", "v_proj", "out_proj", "qkv", "proj"]
    if not any(token in lowered for token in patterns):
        return False
    return "attn" in lowered or "attention" in lowered or "hiera" in lowered


def set_module(root: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


class MockSam2Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.GroupNorm(16, 128), nn.GELU())
        self.block2 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), nn.GroupNorm(32, 256), nn.GELU())
        self.block3 = nn.Sequential(nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False), nn.GroupNorm(32, 256), nn.GELU())
        self.block4 = nn.Sequential(nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False), nn.GroupNorm(32, 256), nn.GELU())
        self.out_channels = [64, 128, 256, 256]
        self.model_name = "mock_sam2_backbone"

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        f4 = self.stem(pixel_values)
        f8 = self.block1(f4)
        f16 = self.block2(f8)
        f32 = self.block3(f16)
        f64 = self.block4(f32)
        return {"1/4": f8, "1/8": f16, "1/16": f32, "1/32": f64}


class Sam2FeatureExtractor(nn.Module):
    def __init__(self, args: argparse.Namespace, logger: logging.Logger) -> None:
        super().__init__()
        self.args = args
        self.logger = logger
        self.printed_shapes = False
        self.backbone_type = "mock"
        self.out_channels = [128, 256, 256, 256]
        if args.mock_backbone:
            self.model = MockSam2Backbone()
            self.backbone_type = "mock"
            return
        try:
            from transformers import Sam2Model

            self.model = Sam2Model.from_pretrained(args.sam2_model_name)
            self.backbone_type = "transformers_sam2"
            for p in self.model.parameters():
                p.requires_grad = False
            if args.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
                try:
                    self.model.gradient_checkpointing_enable()
                except Exception:
                    pass
        except Exception as exc:
            if not args.allow_backbone_fallback and not args.smoke:
                raise
            logger.warning("Falling back to mock SAM2 backbone: %s", exc)
            self.model = MockSam2Backbone()
            self.backbone_type = "mock"

    def _collect_4d_tensors(self, obj: Any, bucket: List[torch.Tensor], batch_size: int) -> None:
        if torch.is_tensor(obj):
            if obj.ndim == 4 and obj.shape[0] == batch_size:
                bucket.append(obj)
            return
        if isinstance(obj, dict):
            for value in obj.values():
                self._collect_4d_tensors(value, bucket, batch_size)
            return
        if isinstance(obj, (list, tuple)):
            for value in obj:
                self._collect_4d_tensors(value, bucket, batch_size)
            return
        if hasattr(obj, "__dict__"):
            for value in vars(obj).values():
                self._collect_4d_tensors(value, bucket, batch_size)

    def _run_sam2(self, pixel_values: torch.Tensor) -> Any:
        if self.backbone_type == "mock":
            return self.model(pixel_values)
        candidate_calls: List[Tuple[str, Dict[str, Any]]] = [
            ("forward", {"pixel_values": pixel_values, "output_hidden_states": True, "return_dict": True}),
            ("forward", {"pixel_values": pixel_values, "return_dict": True}),
            ("forward", {"pixel_values": pixel_values}),
        ]
        if hasattr(self.model, "get_image_embeddings"):
            candidate_calls.append(("get_image_embeddings", {}))
        errors: List[str] = []
        for name, kwargs in candidate_calls:
            try:
                if name == "get_image_embeddings":
                    return self.model.get_image_embeddings(pixel_values)
                return self.model(**kwargs)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        raise RuntimeError("Unable to extract SAM2 features. Attempts: " + " | ".join(errors))

    def _vision_hidden_states_to_bchw(self, vision_hidden_states: Any, batch_size: int) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        for tensor in vision_hidden_states or []:
            if torch.is_tensor(tensor) and tensor.ndim == 4 and tensor.shape[0] == batch_size:
                # HF SAM2 vision_hidden_states are documented as BHWC, unlike image_embeddings.
                feats.append(tensor.permute(0, 3, 1, 2).contiguous())
        return feats

    def extract_sam2_features(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs = self._run_sam2(pixel_values)
        if isinstance(outputs, dict) and {"1/4", "1/8", "1/16"}.issubset(outputs.keys()):
            feats = outputs
        else:
            image_embeddings = getattr(outputs, "image_embeddings", None)
            if image_embeddings is None and isinstance(outputs, dict):
                image_embeddings = outputs.get("image_embeddings")
            if image_embeddings is None and isinstance(outputs, (list, tuple)):
                image_embeddings = outputs
            if image_embeddings is None:
                vision_hidden_states = getattr(outputs, "vision_hidden_states", None)
                if vision_hidden_states is None and isinstance(outputs, dict):
                    vision_hidden_states = outputs.get("vision_hidden_states")
                feats_list = self._vision_hidden_states_to_bchw(vision_hidden_states, pixel_values.shape[0])
                if not feats_list:
                    raise RuntimeError("No SAM2 image_embeddings or vision_hidden_states found; refusing arbitrary 4D tensor fallback.")
            else:
                if torch.is_tensor(image_embeddings):
                    image_embeddings = [image_embeddings]
                feats_list = [x for x in image_embeddings if torch.is_tensor(x) and x.ndim == 4 and x.shape[0] == pixel_values.shape[0]]
            if not feats_list:
                raise RuntimeError("SAM2 feature extraction found no 4D image/FPN embeddings.")
            feats_list = sorted(feats_list, key=lambda t: (-t.shape[-2], -t.shape[-1]))
            while len(feats_list) < 3:
                feats_list.append(F.avg_pool2d(feats_list[-1], kernel_size=2, stride=2, ceil_mode=True))
            feats = {
                "1/4": feats_list[0],
                "1/8": feats_list[1],
                "1/16": feats_list[2],
                "1/32": feats_list[3] if len(feats_list) > 3 else F.avg_pool2d(feats_list[2], 2, 2),
            }
        if not self.printed_shapes:
            shape_report = {k: list(v.shape) for k, v in feats.items()}
            self.logger.info("extract_sam2_features shapes: %s", json.dumps(shape_report))
            self.printed_shapes = True
        return feats

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.extract_sam2_features(pixel_values)


class BackboneWithAdapters(nn.Module):
    def __init__(self, args: argparse.Namespace, logger: logging.Logger) -> None:
        super().__init__()
        self.extractor = Sam2FeatureExtractor(args, logger)
        self.domain_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
        )
        gate_in = 256
        self.domain_head = nn.Sequential(
            nn.Linear(gate_in, args.domain_gate_hidden_dim),
            nn.GELU(),
            nn.Linear(args.domain_gate_hidden_dim, 3),
        )
        self.adapted_modules: List[str] = []
        for name, module in list(self.extractor.named_modules()):
            if name and isinstance(module, nn.Linear) and should_adapt_module(name):
                set_module(
                    self.extractor,
                    name,
                    DomainAdaptiveLoRALinear(
                        module,
                        rank=args.lora_rank,
                        domain_rank=args.domain_lora_rank,
                        alpha=args.lora_alpha,
                        dropout=args.lora_dropout,
                    ),
                )
                self.adapted_modules.append(name)

    def _set_adapter_state(self, enabled: bool, domain_probs: Optional[torch.Tensor]) -> None:
        for module in self.extractor.modules():
            if isinstance(module, DomainAdaptiveLoRALinear):
                module.set_adapter_state(enabled, domain_probs)

    def forward(self, pixel_values: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        self._set_adapter_state(False, None)
        with torch.no_grad():
            base_feats = self.extractor(pixel_values)
        gate_source = base_feats["1/16"] if "1/16" in base_feats else list(base_feats.values())[-1]
        pooled = self.domain_gate(gate_source).flatten(1)
        if pooled.shape[1] != self.domain_head[0].in_features:
            pooled = F.adaptive_avg_pool1d(pooled.unsqueeze(1), self.domain_head[0].in_features).squeeze(1)
        domain_logits = self.domain_head(pooled)
        domain_probs = torch.softmax(domain_logits, dim=-1)
        self._set_adapter_state(True, domain_probs)
        try:
            feats = self.extractor(pixel_values)
        finally:
            self._set_adapter_state(False, None)
        return feats, domain_logits, domain_probs


def gn(channels: int) -> nn.GroupNorm:
    groups = 32 if channels >= 32 and channels % 32 == 0 else 16 if channels >= 16 and channels % 16 == 0 else 8 if channels >= 8 else 1
    return nn.GroupNorm(groups, channels)


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            gn(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparable(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvGNAct(in_ch, in_ch, groups=in_ch),
            ConvGNAct(in_ch, out_ch, kernel_size=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvGNAct(channels, channels)
        self.conv2 = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), gn(channels))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + x)


class TextSemanticGate(nn.Module):
    def __init__(self, channels: int, num_text_tokens: int = 4) -> None:
        super().__init__()
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Linear(channels, channels)
        self.mix = nn.Conv2d(channels + num_text_tokens, channels, kernel_size=3, padding=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, feat: torch.Tensor, text_bank_256: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = feat.shape
        q = self.q(feat).flatten(2).transpose(1, 2)
        k = self.k(text_bank_256).unsqueeze(0).expand(b, -1, -1)
        attn = torch.softmax((q @ k.transpose(1, 2)) / math.sqrt(c), dim=-1)
        attn_map = attn.transpose(1, 2).reshape(b, text_bank_256.shape[0], h, w)
        gate = torch.sigmoid(self.mix(torch.cat([feat, attn_map], dim=1)))
        out = feat + gate * self.proj(feat)
        return out, attn_map


class BoundaryHQFPNDecoder(nn.Module):
    def __init__(self, channels: int, refinement_channels: int, native_stem_channels: int, dropout: float) -> None:
        super().__init__()
        self.p16 = nn.Sequential(ResBlock(channels), nn.Dropout2d(dropout))
        self.p8 = nn.Sequential(ResBlock(channels), nn.Dropout2d(dropout))
        self.p4 = nn.Sequential(ResBlock(channels), nn.Dropout2d(dropout))
        self.native_stem = nn.Sequential(
            ConvGNAct(3, native_stem_channels, kernel_size=3, padding=1),
            DepthwiseSeparable(native_stem_channels, native_stem_channels),
        )
        self.p2 = nn.Sequential(
            DepthwiseSeparable(channels + native_stem_channels, refinement_channels),
            ResBlock(refinement_channels),
            nn.Dropout2d(dropout),
        )
        self.main_head = nn.Conv2d(refinement_channels, 1, kernel_size=1)
        self.boundary_head = nn.Conv2d(refinement_channels, 1, kernel_size=1)
        self.aux_1_8_head = nn.Conv2d(channels, 1, kernel_size=1)
        self.aux_1_4_head = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, f4: torch.Tensor, f8: torch.Tensor, f16: torch.Tensor, image_400: torch.Tensor) -> Dict[str, torch.Tensor]:
        p16 = self.p16(f16)
        p8 = self.p8(f8 + F.interpolate(p16, size=f8.shape[-2:], mode="bilinear", align_corners=False))
        p4 = self.p4(f4 + F.interpolate(p8, size=f4.shape[-2:], mode="bilinear", align_corners=False))
        p2 = F.interpolate(p4, size=(COMP_H, COMP_W), mode="bilinear", align_corners=False)
        native = self.native_stem(image_400)
        x = self.p2(torch.cat([p2, native], dim=1))
        return {
            "mask_logits_400x300": self.main_head(x),
            "boundary_logits_400x300": self.boundary_head(x),
            "aux_logits_1_8": F.interpolate(self.aux_1_8_head(p8), size=(COMP_H, COMP_W), mode="bilinear", align_corners=False),
            "aux_logits_1_4": F.interpolate(self.aux_1_4_head(p4), size=(COMP_H, COMP_W), mode="bilinear", align_corners=False),
            "decoder_feat": x,
        }


class ScleraClipHQSam2(nn.Module):
    def __init__(self, args: argparse.Namespace, logger: logging.Logger, text_bank: torch.Tensor) -> None:
        super().__init__()
        self.args = args
        self.logger = logger
        self.backbone = BackboneWithAdapters(args, logger)
        self.register_buffer("text_bank", text_bank, persistent=True)
        clip_dim = int(text_bank.shape[-1])
        self.text_proj = nn.Linear(clip_dim, args.decoder_channels)
        self.proj4 = nn.LazyConv2d(args.decoder_channels, kernel_size=1)
        self.proj8 = nn.LazyConv2d(args.decoder_channels, kernel_size=1)
        self.proj16 = nn.LazyConv2d(args.decoder_channels, kernel_size=1)
        self.text_gate4 = TextSemanticGate(args.decoder_channels)
        self.text_gate8 = TextSemanticGate(args.decoder_channels)
        self.text_gate16 = TextSemanticGate(args.decoder_channels)
        self.decoder = BoundaryHQFPNDecoder(
            channels=args.decoder_channels,
            refinement_channels=args.refinement_channels,
            native_stem_channels=args.native_stem_channels,
            dropout=args.decoder_dropout,
        )

    def forward(self, image_400: torch.Tensor, sam_pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        sam_feats, domain_logits, domain_probs = self.backbone(sam_pixel_values)
        f4 = self.proj4(sam_feats["1/4"])
        f8 = self.proj8(sam_feats["1/8"])
        f16 = self.proj16(sam_feats["1/16"])
        text_256 = F.normalize(self.text_proj(self.text_bank), dim=-1)
        f4, attn4 = self.text_gate4(f4, text_256)
        f8, attn8 = self.text_gate8(f8, text_256)
        f16, attn16 = self.text_gate16(f16, text_256)
        decoded = self.decoder(f4=f4, f8=f8, f16=f16, image_400=image_400)
        decoded.update(
            {
                "f4": f4,
                "text_attn_1_4": attn4,
                "text_attn_1_8": attn8,
                "text_attn_1_16": attn16,
                "domain_logits": domain_logits,
                "domain_probs": domain_probs,
            }
        )
        return decoded


def boundary_target(mask: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=5, stride=1, padding=2)
    return (dilated - eroded).clamp(0.0, 1.0)


def dice_loss_from_probs(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = tuple(range(1, probs.ndim))
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def masked_avg_pool(feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = F.interpolate(mask, size=feat.shape[-2:], mode="nearest")
    denom = mask.sum(dim=(2, 3)).clamp_min(1.0)
    return (feat * mask).sum(dim=(2, 3)) / denom


class CompositeLoss(nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args
        self.bce = nn.BCEWithLogitsLoss()

    def text_loss(self, outputs: Dict[str, torch.Tensor], mask: torch.Tensor, model: ScleraClipHQSam2) -> torch.Tensor:
        feat = outputs["f4"]
        text = F.normalize(model.text_proj(model.text_bank), dim=-1)
        valid_pos = mask.sum(dim=(1, 2, 3)) > 8
        valid_neg = (1.0 - mask).sum(dim=(1, 2, 3)) > 8
        losses: List[torch.Tensor] = []

        if valid_pos.any():
            pos = F.normalize(masked_avg_pool(feat[valid_pos], mask[valid_pos]), dim=-1)
            pos_logits = pos @ text.t() / self.args.text_temperature
            pos_target = torch.zeros(pos_logits.shape[0], dtype=torch.long, device=pos_logits.device)
            losses.append(F.cross_entropy(pos_logits, pos_target))

        if valid_neg.any():
            neg = F.normalize(masked_avg_pool(feat[valid_neg], 1.0 - mask[valid_neg]), dim=-1)
            neg_logits = neg @ text.t() / self.args.text_temperature
            neg_log_num = torch.logsumexp(neg_logits[:, 1:], dim=1)
            neg_log_den = torch.logsumexp(neg_logits, dim=1)
            losses.append(-(neg_log_num - neg_log_den).mean())

        if not losses:
            return torch.zeros((), device=mask.device, dtype=feat.dtype)
        return sum(losses) / len(losses)

    def forward(
        self,
        model: ScleraClipHQSam2,
        outputs: Dict[str, torch.Tensor],
        mask: torch.Tensor,
        domain_index: torch.Tensor,
        consistency_loss: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        main_logits = outputs["mask_logits_400x300"]
        aux_14 = outputs["aux_logits_1_4"]
        aux_18 = outputs["aux_logits_1_8"]
        boundary_logits = outputs["boundary_logits_400x300"]
        probs = torch.sigmoid(main_logits)
        aux14_probs = torch.sigmoid(aux_14)
        aux18_probs = torch.sigmoid(aux_18)
        edge_tgt = boundary_target(mask)
        edge_probs = torch.sigmoid(boundary_logits)

        bce = self.bce(main_logits, mask)
        dice = dice_loss_from_probs(probs, mask)
        edge_bce = self.bce(boundary_logits, edge_tgt)
        edge_dice = dice_loss_from_probs(edge_probs, edge_tgt)
        edge = 0.7 * edge_bce + 0.3 * edge_dice
        aux14 = self.bce(aux_14, mask) + dice_loss_from_probs(aux14_probs, mask)
        aux18 = self.bce(aux_18, mask) + dice_loss_from_probs(aux18_probs, mask)
        text = self.text_loss(outputs, mask, model)
        domain = F.cross_entropy(outputs["domain_logits"], domain_index)
        cons = torch.zeros((), device=mask.device, dtype=mask.dtype) if consistency_loss is None else consistency_loss
        total = (
            self.args.bce_loss_weight * bce
            + self.args.dice_loss_weight * dice
            + self.args.edge_loss_weight * edge
            + self.args.aux_1_4_loss_weight * aux14
            + self.args.aux_1_8_loss_weight * aux18
            + self.args.text_loss_weight * text
            + self.args.domain_loss_weight * domain
            + self.args.consistency_loss_weight * cons
        )
        return total, {
            "loss": float(total.detach().item()),
            "bce": float(bce.detach().item()),
            "dice": float(dice.detach().item()),
            "edge": float(edge.detach().item()),
            "aux_1_4": float(aux14.detach().item()),
            "aux_1_8": float(aux18.detach().item()),
            "text": float(text.detach().item()),
            "domain": float(domain.detach().item()),
            "consistency": float(cons.detach().item()),
        }


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.module.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, value in ema_state.items():
            model_val = model_state[key].detach()
            if not torch.is_floating_point(value):
                value.copy_(model_val)
            else:
                value.mul_(self.decay).add_(model_val, alpha=1.0 - self.decay)


def build_text_bank(args: argparse.Namespace, output_dir: Path, logger: logging.Logger) -> torch.Tensor:
    path = Path(args.text_bank_path).resolve() if args.text_bank_path else locate_default_text_bank(output_dir)
    if path.exists():
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict) and "text_bank" in payload:
            return payload["text_bank"].float()
        if torch.is_tensor(payload):
            return payload.float()
    try:
        from transformers import AutoTokenizer, CLIPModel

        tokenizer = AutoTokenizer.from_pretrained(args.clip_text_model)
        clip = CLIPModel.from_pretrained(args.clip_text_model)
        clip.eval()
        group_vectors: List[torch.Tensor] = []
        with torch.inference_mode():
            for prompts in TEXT_GROUPS.values():
                tokens = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
                feats = clip.get_text_features(**tokens)
                if not torch.is_tensor(feats):
                    feats = getattr(feats, "text_embeds", None) or getattr(feats, "pooler_output", None)
                if not torch.is_tensor(feats):
                    raise RuntimeError("CLIP get_text_features did not return tensor-like text features")
                feats = F.normalize(feats.float(), dim=-1)
                group_vectors.append(F.normalize(feats.mean(dim=0), dim=-1))
        text_bank = torch.stack(group_vectors, dim=0).float()
        ensure_dir(path.parent)
        torch.save({"text_bank": text_bank, "groups": list(TEXT_GROUPS.keys())}, path)
        logger.info("Built CLIP text bank at %s", str(path))
        return text_bank
    except Exception as exc:
        if not (args.smoke and args.random_text_bank_in_smoke):
            raise RuntimeError(f"Unable to build CLIP text bank: {exc}") from exc
        logger.warning("Using deterministic random text bank for smoke mode: %s", exc)
        g = torch.Generator().manual_seed(args.seed)
        text_bank = F.normalize(torch.randn(4, 512, generator=g), dim=-1)
        ensure_dir(path.parent)
        torch.save({"text_bank": text_bank, "mock": True}, path)
        return text_bank


def count_parameters(parameters: Iterable[torch.nn.Parameter]) -> int:
    return int(sum(p.numel() for p in parameters))


def build_optimizer(model: ScleraClipHQSam2, args: argparse.Namespace) -> torch.optim.Optimizer:
    decoder_params: List[nn.Parameter] = []
    text_params: List[nn.Parameter] = []
    lora_params: List[nn.Parameter] = []
    domain_params: List[nn.Parameter] = []
    other_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "shared_a" in name or "shared_b" in name:
            lora_params.append(param)
        elif "domain_a" in name or "domain_b" in name or "domain_head" in name:
            domain_params.append(param)
        elif name.startswith("text_proj") or "text_gate" in name:
            text_params.append(param)
        elif any(name.startswith(prefix) for prefix in ["proj4", "proj8", "proj16", "decoder"]):
            decoder_params.append(param)
        else:
            other_params.append(param)
    param_groups = []
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": args.decoder_learning_rate, "name": "decoder"})
    if text_params:
        param_groups.append({"params": text_params, "lr": args.text_learning_rate, "name": "text"})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_learning_rate, "name": "lora"})
    if domain_params:
        param_groups.append({"params": domain_params, "lr": args.domain_lora_learning_rate, "name": "domain"})
    if other_params:
        param_groups.append({"params": other_params, "lr": args.learning_rate, "name": "other"})
    return torch.optim.AdamW(param_groups, lr=args.learning_rate, betas=(0.9, 0.999), weight_decay=args.weight_decay)


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = int(round(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-6, float(step + 1) / float(max(1, warmup_steps)))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(1e-6, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    ema: Optional[ModelEMA],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Any,
    epoch: int,
    best_score: float,
    best_threshold: float,
    args: argparse.Namespace,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload = {
        "model": model.state_dict(),
        "ema": ema.module.state_dict() if ema is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "best_threshold": best_threshold,
        "args": vars(args),
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_weights_flexible(model: nn.Module, state: Dict[str, Any], logger: logging.Logger, label: str) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    logger.info("Loaded %s | missing=%d unexpected=%d", label, len(missing), len(unexpected))


def maybe_resume(
    args: argparse.Namespace,
    model: nn.Module,
    ema: Optional[ModelEMA],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Any,
    logger: logging.Logger,
) -> Tuple[int, float, float]:
    if args.resume:
        payload = torch.load(Path(args.resume).resolve(), map_location="cpu")
        load_weights_flexible(model, payload["model"], logger, "resume model")
        if ema is not None and payload.get("ema") is not None:
            load_weights_flexible(ema.module, payload["ema"], logger, "resume ema")
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload.get("scaler", {}))
        return int(payload.get("epoch", 0)) + 1, float(payload.get("best_score", -1.0)), float(payload.get("best_threshold", 0.5))
    if args.phase_name == "phase2_finetune":
        init_ckpt = Path(args.init_checkpoint).resolve() if args.init_checkpoint else None
        if init_ckpt is None or not init_ckpt.exists():
            raise FileNotFoundError("Phase 2 requires --init-checkpoint from phase 1 best checkpoint")
        payload = torch.load(init_ckpt, map_location="cpu")
        load_weights_flexible(model, payload["ema"] if payload.get("ema") is not None else payload["model"], logger, "phase1 init")
        if ema is not None and payload.get("ema") is not None:
            load_weights_flexible(ema.module, payload["ema"], logger, "phase1 init ema")
        return 1, -1.0, float(payload.get("best_threshold", 0.5))
    return 1, -1.0, 0.5


class AUCHistogram:
    def __init__(self, bins: int = 512) -> None:
        self.bins = bins
        self.pos_hist = np.zeros(bins, dtype=np.float64)
        self.neg_hist = np.zeros(bins, dtype=np.float64)

    def update(self, probs: np.ndarray, target: np.ndarray) -> None:
        p = probs.reshape(-1)
        t = (target.reshape(-1) >= 0.5).astype(np.uint8)
        idx = np.clip((p * (self.bins - 1)).astype(np.int64), 0, self.bins - 1)
        if (t == 1).any():
            self.pos_hist += np.bincount(idx[t == 1], minlength=self.bins)
        if (t == 0).any():
            self.neg_hist += np.bincount(idx[t == 0], minlength=self.bins)

    def compute(self) -> Optional[float]:
        pos_total = float(self.pos_hist.sum())
        neg_total = float(self.neg_hist.sum())
        if pos_total <= 0.0 or neg_total <= 0.0:
            return None
        tpr = np.cumsum(self.pos_hist[::-1]) / pos_total
        fpr = np.cumsum(self.neg_hist[::-1]) / neg_total
        return float(np.trapz(tpr, fpr))


def binary_dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = radius * 2 + 1
    return F.max_pool2d(mask, kernel_size=k, stride=1, padding=radius)


def binary_erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = radius * 2 + 1
    return 1.0 - F.max_pool2d(1.0 - mask, kernel_size=k, stride=1, padding=radius)


def binary_closing(mask_np: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask_np.astype(np.uint8)
    ten = torch.from_numpy(mask_np.astype(np.float32))[None, None]
    ten = binary_erode(binary_dilate(ten, radius), radius)
    return (ten[0, 0].numpy() >= 0.5).astype(np.uint8)


def connected_components(mask: np.ndarray, target_value: int) -> Iterator[List[Tuple[int, int]]]:
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            if visited[y, x] or int(mask[y, x]) != target_value:
                continue
            stack = [(y, x)]
            visited[y, x] = 1
            coords: List[Tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                coords.append((cy, cx))
                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx in range(max(0, cx - 1), min(w, cx + 2)):
                        if not visited[ny, nx] and int(mask[ny, nx]) == target_value:
                            visited[ny, nx] = 1
                            stack.append((ny, nx))
            yield coords


def remove_small_components(mask_np: np.ndarray, min_area: int) -> np.ndarray:
    mask_np = mask_np.copy().astype(np.uint8)
    for comp in connected_components(mask_np, 1):
        if len(comp) < min_area:
            for y, x in comp:
                mask_np[y, x] = 0
    return mask_np


def fill_small_holes(mask_np: np.ndarray, max_area: int) -> np.ndarray:
    inv = 1 - mask_np.astype(np.uint8)
    h, w = inv.shape
    keep_zero = np.zeros_like(inv, dtype=np.uint8)
    for comp in connected_components(inv, 1):
        touches_border = any(y == 0 or x == 0 or y == h - 1 or x == w - 1 for y, x in comp)
        if touches_border:
            for y, x in comp:
                keep_zero[y, x] = 1
        elif len(comp) <= max_area:
            for y, x in comp:
                inv[y, x] = 0
    return 1 - inv


def postprocess_binary(mask_np: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    out = binary_closing(mask_np.astype(np.uint8), args.post_closing_radius)
    out = remove_small_components(out, args.post_min_component_area)
    out = fill_small_holes(out, args.post_fill_hole_area)
    return out.astype(np.uint8)


def ensure_hw_prob(array01: np.ndarray) -> np.ndarray:
    if array01.shape == (COMP_H, COMP_W):
        return array01.astype(np.float32)
    img = Image.fromarray(np.clip(array01 * 255.0, 0, 255).astype(np.uint8), mode="L")
    img = img.resize((COMP_W, COMP_H), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def save_gray_png(path: Path, prob01: np.ndarray) -> None:
    prob01 = ensure_hw_prob(prob01)
    Image.fromarray(np.clip(prob01 * 255.0, 0, 255).astype(np.uint8), mode="L").save(path)


def save_binary_png(path: Path, binary01: np.ndarray) -> None:
    binary01 = ensure_hw_prob(binary01)
    Image.fromarray(np.where(binary01 >= 0.5, 255, 0).astype(np.uint8), mode="L").save(path)


class ThresholdTuner:
    def __init__(self, thresholds: Sequence[float]) -> None:
        self.thresholds = list(thresholds)
        self.tp = np.zeros(len(self.thresholds), dtype=np.float64)
        self.fp = np.zeros(len(self.thresholds), dtype=np.float64)
        self.fn = np.zeros(len(self.thresholds), dtype=np.float64)

    def update(self, prob: np.ndarray, target: np.ndarray) -> None:
        target = (target >= 0.5).astype(np.uint8)
        for idx, threshold in enumerate(self.thresholds):
            pred = (prob >= threshold).astype(np.uint8)
            self.tp[idx] += np.logical_and(pred == 1, target == 1).sum()
            self.fp[idx] += np.logical_and(pred == 1, target == 0).sum()
            self.fn[idx] += np.logical_and(pred == 0, target == 1).sum()

    def best(self) -> Tuple[float, Dict[str, float]]:
        eps = 1e-6
        f1 = (2.0 * self.tp + eps) / (2.0 * self.tp + self.fp + self.fn + eps)
        iou = (self.tp + eps) / (self.tp + self.fp + self.fn + eps)
        precision = (self.tp + eps) / (self.tp + self.fp + eps)
        recall = (self.tp + eps) / (self.tp + self.fn + eps)
        best_idx = int(np.argmax(f1))
        return float(self.thresholds[best_idx]), {
            "binary_f1": float(f1[best_idx]),
            "iou": float(iou[best_idx]),
            "precision": float(precision[best_idx]),
            "recall": float(recall[best_idx]),
        }


def coarse_fine_thresholds(args: argparse.Namespace) -> List[float]:
    coarse = list(np.arange(args.threshold_min, args.threshold_max + 1e-8, args.threshold_step, dtype=np.float32))
    return [float(x) for x in coarse]


def refine_threshold_grid(center: float, args: argparse.Namespace) -> List[float]:
    lo = max(args.threshold_min, center - args.threshold_fine_radius)
    hi = min(args.threshold_max, center + args.threshold_fine_radius)
    return [float(x) for x in np.arange(lo, hi + 1e-8, args.threshold_fine_step, dtype=np.float32)]


def compute_metrics(prob: np.ndarray, target: np.ndarray, threshold: float, args: argparse.Namespace) -> Dict[str, Optional[float]]:
    prob = ensure_hw_prob(prob)
    target = (ensure_hw_prob(target) >= 0.5).astype(np.uint8)
    raw_binary = (prob >= threshold).astype(np.uint8)
    pred = postprocess_binary(raw_binary, args) if args.eval_postprocess else raw_binary
    tp = float(np.logical_and(pred == 1, target == 1).sum())
    fp = float(np.logical_and(pred == 1, target == 0).sum())
    fn = float(np.logical_and(pred == 0, target == 1).sum())
    eps = 1e-6
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    f1 = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    soft_inter = float((prob * target).sum())
    prob_sum = float(prob.sum())
    tgt_sum = float(target.sum())
    prob_iou = (soft_inter + eps) / (prob_sum + tgt_sum - soft_inter + eps)
    prob_f1 = (2.0 * soft_inter + eps) / (prob_sum + tgt_sum + eps)
    auc_meter = AUCHistogram(bins=256)
    auc_meter.update(prob, target.astype(np.float32))
    return {
        "binary_f1": f1,
        "f1": f1,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "prob_f1": prob_f1,
        "probabilistic_f1": prob_f1,
        "prob_iou": prob_iou,
        "probabilistic_iou": prob_iou,
        "auc": auc_meter.compute(),
    }


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    names = ["binary_f1", "f1", "iou", "precision", "recall", "prob_f1", "probabilistic_f1", "prob_iou", "probabilistic_iou", "auc", "loss", "soft_dice"]
    out: Dict[str, Any] = {"count": len(rows)}
    for name in names:
        vals = [float(row[name]) for row in rows if row.get(name) is not None and not math.isnan(float(row[name]))]
        out[name] = float(np.mean(vals)) if vals else None
    return out


def group_summary(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    values = sorted({str(row.get(key, "") or "unknown") for row in rows})
    return {value: summarize_rows([row for row in rows if str(row.get(key, "") or "unknown") == value]) for value in values}


def flatten_metrics(prefix: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in metrics.items():
        out[f"{prefix}_{key}"] = value
    return out


def forward_with_tta(model: nn.Module, image_400: torch.Tensor, sam_pixel_values: torch.Tensor, device: torch.device, precision: str, use_hflip: bool) -> Dict[str, torch.Tensor]:
    logits = []
    boundary = []
    variants = [(image_400, sam_pixel_values, False)]
    if use_hflip:
        variants.append((torch.flip(image_400, dims=[-1]), torch.flip(sam_pixel_values, dims=[-1]), True))
    for img, sam, flipped in variants:
        with autocast_context(device, precision):
            out = model(img, sam)
        seg = out["mask_logits_400x300"]
        edge = out["boundary_logits_400x300"]
        if flipped:
            seg = torch.flip(seg, dims=[-1])
            edge = torch.flip(edge, dims=[-1])
        logits.append(seg)
        boundary.append(edge)
    avg = {"mask_logits_400x300": torch.stack(logits, dim=0).mean(dim=0), "boundary_logits_400x300": torch.stack(boundary, dim=0).mean(dim=0)}
    return avg


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: CompositeLoss,
    device: torch.device,
    precision: str,
    threshold: float,
    args: argparse.Namespace,
    calibrate_threshold: bool,
    save_preds_dir: Optional[Path],
) -> Dict[str, Any]:
    model.eval()
    logger = logging.getLogger("sclera_clip_hq_sam2")
    coarse = ThresholdTuner(coarse_fine_thresholds(args)) if calibrate_threshold else None
    cached: List[Dict[str, Any]] = []
    prob_dir = bin_dir = None
    if save_preds_dir is not None:
        prob_dir = ensure_dir(save_preds_dir / "probabilities")
        bin_dir = ensure_dir(save_preds_dir / "binary")
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            image_400 = batch["image_400"].to(device, non_blocking=True)
            sam_pixel_values = batch["sam_pixel_values"].to(device, non_blocking=True)
            mask = batch["mask_400"].to(device, non_blocking=True)
            domain_index = batch["domain_index"].to(device, non_blocking=True)
            outputs = forward_with_tta(model, image_400, sam_pixel_values, device, precision, args.tta_horizontal_flip)
            eval_out = dict(outputs)
            eval_out["aux_logits_1_4"] = outputs["mask_logits_400x300"]
            eval_out["aux_logits_1_8"] = outputs["mask_logits_400x300"]
            eval_out["f4"] = F.interpolate(image_400, size=(75, 100), mode="bilinear", align_corners=False)
            eval_out["domain_logits"] = torch.zeros(mask.shape[0], 3, device=device)
            loss = criterion.bce(outputs["mask_logits_400x300"], mask)
            probs = torch.sigmoid(outputs["mask_logits_400x300"]).detach().float().cpu().numpy()
            targets = mask.detach().float().cpu().numpy()
            for i in range(probs.shape[0]):
                prob_np = ensure_hw_prob(probs[i, 0])
                tgt_np = ensure_hw_prob(targets[i, 0])
                if coarse is not None:
                    coarse.update(prob_np, tgt_np)
                cached.append(
                    {
                        "sample_id": batch["sample_id"][i],
                        "dataset": batch["dataset"][i],
                        "domain": batch["domain"][i],
                        "split": batch["split"][i],
                        "group_id": batch["group_id"][i],
                        "difficulty_bucket": batch["difficulty_bucket"][i],
                        "image_path": batch["image_rel"][i],
                        "mask_path": batch["mask_rel"][i],
                        "loss": float(loss.item()),
                        "prob": prob_np,
                        "target": tgt_np,
                    }
                )
            if args.log_every_batches > 0 and (batch_idx % args.log_every_batches == 0 or batch_idx == len(loader)):
                logger.info("eval progress: %d/%d batches", batch_idx, len(loader))
    selected_threshold = threshold
    if coarse is not None:
        selected_threshold, _ = coarse.best()
        fine = ThresholdTuner(refine_threshold_grid(selected_threshold, args))
        for item in cached:
            fine.update(item["prob"], item["target"])
        selected_threshold, _ = fine.best()
    rows: List[Dict[str, Any]] = []
    for item in cached:
        row = {key: value for key, value in item.items() if key not in {"prob", "target"}}
        row.update(compute_metrics(item["prob"], item["target"], threshold=selected_threshold, args=args))
        rows.append(row)
        if prob_dir is not None and bin_dir is not None:
            stem = sanitize_stem(Path(str(item["image_path"])).stem or str(item["sample_id"]))
            bin_np = postprocess_binary((item["prob"] >= selected_threshold).astype(np.uint8), args).astype(np.float32)
            save_gray_png(prob_dir / f"{stem}.png", item["prob"])
            save_binary_png(bin_dir / f"{stem}.png", bin_np)
    micro = summarize_rows(rows)
    return {
        "metrics": {**micro, "selected_threshold": selected_threshold},
        "per_dataset": group_summary(rows, "dataset"),
        "per_domain": group_summary(rows, "domain"),
        "per_image_rows": rows,
        "selected_threshold": selected_threshold,
    }


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


@torch.no_grad()
def materialize_lazy_modules(
    model: nn.Module,
    device: torch.device,
    precision: str,
    sam2_input_size: int = SAM2_SIZE,
) -> None:
    was_training = model.training
    model.eval()
    image_400 = torch.zeros(1, 3, COMP_H, COMP_W, device=device)
    sam_pixel_values = torch.zeros(1, 3, sam2_input_size, sam2_input_size, device=device)
    with autocast_context(device, precision):
        _ = model(image_400, sam_pixel_values)
    model.train(was_training)


def assert_lora_grads_exist(model: nn.Module) -> None:
    lora_grad_stats: List[Tuple[str, float]] = []
    for name, param in model.named_parameters():
        if any(token in name for token in ["shared_a", "shared_b", "domain_a", "domain_b"]):
            if param.grad is not None:
                lora_grad_stats.append((name, float(param.grad.detach().abs().mean().item())))
    nonzero = [(name, val) for name, val in lora_grad_stats if val > 0.0]
    if not nonzero:
        raise RuntimeError(
            "No nonzero LoRA gradients found. Disable gradient checkpointing or "
            "force non-reentrant checkpointing/input gradients."
        )


def run_train_epoch(
    epoch: int,
    model: ScleraClipHQSam2,
    loader: DataLoader,
    criterion: CompositeLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Any,
    ema: Optional[ModelEMA],
    device: torch.device,
    precision: str,
    accumulation_steps: int,
    max_grad_norm: float,
) -> Dict[str, Any]:
    model.train()
    logger = logging.getLogger("sclera_clip_hq_sam2")
    optimizer.zero_grad(set_to_none=True)
    rows: List[Dict[str, Any]] = []
    optimizer_steps = 0
    for step, batch in enumerate(loader, start=1):
        image_400 = batch["image_400"].to(device, non_blocking=True)
        sam_pixel_values = batch["sam_pixel_values"].to(device, non_blocking=True)
        mask = batch["mask_400"].to(device, non_blocking=True)
        domain_index = batch["domain_index"].to(device, non_blocking=True)
        consistency_term = None
        with autocast_context(device, precision):
            outputs = model(image_400, sam_pixel_values)
            if epoch >= criterion.args.consistency_start_epoch:
                flip_outputs = model(torch.flip(image_400, dims=[-1]), torch.flip(sam_pixel_values, dims=[-1]))
                weak = torch.sigmoid(outputs["mask_logits_400x300"]).detach()
                strong = torch.flip(torch.sigmoid(flip_outputs["mask_logits_400x300"]), dims=[-1])
                consistency_term = F.l1_loss(strong, weak)
            loss, parts = criterion(model, outputs, mask, domain_index, consistency_term)
            loss_scaled = loss / accumulation_steps
        scaler.scale(loss_scaled).backward()
        if step == 1 and criterion.args.debug_lora_grads and getattr(model.backbone, "adapted_modules", None):
            assert_lora_grads_exist(model)
        if step % accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if ema is not None:
                ema.update(model)
            optimizer_steps += 1
        with torch.no_grad():
            probs = torch.sigmoid(outputs["mask_logits_400x300"])
            soft_dice = 1.0 - dice_loss_from_probs(probs, mask)
            rows.append({"loss": float(loss.detach().item()), "soft_dice": float(soft_dice.detach().item())})
        if criterion.args.log_every_batches > 0 and (step % criterion.args.log_every_batches == 0 or step == len(loader)):
            logger.info(
                "train progress epoch=%d batch=%d/%d loss=%.5f soft_dice=%.5f lr=%.3e",
                epoch,
                step,
                len(loader),
                float(loss.detach().item()),
                float(soft_dice.detach().item()),
                current_lr(optimizer),
            )
        if criterion.args.debug_sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
    summary = summarize_rows(rows)
    summary["optimizer_steps"] = optimizer_steps
    return summary


def selector_name(args: argparse.Namespace) -> str:
    return "shadow_real_val" if args.phase_name == "phase1_pretrain" else "real_val"


def select_checkpoint_score(eval_result: Dict[str, Any]) -> float:
    metrics = eval_result["metrics"]
    return float(metrics.get("binary_f1") or metrics.get("f1") or 0.0)


def generate_smoke_data(args: argparse.Namespace, output_dir: Path) -> Tuple[Path, Path, Path, Path, Path]:
    root = ensure_dir(output_dir / "_smoke_dataset")
    img_dir = ensure_dir(root / "train" / "Images")
    mask_dir = ensure_dir(root / "train" / "Masks")
    rows: List[Dict[str, str]] = []
    rng = np.random.default_rng(args.seed)
    datasets = ["SYNCROI", "SYNCROI", "MASD", "SBVPI", "SYNCROI", "MASD", "SBVPI", "SYNCROI"]
    n = max(6, args.smoke_samples)
    for idx in range(n):
        dataset = datasets[idx % len(datasets)]
        img = Image.new("RGB", (COMP_W, COMP_H), color=(20, 20, 20))
        mask = Image.new("L", (COMP_W, COMP_H), color=0)
        draw_i = ImageDraw.Draw(img)
        draw_m = ImageDraw.Draw(mask)
        cx = int(rng.integers(120, 280))
        cy = int(rng.integers(110, 190))
        rx = int(rng.integers(60, 95))
        ry = int(rng.integers(28, 50))
        iris_r = int(min(rx, ry) * rng.uniform(0.45, 0.62))
        draw_i.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(220, 220, 220))
        draw_i.ellipse((cx - iris_r, cy - iris_r, cx + iris_r, cy + iris_r), fill=(40, 60, 90))
        draw_m.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
        draw_m.ellipse((cx - iris_r, cy - iris_r, cx + iris_r, cy + iris_r), fill=0)
        noise = np.clip(np.asarray(img, dtype=np.int16) + rng.integers(-10, 11, size=(COMP_H, COMP_W, 3)), 0, 255).astype(np.uint8)
        img = Image.fromarray(noise, mode="RGB")
        name = f"{dataset}_{idx:04d}"
        image_rel = f"train/Images/{name}.png"
        mask_rel = f"train/Masks/{name}.png"
        img.save(root / image_rel)
        mask.save(root / mask_rel)
        rows.append(
            {
                "dataset": dataset,
                "dataset_root_relative_image_path": image_rel,
                "dataset_root_relative_mask_path": mask_rel,
                "difficulty_bucket": "smoke",
                "domain": "real" if dataset in {"MASD", "SBVPI"} else "synthetic",
                "group_id": str(idx),
                "sample_id": name,
                "split": "train",
            }
        )
    manifest_dir = ensure_dir(output_dir / "_smoke_manifests")
    train_rows = [row for row in rows if row["dataset"] == "SYNCROI"][: max(3, n // 2)]
    val_rows = [row for row in rows if row["dataset"] == "SYNCROI"][max(1, len(train_rows) - 2): max(2, len(train_rows))]
    shadow_rows = [row for row in rows if row["dataset"] in {"MASD", "SBVPI"}][: max(2, n // 3)]
    finetune_rows = [row for row in rows if row["dataset"] in {"MASD", "SBVPI"}]
    test_rows = rows[: max(4, n // 2)]
    train_manifest = manifest_dir / "phase1_pretrain_train_synthetic.csv"
    val_manifest = manifest_dir / "phase1_pretrain_val_synthetic.csv"
    shadow_manifest = manifest_dir / "phase1_shadow_val_real.csv"
    finetune_manifest = manifest_dir / "phase2_finetune_train_real.csv"
    test_manifest = manifest_dir / "final_test_all.csv"
    for path, data in [
        (train_manifest, train_rows),
        (val_manifest, val_rows or train_rows[:2]),
        (shadow_manifest, shadow_rows or finetune_rows[:2]),
        (finetune_manifest, finetune_rows or shadow_rows[:2]),
        (test_manifest, test_rows),
    ]:
        write_csv(path, data)
    return root, train_manifest, val_manifest, shadow_manifest, test_manifest


def smoke_checks(
    args: argparse.Namespace,
    model: ScleraClipHQSam2,
    ema: Optional[ModelEMA],
    criterion: CompositeLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Any,
    train_loader: DataLoader,
    selector_loader: DataLoader,
    device: torch.device,
    logger: logging.Logger,
    output_dir: Path,
) -> None:
    logger.info("Running smoke checks")
    batch = next(iter(train_loader))
    image_400 = batch["image_400"].to(device)
    sam_pixel_values = batch["sam_pixel_values"].to(device)
    mask = batch["mask_400"].to(device)
    domain_index = batch["domain_index"].to(device)
    with autocast_context(device, args.precision):
        outputs = model(image_400, sam_pixel_values)
        loss, _ = criterion(model, outputs, mask, domain_index, None)
    scaler.scale(loss).backward()
    if args.debug_lora_grads and getattr(model.backbone, "adapted_modules", None):
        assert_lora_grads_exist(model)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    if ema is not None:
        ema.update(model)
    ckpt_path = output_dir / "smoke_checkpoint.pt"
    save_checkpoint(ckpt_path, model, ema, optimizer, scheduler, scaler, epoch=0, best_score=-1.0, best_threshold=0.5, args=args)
    payload = torch.load(ckpt_path, map_location="cpu")
    assert "model" in payload
    if args.smoke_threshold_calibration:
        eval_result = evaluate_loader(ema.module if ema is not None else model, selector_loader, criterion, device, args.precision, 0.5, args, True, None)
        logger.info("Smoke threshold selected: %.4f", float(eval_result["selected_threshold"]))
    logger.info("Smoke checks passed")


def maybe_compile(model: nn.Module, args: argparse.Namespace, logger: logging.Logger) -> nn.Module:
    if not args.compile or not hasattr(torch, "compile"):
        return model
    try:
        compiled = torch.compile(model)
        logger.info("Enabled torch.compile")
        return compiled
    except Exception as exc:
        logger.warning("torch.compile unavailable, continuing uncompiled: %s", exc)
        return model


def main() -> int:
    args = parse_args()
    output_dir = ensure_dir(Path(args.output_dir).resolve())
    logger = setup_logger(output_dir / "train.log")
    args = auto_wire_phase_manifests(args)
    validate_args(args)
    set_seed(args.seed, deterministic=args.deterministic)

    if args.smoke and args.smoke_generate_data:
        dataset_root, train_manifest, val_manifest, shadow_manifest, test_manifest = generate_smoke_data(args, output_dir)
        args.dataset_root = str(dataset_root)
        if args.phase_name == "phase1_pretrain":
            args.train_manifest = str(train_manifest)
            args.val_manifest = str(val_manifest)
            args.shadow_val_manifest = str(shadow_manifest)
            args.test_manifest = str(shadow_manifest)
        else:
            args.train_manifest = str(test_manifest.parent / "phase2_finetune_train_real.csv")
            args.val_manifest = str(shadow_manifest)
            args.replay_manifest = str(train_manifest)
            args.test_manifest = str(test_manifest)
            args.init_checkpoint = args.init_checkpoint or ""

    dataset_root = Path(args.dataset_root).resolve()
    train_manifest = Path(args.train_manifest).resolve()
    val_manifest = Path(args.val_manifest).resolve()
    test_manifest = Path(args.test_manifest).resolve() if args.test_manifest else None
    shadow_manifest = Path(args.shadow_val_manifest).resolve() if args.shadow_val_manifest else None
    replay_manifest = Path(args.replay_manifest).resolve() if args.replay_manifest else None

    device = torch.device(args.device)
    logger.info("Starting %s on %s", args.phase_name, str(device))
    logger.info("Dataset root: %s", str(dataset_root))
    logger.info("Output dir: %s", str(output_dir))

    train_rows_base = manifest_rows(train_manifest, args.limit_train)
    val_rows = manifest_rows(val_manifest, args.limit_val)
    selector_rows = manifest_rows(shadow_manifest, args.limit_val) if args.phase_name == "phase1_pretrain" and shadow_manifest is not None else val_rows
    test_rows = manifest_rows(test_manifest, args.limit_test) if test_manifest is not None else []
    replay_rows = manifest_rows(replay_manifest) if args.phase_name == "phase2_finetune" and replay_manifest is not None and args.replay_ratio > 0 else []
    train_rows = build_phase2_rows(train_rows_base, replay_rows, args.replay_ratio, seed=args.seed) if args.phase_name == "phase2_finetune" else train_rows_base

    train_loader, val_loader, selector_loader, test_loader = build_loaders(args, dataset_root, train_rows, val_rows, selector_rows, test_rows)

    logger.info("Train samples: %d | datasets=%s", len(train_rows), manifest_summary(train_rows))
    logger.info("Val samples: %d | datasets=%s", len(val_rows), manifest_summary(val_rows))
    logger.info("Selector samples: %d | datasets=%s", len(selector_rows), manifest_summary(selector_rows))
    if replay_rows:
        logger.info("Replay samples available: %d", len(replay_rows))
    if test_rows:
        logger.info("Test samples: %d | datasets=%s", len(test_rows), manifest_summary(test_rows))

    text_bank = build_text_bank(args, output_dir, logger)
    model = ScleraClipHQSam2(args, logger, text_bank).to(device)
    materialize_lazy_modules(
        model=model,
        device=device,
        precision=args.precision,
        sam2_input_size=args.sam2_input_size,
    )
    if not args.smoke and model.backbone.extractor.backbone_type == "mock":
        raise RuntimeError("Mock backbone is not allowed for a Track 1 training run.")
    if len(model.backbone.adapted_modules) == 0 and model.backbone.extractor.backbone_type != "mock":
        raise RuntimeError("No LoRA modules were injected. Check SAM2 module names.")
    criterion = CompositeLoss(args)
    optimizer = build_optimizer(model, args)
    total_steps = max(1, math.ceil(len(train_loader) / args.accumulation_steps) * args.epochs)
    scheduler = build_scheduler(optimizer, total_steps, args.warmup_ratio)
    scaler = make_grad_scaler(device, args.precision)
    ema = ModelEMA(model, decay=args.ema_decay)
    start_epoch, best_score, best_threshold = maybe_resume(args, model, ema, optimizer, scheduler, scaler, logger)
    model = maybe_compile(model, args, logger)

    trainable = count_parameters(p for p in model.parameters() if p.requires_grad)
    total = count_parameters(model.parameters())
    config = vars(args).copy()
    config.update(
        {
            "resolved_dataset_root": str(dataset_root),
            "resolved_train_manifest": str(train_manifest),
            "resolved_val_manifest": str(val_manifest),
            "resolved_selector_manifest": str(shadow_manifest if selector_name(args) == "shadow_real_val" and shadow_manifest is not None else val_manifest),
            "resolved_test_manifest": str(test_manifest) if test_manifest else "",
            "resolved_replay_manifest": str(replay_manifest) if replay_manifest else "",
            "selector_name": selector_name(args),
            "backbone": getattr(model.backbone.extractor, "backbone_type", "unknown"),
            "adapted_module_count": len(model.backbone.adapted_modules),
            "adapted_modules": model.backbone.adapted_modules,
            "total_parameters": total,
            "trainable_parameters": trainable,
        }
    )
    write_json(output_dir / "config.json", config)
    logger.info("Trainable params: %d / %d", trainable, total)

    if args.smoke:
        smoke_checks(args, model, ema, criterion, optimizer, scheduler, scaler, train_loader, selector_loader, device, logger, output_dir)
        logger.info("Smoke checks completed; exiting because --smoke was set.")
        return 0

    history_rows: List[Dict[str, Any]] = []
    best_epoch = 0
    selector_label = selector_name(args)

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        logger.info("Epoch %d/%d", epoch, args.epochs)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics = run_train_epoch(epoch, model, train_loader, criterion, optimizer, scheduler, scaler, ema, device, args.precision, args.accumulation_steps, args.max_grad_norm)
        eval_model = ema.module if ema is not None else model
        selector_eval = evaluate_loader(eval_model, selector_loader, criterion, device, args.precision, best_threshold, args, args.calibrate_threshold, None)
        best_threshold = float(selector_eval["selected_threshold"])
        val_eval = evaluate_loader(eval_model, val_loader, criterion, device, args.precision, best_threshold, args, False, None)
        score = select_checkpoint_score(selector_eval)
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            save_checkpoint(output_dir / "best.pt", model, ema, optimizer, scheduler, scaler, epoch, best_score, best_threshold, args, extra={"selector": selector_label})
            logger.info("New best checkpoint | epoch=%d | %s_f1=%.6f | threshold=%.4f", epoch, selector_label, best_score, best_threshold)
        save_checkpoint(output_dir / "last.pt", model, ema, optimizer, scheduler, scaler, epoch, best_score, best_threshold, args, extra={"selector": selector_label})
        if args.save_every_epoch:
            save_checkpoint(output_dir / f"epoch_{epoch:03d}.pt", model, ema, optimizer, scheduler, scaler, epoch, best_score, best_threshold, args, extra={"selector": selector_label})
        epoch_record = {
            "epoch": epoch,
            "learning_rate": current_lr(optimizer),
            "epoch_seconds": time.time() - epoch_start,
            "best_threshold": best_threshold,
            "best_score": best_score,
            "improved": improved,
            **flatten_metrics("train", train_metrics),
            **flatten_metrics(selector_label, selector_eval["metrics"]),
            **flatten_metrics("val", val_eval["metrics"]),
            **tensor_memory_gb(device),
        }
        history_rows.append(epoch_record)
        write_csv(output_dir / "history.csv", history_rows)
        write_json(output_dir / f"metrics_epoch_{epoch:03d}.json", {"epoch": epoch, "train": train_metrics, selector_label: selector_eval, "val": val_eval, **tensor_memory_gb(device)})
        logger.info(json.dumps(epoch_record, default=float))

    best_payload = torch.load(output_dir / "best.pt", map_location="cpu")
    load_weights_flexible(model, best_payload["ema"] if best_payload.get("ema") is not None else best_payload["model"], logger, "best eval checkpoint")
    if ema is not None and best_payload.get("ema") is not None:
        load_weights_flexible(ema.module, best_payload["ema"], logger, "best ema checkpoint")
    best_threshold = float(best_payload.get("best_threshold", best_threshold))
    eval_model = ema.module if ema is not None else model
    final_val = evaluate_loader(eval_model, val_loader, criterion, device, args.precision, best_threshold, args, False, output_dir / "val_predictions" if args.save_preds else None)

    summary: Dict[str, Any] = {
        "phase_name": args.phase_name,
        "selector_name": selector_label,
        "best_epoch": best_epoch,
        "best_selector_score": best_score,
        "best_threshold": best_threshold,
        "final_val_metrics": final_val["metrics"],
        "final_val_per_dataset": final_val["per_dataset"],
        "final_val_per_domain": final_val["per_domain"],
        "artifacts": {
            "config_json": str(output_dir / "config.json"),
            "history_csv": str(output_dir / "history.csv"),
            "train_log": str(output_dir / "train.log"),
            "best_checkpoint": str(output_dir / "best.pt"),
            "last_checkpoint": str(output_dir / "last.pt"),
        },
    }

    if test_loader is not None:
        final_test = evaluate_loader(eval_model, test_loader, criterion, device, args.precision, best_threshold, args, False, output_dir / "test_predictions" if args.save_preds else None)
        per_image_rows = final_test["per_image_rows"]
        write_csv(output_dir / "test_per_image_metrics.csv", per_image_rows)
        test_metrics = {
            "threshold": best_threshold,
            "micro": final_test["metrics"],
            "micro_per_dataset": final_test["per_dataset"],
            "micro_per_domain": final_test["per_domain"],
            "macro_all": summarize_rows(per_image_rows),
            "macro_by_dataset": group_summary(per_image_rows, "dataset"),
            "macro_by_domain": group_summary(per_image_rows, "domain"),
            "macro_real": summarize_rows([row for row in per_image_rows if str(row.get("domain", "")).lower() == "real"]),
            "macro_synthetic": summarize_rows([row for row in per_image_rows if str(row.get("domain", "")).lower() == "synthetic"]),
            "macro_MASD": summarize_rows([row for row in per_image_rows if str(row.get("dataset", "")).upper() == "MASD"]),
            "macro_SBVPI": summarize_rows([row for row in per_image_rows if str(row.get("dataset", "")).upper() == "SBVPI"]),
            "artifacts": {
                "test_per_image_csv": str(output_dir / "test_per_image_metrics.csv"),
                "probability_masks_dir": str(output_dir / "test_predictions" / "probabilities"),
                "binary_masks_dir": str(output_dir / "test_predictions" / "binary"),
            },
        }
        write_json(output_dir / "test_metrics.json", test_metrics)
        summary["test_metrics"] = test_metrics

    write_json(output_dir / "summary.json", summary)
    logger.info("Finished. Summary: %s", str(output_dir / "summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

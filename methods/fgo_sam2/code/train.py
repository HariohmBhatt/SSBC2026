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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as gradient_checkpoint
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except ImportError as exc:
    raise RuntimeError(
        "This train.py requires PyTorch. Install torch/torchvision in the hosted environment."
    ) from exc


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
COMPETITION_WIDTH = 400
COMPETITION_HEIGHT = 300
DEFAULT_SAM_ALIAS = "sam2_hiera_b"
DEFAULT_HIERA_CANDIDATES = (
    "hiera_base_plus_224.mae_in1k_ft_in1k",
    "hiera_base_plus_224.mae_ft_in1k",
    "hiera_base_plus_224",
    "hiera_base_224.mae_in1k_ft_in1k",
    "hiera_base_224.mae_ft_in1k",
    "hiera_base_224",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FGO-SAM2 trainer for SSBC 2026 Track 1 hosted training"
    )

    parser.add_argument("--dataset-root", required=True, help="Root dataset directory")
    parser.add_argument("--train-manifest", required=True, help="Training CSV manifest")
    parser.add_argument("--val-manifest", required=True, help="Validation CSV manifest")
    parser.add_argument("--test-manifest", default="", help="Optional test CSV manifest")
    parser.add_argument("--output-dir", required=True, help="Run output directory")
    parser.add_argument(
        "--phase-name",
        default="phase1_pretrain",
        choices=["phase1_pretrain", "phase2_finetune"],
        help="Hosted strategy phase name",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=COMPETITION_WIDTH,
        help="Legacy compatibility arg; ignored in favor of width/height",
    )
    parser.add_argument("--image-width", type=int, default=COMPETITION_WIDTH)
    parser.add_argument("--image-height", type=int, default=COMPETITION_HEIGHT)
    parser.add_argument("--canvas-width", type=int, default=672)
    parser.add_argument("--canvas-height", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)

    parser.add_argument("--model-name", default="FGO-SAM2")
    parser.add_argument(
        "--sam-model-name",
        default=DEFAULT_SAM_ALIAS,
        help="SAM2.1-compatible Hiera backbone alias or timm model name",
    )
    parser.add_argument(
        "--foundation-checkpoint",
        default="",
        help="Optional local timm-compatible SAM/Hiera checkpoint",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pretrained SAM/Hiera backbone weights when available",
    )
    parser.add_argument(
        "--florence-model-name",
        default="microsoft/Florence-2-base",
        help="Hugging Face Florence-2 checkpoint name",
    )
    parser.add_argument(
        "--florence-frozen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze Florence branch for 24 GB-safe default training",
    )
    parser.add_argument(
        "--disable-florence",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable Florence and use the built-in grounding fallback branch",
    )
    parser.add_argument(
        "--florence-prompt-text",
        default="segment the sclera region of the eye",
        help="Grounding prompt for Florence semantic conditioning",
    )
    parser.add_argument(
        "--florence-image-size",
        type=int,
        default=384,
        help="Tensor resize for Florence image encoder input. Lower is faster and more memory-safe.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow Florence remote code when loading from Hugging Face",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing where supported",
    )
    parser.add_argument("--decoder-channels", type=int, default=192)
    parser.add_argument("--prompt-channels", type=int, default=128)
    parser.add_argument("--refiner-channels", type=int, default=96)
    parser.add_argument("--drop-path-rate", type=float, default=0.10)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--train-backbone-norms",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--train-backbone-positional",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--decoder-learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--lora-learning-rate", type=float, default=9e-5)
    parser.add_argument("--florence-learning-rate", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--optimizer", choices=["adamw"], default="adamw", help="Optimizer type"
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use mixed precision on CUDA",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)

    parser.add_argument("--bce-loss-weight", type=float, default=1.0)
    parser.add_argument("--dice-loss-weight", type=float, default=1.0)
    parser.add_argument("--edge-loss-weight", type=float, default=0.35)
    parser.add_argument("--iou-loss-weight", type=float, default=0.25)
    parser.add_argument("--refine-loss-weight", type=float, default=0.25)
    parser.add_argument(
        "--oversample-sbvpi",
        type=float,
        default=1.35,
        help="Extra sampling weight for SBVPI in finetuning",
    )

    parser.add_argument(
        "--tune-threshold",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--threshold-min", type=float, default=0.30)
    parser.add_argument("--threshold-max", type=float, default=0.70)
    parser.add_argument("--threshold-steps", type=int, default=17)
    parser.add_argument(
        "--save-preds",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save 400x300 probabilistic and binary PNG predictions",
    )
    parser.add_argument(
        "--tta-horizontal-flip",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--tta-multiscale",
        default="1.0",
        help="Comma-separated eval scales, e.g. 0.9,1.0,1.1",
    )
    parser.add_argument("--resume", default="", help="Resume full checkpoint path")
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Initialize finetuning from phase-1 best checkpoint",
    )
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--save-every-epoch",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    args = parser.parse_args()

    if args.image_width != COMPETITION_WIDTH or args.image_height != COMPETITION_HEIGHT:
        raise ValueError("This hosted trainer is fixed to 400x300 (W x H) output resolution.")
    if args.image_size != COMPETITION_WIDTH:
        print(
            f"[warning] --image-size={args.image_size} is ignored; using 400x300.",
            file=sys.stderr,
        )
    if args.batch_size < 1 or args.accumulation_steps < 1:
        raise ValueError("--batch-size and --accumulation-steps must be >= 1")
    if args.canvas_width < COMPETITION_WIDTH or args.canvas_height < COMPETITION_HEIGHT:
        raise ValueError("Canvas size must be at least 400x300")
    if args.lora_rank < 0:
        raise ValueError("--lora-rank must be >= 0")

    tta_scales = []
    for token in str(args.tta_multiscale).split(","):
        token = token.strip()
        if token:
            tta_scales.append(float(token))
    args.tta_scales = tta_scales or [1.0]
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
    logger = logging.getLogger("ssbc_train")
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
    if limit and limit > 0:
        rows = rows[:limit]
    return rows


def infer_phase_kind(phase_name: str) -> str:
    return "finetuning" if phase_name == "phase2_finetune" else "pretraining"


def manifest_domain_summary(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for row in rows:
        key = row.get("dataset", "unknown") or "unknown"
        summary[key] = summary.get(key, 0) + 1
    return summary


def sanitize_stem(text: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in text)
    return safe.strip("._") or "sample"


@dataclass
class SampleRecord:
    row: Dict[str, str]
    image_path: Path
    mask_path: Path


def resize_and_pad(
    image: Image.Image,
    out_size: Tuple[int, int],
    fill: int | Tuple[int, int, int] = 0,
    interpolation: int = Image.Resampling.BILINEAR,
) -> Tuple[Image.Image, Dict[str, float]]:
    out_w, out_h = out_size
    in_w, in_h = image.size
    scale = min(out_w / max(in_w, 1), out_h / max(in_h, 1))
    new_w = max(1, int(round(in_w * scale)))
    new_h = max(1, int(round(in_h * scale)))
    resized = image.resize((new_w, new_h), interpolation)
    canvas = Image.new(image.mode, (out_w, out_h), color=fill)
    left = (out_w - new_w) // 2
    top = (out_h - new_h) // 2
    canvas.paste(resized, (left, top))
    meta = {
        "scale": float(scale),
        "new_width": float(new_w),
        "new_height": float(new_h),
        "pad_left": float(left),
        "pad_top": float(top),
    }
    return canvas, meta


class ManifestSegmentationDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        dataset_root: Path,
        canvas_size: Tuple[int, int],
        output_size: Tuple[int, int],
        train_mode: bool,
    ) -> None:
        self.rows = list(rows)
        self.dataset_root = dataset_root
        self.canvas_width, self.canvas_height = canvas_size
        self.output_width, self.output_height = output_size
        self.train_mode = train_mode

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_paths(self, row: Dict[str, str]) -> SampleRecord:
        image_rel = (
            row.get("dataset_root_relative_image_path")
            or row.get("repo_relative_image_path")
            or row.get("image_path")
        )
        mask_rel = (
            row.get("dataset_root_relative_mask_path")
            or row.get("repo_relative_mask_path")
            or row.get("mask_path")
        )
        if not image_rel or not mask_rel:
            raise KeyError(
                "Manifest row is missing image or mask path columns. Expected dataset_root_relative_* or repo_relative_*."
            )
        image_path = self.dataset_root / str(image_rel)
        mask_path = self.dataset_root / str(mask_rel)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        return SampleRecord(row=row, image_path=image_path, mask_path=mask_path)

    def _add_occlusion(self, image: Image.Image) -> Image.Image:
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)
        width, height = canvas.size
        for _ in range(random.randint(1, 2)):
            rect_w = random.randint(max(4, width // 12), max(8, width // 5))
            rect_h = random.randint(max(4, height // 18), max(8, height // 8))
            x0 = random.randint(0, max(0, width - rect_w))
            y0 = random.randint(0, max(0, height - rect_h))
            shade = int(random.uniform(0, 60))
            draw.rectangle((x0, y0, x0 + rect_w, y0 + rect_h), fill=(shade, shade, shade))
        return canvas

    def _apply_train_augment(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.20:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.1)))
        if random.random() < 0.30:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
        if random.random() < 0.25:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.80, 1.30))
        if random.random() < 0.18:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.80, 1.15))
        if random.random() < 0.18:
            image = ImageEnhance.Sharpness(image).enhance(random.uniform(0.7, 1.4))
        if random.random() < 0.18:
            image = self._add_occlusion(image)
        if random.random() < 0.15:
            shadow = Image.new("L", image.size, color=255)
            shadow_draw = ImageDraw.Draw(shadow)
            x0 = random.randint(0, image.size[0] // 2)
            y0 = random.randint(0, image.size[1] // 2)
            x1 = random.randint(max(x0 + 10, image.size[0] // 2), image.size[0])
            y1 = random.randint(max(y0 + 10, image.size[1] // 2), image.size[1])
            shadow_draw.ellipse((x0, y0, x1, y1), fill=int(random.uniform(80, 180)))
            shadow = shadow.filter(ImageFilter.GaussianBlur(radius=random.uniform(10.0, 24.0)))
            image = Image.composite(
                image,
                ImageEnhance.Brightness(image).enhance(random.uniform(0.60, 0.85)),
                shadow,
            )
        if random.random() < 0.12:
            highlight = Image.new("L", image.size, color=0)
            highlight_draw = ImageDraw.Draw(highlight)
            x0 = random.randint(0, image.size[0] - 1)
            y0 = random.randint(0, image.size[1] - 1)
            radius = random.randint(max(4, min(image.size) // 14), max(8, min(image.size) // 7))
            highlight_draw.ellipse((x0 - radius, y0 - radius, x0 + radius, y0 + radius), fill=255)
            highlight = highlight.filter(ImageFilter.GaussianBlur(radius=random.uniform(6.0, 18.0)))
            image = Image.composite(
                ImageEnhance.Brightness(image).enhance(random.uniform(1.10, 1.35)), image, highlight
            )
        return image, mask

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self._resolve_paths(self.rows[index])

        with Image.open(record.image_path) as img_handle:
            image = img_handle.convert("RGB")
        with Image.open(record.mask_path) as mask_handle:
            mask = mask_handle.convert("L")

        if self.train_mode:
            image, mask = self._apply_train_augment(image, mask)

        canvas_image, _ = resize_and_pad(
            image,
            (self.canvas_width, self.canvas_height),
            fill=(0, 0, 0),
            interpolation=Image.Resampling.BILINEAR,
        )
        canvas_mask, _ = resize_and_pad(
            mask,
            (self.canvas_width, self.canvas_height),
            fill=0,
            interpolation=Image.Resampling.NEAREST,
        )
        output_mask, _ = resize_and_pad(
            mask,
            (self.output_width, self.output_height),
            fill=0,
            interpolation=Image.Resampling.NEAREST,
        )

        image_np = np.asarray(canvas_image, dtype=np.float32) / 255.0
        image_np = (image_np - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )
        canvas_mask_np = (np.asarray(canvas_mask, dtype=np.uint8) >= 128).astype(np.float32)
        output_mask_np = (np.asarray(output_mask, dtype=np.uint8) >= 128).astype(np.float32)
        rgb_np = np.asarray(canvas_image, dtype=np.float32) / 255.0

        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        rgb_tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).contiguous()
        canvas_mask_tensor = torch.from_numpy(canvas_mask_np).unsqueeze(0).contiguous()
        mask_tensor = torch.from_numpy(output_mask_np).unsqueeze(0).contiguous()

        row = record.row
        sample_id = row.get("sample_id") or record.image_path.stem
        return {
            "image": image_tensor,
            "rgb": rgb_tensor,
            "canvas_mask": canvas_mask_tensor,
            "mask": mask_tensor,
            "sample_id": str(sample_id),
            "dataset": str(row.get("dataset", "unknown") or "unknown"),
            "domain": str(row.get("domain", "unknown") or "unknown"),
            "split": str(row.get("split", "") or ""),
            "group_id": str(row.get("group_id", "") or ""),
            "difficulty_bucket": str(row.get("difficulty_bucket", "") or ""),
            "image_rel": str(
                row.get("dataset_root_relative_image_path") or row.get("repo_relative_image_path") or ""
            ),
            "mask_rel": str(
                row.get("dataset_root_relative_mask_path") or row.get("repo_relative_mask_path") or ""
            ),
        }


def import_timm():
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "This trainer requires timm for the SAM2.1-compatible Hiera backbone. Install timm."
        ) from exc
    return timm


def import_transformers():
    try:
        import transformers
    except ImportError as exc:
        raise RuntimeError(
            "Florence support requires transformers. Install transformers or pass --disable-florence."
        ) from exc
    return transformers


def resolve_hiera_model_name(requested_name: str) -> str:
    timm = import_timm()
    available = set(timm.list_models())
    if requested_name in available:
        return requested_name
    alias = requested_name.lower().replace("+", "plus")
    if alias in {DEFAULT_SAM_ALIAS, "sam2_hiera_b", "sam2.1_hiera_b", "hiera_b", "hiera_base"}:
        for candidate in DEFAULT_HIERA_CANDIDATES:
            if candidate in available:
                return candidate
        for candidate in sorted(available):
            if "hiera_base_plus" in candidate:
                return candidate
        for candidate in sorted(available):
            if "hiera_base" in candidate:
                return candidate
    partials = [name for name in sorted(available) if alias in name.lower()]
    if partials:
        return partials[0]
    raise ValueError(
        f"Could not resolve --sam-model-name={requested_name!r} to a timm Hiera model."
    )


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRALinear requires rank > 0")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.weight = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.lora_a = nn.Parameter(torch.zeros(rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> "LoRALinear":
        return cls(linear=linear, rank=rank, alpha=alpha, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        update = F.linear(self.dropout(x), self.lora_a)
        update = F.linear(update, self.lora_b)
        return base + update * self.scaling


def set_module(root: nn.Module, module_name: str, new_module: nn.Module) -> None:
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def should_apply_lora(module_name: str) -> bool:
    name = module_name.lower()
    patterns = (
        "attn.qkv",
        "attn.proj",
        "attention.qkv",
        "attention.proj",
        "attn.q_proj",
        "attn.k_proj",
        "attn.v_proj",
        "attn.out_proj",
    )
    return any(pattern in name for pattern in patterns)


def inject_lora_adapters(model: nn.Module, rank: int, alpha: float, dropout: float) -> List[str]:
    replaced: List[str] = []
    if rank <= 0:
        return replaced
    for module_name, module in list(model.named_modules()):
        if not module_name or not isinstance(module, nn.Linear):
            continue
        if not should_apply_lora(module_name):
            continue
        set_module(model, module_name, LoRALinear.from_linear(module, rank, alpha, dropout))
        replaced.append(module_name)
    return replaced


def freeze_backbone_for_peft(
    backbone: nn.Module,
    train_backbone_norms: bool,
    train_backbone_positional: bool,
) -> None:
    for _, param in backbone.named_parameters():
        param.requires_grad = False
    if train_backbone_norms:
        norm_types = (
            nn.LayerNorm,
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.GroupNorm,
            nn.InstanceNorm1d,
            nn.InstanceNorm2d,
            nn.InstanceNorm3d,
        )
        for module in backbone.modules():
            if isinstance(module, norm_types):
                for param in module.parameters(recurse=False):
                    param.requires_grad = True
    if train_backbone_positional:
        tokens = ("pos", "position", "relative_position", "rel_pos")
        for name, param in backbone.named_parameters():
            if any(token in name.lower() for token in tokens):
                param.requires_grad = True


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1) -> None:
        super().__init__()
        groups = 8 if out_ch >= 8 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualRefineBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = 8 if channels >= 8 else 1
        self.conv1 = ConvGNAct(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        return self.act(x + residual)


class HieraBackbone(nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        timm = import_timm()
        resolved_name = resolve_hiera_model_name(args.sam_model_name)
        self.resolved_name = resolved_name
        # Current timm Hiera checkpoints used here are effectively 224-native.
        # Keep the larger canvas for the outer pipeline, but resize before the backbone.
        self.input_hw = (224, 224)
        create_kwargs = {
            "model_name": resolved_name,
            "pretrained": args.pretrained and not args.foundation_checkpoint,
            "features_only": True,
            "out_indices": (0, 1, 2, 3),
        }
        if args.drop_path_rate > 0:
            create_kwargs["drop_path_rate"] = args.drop_path_rate
        try:
            self.backbone = timm.create_model(**create_kwargs)
        except TypeError:
            create_kwargs.pop("drop_path_rate", None)
            self.backbone = timm.create_model(**create_kwargs)

        if args.foundation_checkpoint:
            payload = torch.load(Path(args.foundation_checkpoint).resolve(), map_location="cpu")
            state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
            if state_dict is None and isinstance(payload, dict):
                state_dict = payload.get("model")
            if state_dict is None:
                state_dict = payload
            self.backbone.load_state_dict(state_dict, strict=False)

        if args.gradient_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            try:
                self.backbone.set_grad_checkpointing(True)
            except Exception:
                pass

        self.out_channels = list(self.backbone.feature_info.channels())
        self.lora_modules = inject_lora_adapters(
            self.backbone,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        freeze_backbone_for_peft(
            self.backbone,
            train_backbone_norms=args.train_backbone_norms,
            train_backbone_positional=args.train_backbone_positional,
        )
        for module in self.backbone.modules():
            if isinstance(module, LoRALinear):
                module.lora_a.requires_grad = True
                module.lora_b.requires_grad = True

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if x.shape[-2:] != self.input_hw:
            x = F.interpolate(x, size=self.input_hw, mode="bilinear", align_corners=False)
        return list(self.backbone(x))


class FallbackGroundingBranch(nn.Module):
    def __init__(self, prompt_dim: int, frozen: bool) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvGNAct(3, 32, 3, 1),
            nn.MaxPool2d(2),
            ConvGNAct(32, 64, 3, 1),
            nn.MaxPool2d(2),
            ConvGNAct(64, prompt_dim, 3, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.heatmap = nn.Sequential(
            nn.Conv2d(prompt_dim, prompt_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(prompt_dim // 2, 1, kernel_size=1),
        )
        if frozen:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, rgb_01: torch.Tensor, prompt_text: str) -> Dict[str, torch.Tensor]:
        del prompt_text
        features = self.encoder(rgb_01)
        pooled = self.pool(features).flatten(1)
        heatmap = self.heatmap(features)
        return {"pooled": pooled, "patch": features, "heatmap": heatmap}


class FlorenceGroundingBranch(nn.Module):
    def __init__(self, args: argparse.Namespace, prompt_dim: int) -> None:
        super().__init__()
        self.model_name = args.florence_model_name
        self.prompt_text = args.florence_prompt_text
        self.prompt_dim = prompt_dim
        self.disabled = args.disable_florence
        self.loaded_backend = "fallback"
        self.frozen = args.florence_frozen
        self.processor = None
        self.model = None
        self.florence_input_size = max(224, int(args.florence_image_size))
        self.project_patch: nn.Module
        self.project_pooled: nn.Module
        self.fallback = FallbackGroundingBranch(prompt_dim=prompt_dim, frozen=args.florence_frozen)
        self.register_buffer(
            "florence_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "florence_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        if self.disabled:
            self.project_patch = nn.Identity()
            self.project_pooled = nn.Identity()
            return

        try:
            transformers = import_transformers()
            AutoProcessor = transformers.AutoProcessor
            AutoModel = transformers.AutoModel
            AutoModelForCausalLM = getattr(transformers, "AutoModelForCausalLM", None)
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=args.trust_remote_code
            )
            image_processor = getattr(self.processor, "image_processor", None)
            if image_processor is not None:
                image_mean = getattr(image_processor, "image_mean", None)
                image_std = getattr(image_processor, "image_std", None)
                size = getattr(image_processor, "size", None)
                if isinstance(image_mean, (list, tuple)) and len(image_mean) == 3:
                    self.florence_mean.copy_(torch.tensor(image_mean, dtype=torch.float32).view(1, 3, 1, 1))
                if isinstance(image_std, (list, tuple)) and len(image_std) == 3:
                    self.florence_std.copy_(torch.tensor(image_std, dtype=torch.float32).view(1, 3, 1, 1))
                if isinstance(size, dict):
                    height = int(size.get("height") or size.get("shortest_edge") or self.florence_input_size)
                    width = int(size.get("width") or size.get("shortest_edge") or self.florence_input_size)
                    self.florence_input_size = max(224, min(max(height, width), self.florence_input_size))
            if AutoModelForCausalLM is not None:
                try:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        trust_remote_code=args.trust_remote_code,
                        torch_dtype=torch.float16 if torch.cuda.is_available() else None,
                    )
                except Exception:
                    self.model = AutoModel.from_pretrained(
                        self.model_name,
                        trust_remote_code=args.trust_remote_code,
                    )
            else:
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    trust_remote_code=args.trust_remote_code,
                )
            if (not self.frozen) and hasattr(self.model, "gradient_checkpointing_enable") and args.gradient_checkpointing:
                try:
                    self.model.gradient_checkpointing_enable()
                except Exception:
                    pass
            if self.frozen:
                for param in self.model.parameters():
                    param.requires_grad = False
            inferred_dim = self._infer_hidden_dim()
            self.project_patch = nn.Conv2d(inferred_dim, prompt_dim, kernel_size=1)
            self.project_pooled = nn.Linear(inferred_dim, prompt_dim)
            self.loaded_backend = "florence"
        except Exception:
            self.processor = None
            self.model = None
            self.project_patch = nn.Identity()
            self.project_pooled = nn.Identity()

    def _infer_hidden_dim(self) -> int:
        for attr in ("config",):
            obj = getattr(self.model, attr, None)
            if obj is not None:
                for key in ("hidden_size", "d_model", "vision_embed_dim"):
                    value = getattr(obj, key, None)
                    if isinstance(value, int) and value > 0:
                        return value
        return 768

    def _extract_patch_and_pooled(self, outputs: Any, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        last_hidden = None
        pooled = None
        if torch.is_tensor(outputs):
            last_hidden = outputs
        elif hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            last_hidden = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)) and outputs:
            last_hidden = outputs[0]
        elif isinstance(outputs, dict):
            last_hidden = outputs.get("last_hidden_state")
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        if last_hidden is None:
            batch = pixel_values.shape[0]
            channels = self._infer_hidden_dim()
            patch = F.adaptive_avg_pool2d(pixel_values, (14, 14))
            patch = patch.mean(dim=1, keepdim=True).repeat(1, channels, 1, 1)
            pooled = patch.mean(dim=(2, 3))
            return patch, pooled

        if last_hidden.dim() == 4:
            patch = last_hidden
        elif last_hidden.dim() == 3:
            batch, tokens, channels = last_hidden.shape
            side = int(math.sqrt(max(tokens - 1, 1)))
            if side * side == max(tokens - 1, 1):
                patch_tokens = last_hidden[:, 1:, :]
            else:
                side = int(math.sqrt(tokens))
                if side * side != tokens:
                    target_tokens = side * side
                    patch_tokens = last_hidden[:, :target_tokens, :]
                else:
                    patch_tokens = last_hidden
            patch = patch_tokens.transpose(1, 2).contiguous().view(batch, patch_tokens.shape[-1], side, side)
        else:
            batch = pixel_values.shape[0]
            channels = self._infer_hidden_dim()
            patch = F.adaptive_avg_pool2d(pixel_values, (14, 14))
            patch = patch.mean(dim=1, keepdim=True).repeat(1, channels, 1, 1)

        if pooled is None:
            pooled = patch.mean(dim=(2, 3))
        return patch, pooled

    def _prepare_florence_pixel_values(self, rgb_01: torch.Tensor) -> torch.Tensor:
        param = next(self.model.parameters())
        pixel_values = F.interpolate(
            rgb_01.to(device=param.device, dtype=torch.float32),
            size=(self.florence_input_size, self.florence_input_size),
            mode="bilinear",
            align_corners=False,
        )
        mean = self.florence_mean.to(device=param.device, dtype=torch.float32)
        std = self.florence_std.to(device=param.device, dtype=torch.float32)
        pixel_values = (pixel_values - mean) / std.clamp_min(1e-6)
        return pixel_values.to(dtype=param.dtype)

    def _forward_florence(self, rgb_01: torch.Tensor) -> Dict[str, torch.Tensor]:
        assert self.model is not None
        if self.processor is not None:
            pixel_values = self._prepare_florence_pixel_values(rgb_01)
        else:
            pixel_values = F.interpolate(rgb_01, size=(224, 224), mode="bilinear", align_corners=False)
            param = next(self.model.parameters())
            pixel_values = pixel_values.to(device=param.device, dtype=param.dtype)
        if self.frozen:
            with torch.no_grad():
                if hasattr(self.model, "_encode_image"):
                    outputs = self.model._encode_image(pixel_values)
                else:
                    outputs = self.model(pixel_values=pixel_values)
        else:
            if hasattr(self.model, "_encode_image"):
                outputs = self.model._encode_image(pixel_values)
            else:
                outputs = self.model(pixel_values=pixel_values)
        patch, pooled = self._extract_patch_and_pooled(outputs, pixel_values)
        patch = patch.to(dtype=self.project_patch.weight.dtype)
        pooled = pooled.to(dtype=self.project_pooled.weight.dtype)
        patch = self.project_patch(patch)
        pooled = self.project_pooled(pooled)
        patch = F.normalize(patch, dim=1)
        pooled_norm = F.normalize(pooled, dim=1)
        heatmap = (patch * pooled_norm[:, :, None, None]).sum(dim=1, keepdim=True)
        return {"pooled": pooled, "patch": patch, "heatmap": heatmap}

    def forward(self, rgb_01: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.model is None:
            return self.fallback(rgb_01, self.prompt_text)
        return self._forward_florence(rgb_01)


class PromptConditioner(nn.Module):
    def __init__(self, feature_channels: Sequence[int], prompt_dim: int) -> None:
        super().__init__()
        self.feature_projs = nn.ModuleList(
            [nn.Conv2d(ch + 1, ch, kernel_size=1) for ch in feature_channels]
        )
        self.gates = nn.ModuleList(
            [nn.Sequential(nn.Linear(prompt_dim, ch * 2), nn.GELU()) for ch in feature_channels]
        )

    def forward(
        self,
        features: Sequence[torch.Tensor],
        pooled_prompt: torch.Tensor,
        grounding_heatmap: torch.Tensor,
    ) -> List[torch.Tensor]:
        conditioned: List[torch.Tensor] = []
        for feat, proj, gate in zip(features, self.feature_projs, self.gates):
            heat = F.interpolate(grounding_heatmap, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            fused = proj(torch.cat([feat, heat], dim=1))
            scale_bias = gate(pooled_prompt)
            scale, bias = torch.chunk(scale_bias, 2, dim=1)
            scale = torch.tanh(scale).unsqueeze(-1).unsqueeze(-1)
            bias = bias.unsqueeze(-1).unsqueeze(-1)
            conditioned.append(fused * (1.0 + scale) + bias)
        return conditioned


class GroundedFPNDecoder(nn.Module):
    def __init__(self, encoder_channels: Sequence[int], fpn_channels: int, prompt_dim: int) -> None:
        super().__init__()
        self.laterals = nn.ModuleList(
            [nn.Conv2d(ch, fpn_channels, kernel_size=1) for ch in encoder_channels]
        )
        self.smooth = nn.ModuleList([ConvGNAct(fpn_channels, fpn_channels) for _ in encoder_channels])
        self.fuse = nn.Sequential(
            ConvGNAct(fpn_channels * 4 + 1, fpn_channels),
            ResidualRefineBlock(fpn_channels),
            ResidualRefineBlock(fpn_channels),
        )
        self.prompt_proj = nn.Linear(prompt_dim, fpn_channels)
        self.low_level = nn.Sequential(ConvGNAct(encoder_channels[0], 64), ConvGNAct(64, 64))
        self.seg_head = nn.Sequential(ConvGNAct(fpn_channels + 64, 128), nn.Conv2d(128, 1, 1))

    def forward(
        self,
        features: Sequence[torch.Tensor],
        prompt_vec: torch.Tensor,
        grounding_heatmap: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        c1, c2, c3, c4 = features
        p4 = self.smooth[3](self.laterals[3](c4))
        p3 = self.smooth[2](
            self.laterals[2](c3)
            + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth[1](
            self.laterals[1](c2)
            + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.smooth[0](
            self.laterals[0](c1)
            + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        )
        fused = torch.cat(
            [
                p1,
                F.interpolate(p2, size=p1.shape[-2:], mode="bilinear", align_corners=False),
                F.interpolate(p3, size=p1.shape[-2:], mode="bilinear", align_corners=False),
                F.interpolate(p4, size=p1.shape[-2:], mode="bilinear", align_corners=False),
                F.interpolate(grounding_heatmap, size=p1.shape[-2:], mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        fused = self.fuse(fused)
        prompt_gate = self.prompt_proj(prompt_vec).unsqueeze(-1).unsqueeze(-1)
        fused = fused * (1.0 + torch.tanh(prompt_gate))
        low_level = self.low_level(c1)
        low_level = F.interpolate(low_level, size=fused.shape[-2:], mode="bilinear", align_corners=False)
        decoder_feat = torch.cat([fused, low_level], dim=1)
        coarse_logits = self.seg_head(decoder_feat)
        coarse_logits = F.interpolate(coarse_logits, size=out_hw, mode="bilinear", align_corners=False)
        decoder_feat = F.interpolate(decoder_feat, size=out_hw, mode="bilinear", align_corners=False)
        return {"coarse_logits": coarse_logits, "decoder_feat": decoder_feat}


def compute_image_edges(rgb_01: torch.Tensor) -> torch.Tensor:
    gray = 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]
    sobel_x = torch.tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
        dtype=gray.dtype,
        device=gray.device,
    ).unsqueeze(0)
    sobel_y = torch.tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
        dtype=gray.dtype,
        device=gray.device,
    ).unsqueeze(0)
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return mag


class BoundaryRefinementHead(nn.Module):
    def __init__(self, decoder_channels: int, refiner_channels: int, prompt_dim: int) -> None:
        super().__init__()
        self.prompt_proj = nn.Linear(prompt_dim, refiner_channels)
        self.block = nn.Sequential(
            ConvGNAct(decoder_channels + 3, refiner_channels),
            ResidualRefineBlock(refiner_channels),
            ResidualRefineBlock(refiner_channels),
        )
        self.refine_logits = nn.Conv2d(refiner_channels, 1, kernel_size=1)
        self.edge_logits = nn.Conv2d(refiner_channels, 1, kernel_size=1)

    def forward(
        self,
        decoder_feat: torch.Tensor,
        coarse_logits: torch.Tensor,
        rgb_01_out: torch.Tensor,
        grounding_heatmap: torch.Tensor,
        prompt_vec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        edges = compute_image_edges(rgb_01_out)
        coarse_prob = torch.sigmoid(coarse_logits)
        heat = F.interpolate(grounding_heatmap, size=decoder_feat.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([decoder_feat, coarse_prob, edges, heat], dim=1)
        x = self.block(x)
        gate = self.prompt_proj(prompt_vec).unsqueeze(-1).unsqueeze(-1)
        x = x * (1.0 + torch.tanh(gate))
        refine_delta = self.refine_logits(x)
        edge_logits = self.edge_logits(x)
        final_logits = coarse_logits + refine_delta
        return {
            "refine_delta": refine_delta,
            "edge_logits": edge_logits,
            "final_logits": final_logits,
        }


class FGOSAM2Model(nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args
        self.backbone = HieraBackbone(args)
        self.grounding = FlorenceGroundingBranch(args, prompt_dim=args.prompt_channels)
        self.prompt_conditioner = PromptConditioner(
            feature_channels=self.backbone.out_channels,
            prompt_dim=args.prompt_channels,
        )
        self.decoder = GroundedFPNDecoder(
            encoder_channels=self.backbone.out_channels,
            fpn_channels=args.decoder_channels,
            prompt_dim=args.prompt_channels,
        )
        self.refiner = BoundaryRefinementHead(
            decoder_channels=args.decoder_channels + 64,
            refiner_channels=args.refiner_channels,
            prompt_dim=args.prompt_channels,
        )

    def forward(self, x: torch.Tensor, rgb_01: torch.Tensor) -> Dict[str, torch.Tensor]:
        sam_features = self.backbone(x)
        grounding = self.grounding(rgb_01)
        prompt_vec = grounding["pooled"]
        grounding_heatmap = grounding["heatmap"]
        conditioned = self.prompt_conditioner(sam_features, prompt_vec, grounding_heatmap)
        decoded = self.decoder(
            conditioned,
            prompt_vec=prompt_vec,
            grounding_heatmap=grounding_heatmap,
            out_hw=(COMPETITION_HEIGHT, COMPETITION_WIDTH),
        )
        rgb_out = F.interpolate(rgb_01, size=(COMPETITION_HEIGHT, COMPETITION_WIDTH), mode="bilinear", align_corners=False)
        refined = self.refiner(
            decoder_feat=decoded["decoder_feat"],
            coarse_logits=decoded["coarse_logits"],
            rgb_01_out=rgb_out,
            grounding_heatmap=grounding_heatmap,
            prompt_vec=prompt_vec,
        )
        return {
            "seg_logits": refined["final_logits"],
            "coarse_logits": decoded["coarse_logits"],
            "edge_logits": refined["edge_logits"],
            "refine_delta": refined["refine_delta"],
            "grounding_heatmap": F.interpolate(
                grounding_heatmap,
                size=(COMPETITION_HEIGHT, COMPETITION_WIDTH),
                mode="bilinear",
                align_corners=False,
            ),
        }


def boundary_target(mask: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=3, stride=1, padding=1)
    return (dilated - eroded).clamp(0.0, 1.0)


def soft_dice_loss_from_probs(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def soft_iou_loss_from_probs(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dim=dims)
    union = probs.sum(dim=dims) + targets.sum(dim=dims) - inter
    return 1.0 - ((inter + eps) / (union + eps)).mean()


class SegmentationCriterion(nn.Module):
    def __init__(
        self,
        bce_weight: float,
        dice_weight: float,
        edge_weight: float,
        iou_weight: float,
        refine_weight: float,
    ) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.edge_weight = edge_weight
        self.iou_weight = iou_weight
        self.refine_weight = refine_weight

    def forward(self, outputs: Dict[str, torch.Tensor], mask: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        seg_logits = outputs["seg_logits"]
        coarse_logits = outputs["coarse_logits"]
        edge_logits = outputs["edge_logits"]
        seg_probs = torch.sigmoid(seg_logits)
        coarse_probs = torch.sigmoid(coarse_logits)
        edge_probs = torch.sigmoid(edge_logits)
        edge_tgt = boundary_target(mask)

        seg_bce = self.bce(seg_logits, mask)
        seg_dice = soft_dice_loss_from_probs(seg_probs, mask)
        seg_iou = soft_iou_loss_from_probs(seg_probs, mask)
        coarse_loss = 0.5 * self.bce(coarse_logits, mask) + 0.5 * soft_dice_loss_from_probs(coarse_probs, mask)
        edge_bce = self.bce(edge_logits, edge_tgt)
        edge_dice = soft_dice_loss_from_probs(edge_probs, edge_tgt)
        edge_loss = 0.7 * edge_bce + 0.3 * edge_dice

        total = (
            self.bce_weight * seg_bce
            + self.dice_weight * seg_dice
            + self.iou_weight * seg_iou
            + self.edge_weight * edge_loss
            + self.refine_weight * coarse_loss
        )
        return total, {
            "seg_bce": float(seg_bce.detach().item()),
            "seg_dice": float(seg_dice.detach().item()),
            "seg_iou": float(seg_iou.detach().item()),
            "coarse_loss": float(coarse_loss.detach().item()),
            "edge_bce": float(edge_bce.detach().item()),
            "edge_dice": float(edge_dice.detach().item()),
            "loss": float(total.detach().item()),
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
        return float(self.thresholds[idx].item()), {
            "binary_f1": float(f1[idx].item()),
            "iou": float(iou[idx].item()),
            "precision": float(precision[idx].item()),
            "recall": float(recall[idx].item()),
        }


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
        tp = float((preds * targets).sum().item())
        fp = float((preds * (1.0 - targets)).sum().item())
        fn = float(((1.0 - preds) * targets).sum().item())
        self.tp += tp
        self.fp += fp
        self.fn += fn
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
        return {
            "loss": self.loss_sum / max(self.count, 1),
            "binary_f1": f1,
            "f1": f1,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "prob_f1": prob_f1,
            "probabilistic_f1": prob_f1,
            "prob_iou": prob_iou,
            "probabilistic_iou": prob_iou,
            "auc": self.auc.compute(),
        }


def per_image_metrics(prob: np.ndarray, mask: np.ndarray, threshold: float) -> Dict[str, Optional[float]]:
    prob = prob.astype(np.float32)
    mask = (mask >= 0.5).astype(np.uint8)
    pred = (prob >= threshold).astype(np.uint8)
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
    auc = auc_meter.compute()
    return {
        "binary_f1": binary_f1,
        "f1": binary_f1,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "prob_f1": prob_f1,
        "probabilistic_f1": prob_f1,
        "prob_iou": prob_iou,
        "probabilistic_iou": prob_iou,
        "auc": auc,
    }


def summarize_per_image_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    metric_names = [
        "binary_f1",
        "f1",
        "iou",
        "precision",
        "recall",
        "prob_f1",
        "probabilistic_f1",
        "prob_iou",
        "probabilistic_iou",
        "auc",
    ]
    out: Dict[str, Any] = {"count": len(rows)}
    for name in metric_names:
        vals = [
            float(row[name])
            for row in rows
            if row.get(name) is not None and not math.isnan(float(row[name]))
        ]
        out[name] = float(np.mean(vals)) if vals else None
    return out


def flatten_metrics(prefix: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in metrics.items():
        joined = f"{prefix}_{key}"
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                flat[f"{joined}_{child_key}"] = child_value
        else:
            flat[joined] = value
    return flat


def create_thresholds(args: argparse.Namespace) -> List[float]:
    return list(np.linspace(args.threshold_min, args.threshold_max, args.threshold_steps, dtype=np.float32))


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def ensure_prediction_hw(array01: np.ndarray) -> np.ndarray:
    if array01.shape == (COMPETITION_HEIGHT, COMPETITION_WIDTH):
        return array01
    image = Image.fromarray(np.clip(array01 * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    image = image.resize((COMPETITION_WIDTH, COMPETITION_HEIGHT), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def save_mask_png(path: Path, array01: np.ndarray) -> None:
    arr01 = ensure_prediction_hw(array01)
    arr = np.clip(arr01 * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def collate_metadata(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "rgb": torch.stack([item["rgb"] for item in batch], dim=0),
        "canvas_mask": torch.stack([item["canvas_mask"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "sample_id": [item["sample_id"] for item in batch],
        "dataset": [item["dataset"] for item in batch],
        "domain": [item["domain"] for item in batch],
        "split": [item["split"] for item in batch],
        "group_id": [item["group_id"] for item in batch],
        "difficulty_bucket": [item["difficulty_bucket"] for item in batch],
        "image_rel": [item["image_rel"] for item in batch],
        "mask_rel": [item["mask_rel"] for item in batch],
    }


def build_sampler(rows: Sequence[Dict[str, str]], phase_kind: str, oversample_sbvpi: float):
    if phase_kind != "finetuning":
        return None
    datasets = [str(row.get("dataset", "") or "").upper() for row in rows]
    if "SBVPI" not in datasets:
        return None
    weights = [oversample_sbvpi if name == "SBVPI" else 1.0 for name in datasets]
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def build_loaders(
    args: argparse.Namespace,
    dataset_root: Path,
    train_rows: Sequence[Dict[str, str]],
    val_rows: Sequence[Dict[str, str]],
    test_rows: Sequence[Dict[str, str]],
    phase_kind: str,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    train_ds = ManifestSegmentationDataset(
        train_rows,
        dataset_root=dataset_root,
        canvas_size=(args.canvas_width, args.canvas_height),
        output_size=(args.image_width, args.image_height),
        train_mode=True,
    )
    val_ds = ManifestSegmentationDataset(
        val_rows,
        dataset_root=dataset_root,
        canvas_size=(args.canvas_width, args.canvas_height),
        output_size=(args.image_width, args.image_height),
        train_mode=False,
    )
    test_ds = (
        ManifestSegmentationDataset(
            test_rows,
            dataset_root=dataset_root,
            canvas_size=(args.canvas_width, args.canvas_height),
            output_size=(args.image_width, args.image_height),
            train_mode=False,
        )
        if test_rows
        else None
    )
    common_loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "persistent_workers": args.persistent_workers and args.num_workers > 0,
        "collate_fn": collate_metadata,
    }
    sampler = build_sampler(train_rows, phase_kind=phase_kind, oversample_sbvpi=args.oversample_sbvpi)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=False,
        **common_loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            **common_loader_kwargs,
        )
    return train_loader, val_loader, test_loader


def load_checkpoint_weights(
    model: nn.Module,
    checkpoint_path: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=device)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info(
        "Loaded init checkpoint %s | missing=%d unexpected=%d",
        str(checkpoint_path),
        len(missing),
        len(unexpected),
    )
    return payload if isinstance(payload, dict) else {"model": state_dict}


def auto_discover_phase1_checkpoint(output_dir: Path) -> Optional[Path]:
    parent = output_dir.parent
    candidates = [
        parent / "phase1_pretrain" / "best.pt",
        parent / "phase1_pretrain" / "last.pt",
        parent / "runs" / "phase1_pretrain" / "best.pt",
        parent / "runs" / "phase1_pretrain" / "last.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    best_metric: float,
    best_threshold: float,
    args: argparse.Namespace,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "best_threshold": best_threshold,
            "args": vars(args),
            "extra": extra or {},
        },
        path,
    )


def maybe_resume(
    args: argparse.Namespace,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[int, float, float]:
    start_epoch = 1
    best_metric = -1.0
    best_threshold = 0.5
    if args.resume:
        resume_path = Path(args.resume).resolve()
        payload = torch.load(resume_path, map_location=device)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload.get("scaler", {}))
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_metric = float(payload.get("best_metric", -1.0))
        best_threshold = float(payload.get("best_threshold", 0.5))
        logger.info("Resumed training from %s at epoch %d", str(resume_path), start_epoch)
        return start_epoch, best_metric, best_threshold

    if infer_phase_kind(args.phase_name) == "finetuning":
        if args.init_checkpoint:
            init_path = Path(args.init_checkpoint).resolve()
        else:
            init_path = auto_discover_phase1_checkpoint(Path(args.output_dir).resolve())
        if init_path is None or not init_path.exists():
            raise FileNotFoundError(
                "Finetuning requires the pretrained phase-1 checkpoint. Pass --init-checkpoint or place phase1_pretrain/best.pt next to the finetune output dir."
            )
        payload = load_checkpoint_weights(model=model, checkpoint_path=init_path, device=device, logger=logger)
        best_threshold = float(payload.get("best_threshold", 0.5))
        logger.info("Finetuning initialized from pretrained checkpoint %s", str(init_path))
    return start_epoch, best_metric, best_threshold


def build_prediction_stem(batch: Dict[str, Any], index: int) -> str:
    image_rel = str(batch["image_rel"][index] or "")
    if image_rel:
        return sanitize_stem(Path(image_rel).stem)
    return sanitize_stem(str(batch["sample_id"][index]))


def infer_with_tta(
    model: nn.Module,
    images: torch.Tensor,
    rgb: torch.Tensor,
    device: torch.device,
    amp_enabled: bool,
    scales: Sequence[float],
    use_hflip: bool,
) -> Dict[str, torch.Tensor]:
    logits_accum: Optional[torch.Tensor] = None
    coarse_accum: Optional[torch.Tensor] = None
    edge_accum: Optional[torch.Tensor] = None
    count = 0
    for scale in scales:
        if abs(scale - 1.0) < 1e-8:
            scaled_images = images
            scaled_rgb = rgb
        else:
            h = max(32, int(round(images.shape[-2] * scale / 32.0) * 32))
            w = max(32, int(round(images.shape[-1] * scale / 32.0) * 32))
            scaled_images = F.interpolate(images, size=(h, w), mode="bilinear", align_corners=False)
            scaled_rgb = F.interpolate(rgb, size=(h, w), mode="bilinear", align_corners=False)
        variants = [(scaled_images, scaled_rgb, False)]
        if use_hflip:
            variants.append((torch.flip(scaled_images, dims=[-1]), torch.flip(scaled_rgb, dims=[-1]), True))
        for variant_images, variant_rgb, flipped in variants:
            with autocast_context(device, amp_enabled):
                outputs = model(variant_images, variant_rgb)
            seg = outputs["seg_logits"]
            coarse = outputs["coarse_logits"]
            edge = outputs["edge_logits"]
            if flipped:
                seg = torch.flip(seg, dims=[-1])
                coarse = torch.flip(coarse, dims=[-1])
                edge = torch.flip(edge, dims=[-1])
            if logits_accum is None:
                logits_accum = seg
                coarse_accum = coarse
                edge_accum = edge
            else:
                logits_accum = logits_accum + seg
                coarse_accum = coarse_accum + coarse
                edge_accum = edge_accum + edge
            count += 1
    assert logits_accum is not None and coarse_accum is not None and edge_accum is not None
    return {
        "seg_logits": logits_accum / count,
        "coarse_logits": coarse_accum / count,
        "edge_logits": edge_accum / count,
    }


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: SegmentationCriterion,
    device: torch.device,
    amp_enabled: bool,
    threshold: float,
    tune_threshold: bool,
    thresholds: Sequence[float],
    save_preds_dir: Optional[Path],
    collect_per_image: bool,
    tta_scales: Sequence[float],
    tta_hflip: bool,
) -> Dict[str, Any]:
    model.eval()
    global_metrics = RunningMetrics(threshold=threshold)
    per_dataset_metrics: Dict[str, RunningMetrics] = {}
    per_domain_metrics: Dict[str, RunningMetrics] = {}
    tuner = ThresholdTuner(thresholds) if tune_threshold else None
    per_image_rows: List[Dict[str, Any]] = []
    prob_dir = bin_dir = None
    if save_preds_dir is not None:
        prob_dir = ensure_dir(save_preds_dir / "probabilities")
        bin_dir = ensure_dir(save_preds_dir / "binary")

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            rgb = batch["rgb"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            outputs = infer_with_tta(
                model=model,
                images=images,
                rgb=rgb,
                device=device,
                amp_enabled=amp_enabled,
                scales=tta_scales,
                use_hflip=tta_hflip,
            )
            loss, _ = criterion(outputs, masks)
            probs = torch.sigmoid(outputs["seg_logits"])
            global_metrics.update(float(loss.item()) * images.shape[0], probs, masks)
            if tuner is not None:
                tuner.update(probs, masks)

            probs_cpu = probs.detach().float().cpu()
            masks_cpu = masks.detach().float().cpu()
            for i in range(images.shape[0]):
                dataset_name = batch["dataset"][i]
                domain_name = batch["domain"][i]
                if dataset_name not in per_dataset_metrics:
                    per_dataset_metrics[dataset_name] = RunningMetrics(threshold=threshold)
                if domain_name not in per_domain_metrics:
                    per_domain_metrics[domain_name] = RunningMetrics(threshold=threshold)
                per_dataset_metrics[dataset_name].update(
                    float(loss.item()), probs_cpu[i : i + 1], masks_cpu[i : i + 1]
                )
                per_domain_metrics[domain_name].update(
                    float(loss.item()), probs_cpu[i : i + 1], masks_cpu[i : i + 1]
                )

                if collect_per_image or save_preds_dir is not None:
                    prob_np = ensure_prediction_hw(probs_cpu[i, 0].numpy())
                    mask_np = ensure_prediction_hw(masks_cpu[i, 0].numpy())
                    row = {
                        "sample_id": batch["sample_id"][i],
                        "dataset": dataset_name,
                        "domain": domain_name,
                        "split": batch["split"][i],
                        "group_id": batch["group_id"][i],
                        "difficulty_bucket": batch["difficulty_bucket"][i],
                        "image_path": batch["image_rel"][i],
                        "mask_path": batch["mask_rel"][i],
                        "threshold": threshold,
                    }
                    row.update(per_image_metrics(prob_np, mask_np, threshold=threshold))
                    per_image_rows.append(row)

                if save_preds_dir is not None and prob_dir is not None and bin_dir is not None:
                    stem = build_prediction_stem(batch, i)
                    prob_np = ensure_prediction_hw(probs_cpu[i, 0].numpy())
                    bin_np = (prob_np >= threshold).astype(np.float32)
                    save_mask_png(prob_dir / f"{stem}.png", prob_np)
                    save_mask_png(bin_dir / f"{stem}.png", bin_np)

    global_summary = global_metrics.compute()
    selected_threshold = threshold
    if tuner is not None:
        selected_threshold, tuned = tuner.best()
        global_summary["tuned_threshold"] = selected_threshold
        global_summary["tuned_binary_f1"] = tuned["binary_f1"]
        global_summary["tuned_f1"] = tuned["binary_f1"]
        global_summary["tuned_iou"] = tuned["iou"]
        global_summary["tuned_precision"] = tuned["precision"]
        global_summary["tuned_recall"] = tuned["recall"]
    return {
        "metrics": global_summary,
        "per_dataset": {name: metric.compute() for name, metric in per_dataset_metrics.items()},
        "per_domain": {name: metric.compute() for name, metric in per_domain_metrics.items()},
        "per_image_rows": per_image_rows,
        "selected_threshold": selected_threshold,
    }


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: SegmentationCriterion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    accumulation_steps: int,
    max_grad_norm: float,
    threshold: float,
) -> Dict[str, Any]:
    model.train()
    metrics = RunningMetrics(threshold=threshold)
    optimizer.zero_grad(set_to_none=True)
    steps_in_epoch = 0
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        rgb = batch["rgb"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with autocast_context(device, amp_enabled):
            outputs = model(images, rgb)
            loss, _ = criterion(outputs, masks)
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
        metrics.update(
            float(loss.item()) * images.shape[0],
            torch.sigmoid(outputs["seg_logits"]).detach(),
            masks.detach(),
        )
    summary = metrics.compute()
    summary["optimizer_steps"] = steps_in_epoch
    return summary


def select_checkpoint_metric(eval_result: Dict[str, Any]) -> float:
    metrics = eval_result["metrics"]
    return float(metrics.get("binary_f1", metrics.get("f1", 0.0)))


def phase_selector_name(phase_kind: str, has_shadow_loader: bool) -> str:
    if phase_kind == "pretraining" and has_shadow_loader:
        return "shadow_real_val"
    return "val"


def group_summary(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    groups = sorted({str(row.get(key, "unknown") or "unknown") for row in rows})
    return {
        name: summarize_per_image_rows([row for row in rows if str(row.get(key, "unknown") or "unknown") == name])
        for name in groups
    }


def count_parameters(parameters: Iterable[torch.nn.Parameter]) -> int:
    return int(sum(param.numel() for param in parameters))


def build_optimizer(model: FGOSAM2Model, args: argparse.Namespace) -> torch.optim.Optimizer:
    florence_params: List[nn.Parameter] = []
    lora_params: List[nn.Parameter] = []
    backbone_other_params: List[nn.Parameter] = []
    decoder_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("grounding.model"):
            florence_params.append(param)
        elif "lora_" in name:
            lora_params.append(param)
        elif name.startswith("backbone."):
            backbone_other_params.append(param)
        else:
            decoder_params.append(param)
    param_groups = []
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": args.decoder_learning_rate})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_learning_rate})
    if backbone_other_params:
        param_groups.append({"params": backbone_other_params, "lr": args.lora_learning_rate})
    if florence_params:
        param_groups.append({"params": florence_params, "lr": args.florence_learning_rate})
    return torch.optim.AdamW(param_groups, lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.999))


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

    logger.info("Starting run: %s", args.phase_name)
    logger.info("Phase kind: %s", phase_kind)
    logger.info("Device: %s", str(device))
    logger.info("Output dir: %s", str(output_dir))

    train_rows = read_manifest(train_manifest, limit=args.limit_train)
    val_rows = read_manifest(val_manifest, limit=args.limit_val)
    test_rows = read_manifest(test_manifest, limit=args.limit_test) if test_manifest else []
    if not train_rows:
        raise ValueError(f"No rows found in train manifest: {train_manifest}")
    if not val_rows:
        raise ValueError(f"No rows found in val manifest: {val_manifest}")

    train_loader, val_loader, test_loader = build_loaders(
        args=args,
        dataset_root=dataset_root,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        phase_kind=phase_kind,
    )

    logger.info("Train samples: %d | per dataset: %s", len(train_rows), manifest_domain_summary(train_rows))
    logger.info("Val samples: %d | per dataset: %s", len(val_rows), manifest_domain_summary(val_rows))
    if test_rows:
        logger.info("Test samples: %d | per dataset: %s", len(test_rows), manifest_domain_summary(test_rows))

    model = FGOSAM2Model(args=args).to(device)
    criterion = SegmentationCriterion(
        bce_weight=args.bce_loss_weight,
        dice_weight=args.dice_loss_weight,
        edge_weight=args.edge_loss_weight,
        iou_weight=args.iou_loss_weight,
        refine_weight=args.refine_loss_weight,
    )
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = build_optimizer(model, args)
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / args.accumulation_steps)
    total_optimizer_steps = max(1, optimizer_steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group["lr"] for group in optimizer.param_groups],
        total_steps=total_optimizer_steps,
        pct_start=max(0.01, min(0.5, args.warmup_ratio)),
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    start_epoch, best_metric, best_threshold = maybe_resume(
        args=args,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=device,
        logger=logger,
    )

    total_params = count_parameters(model.parameters())
    trainable_param_count = count_parameters(trainable_params)
    lora_count = len(model.backbone.lora_modules)
    logger.info(
        "Model: %s | SAM backbone: %s | Florence backend: %s | trainable params: %d / %d",
        args.model_name,
        model.backbone.resolved_name,
        model.grounding.loaded_backend,
        trainable_param_count,
        total_params,
    )

    config = vars(args).copy()
    config.update(
        {
            "resolved_dataset_root": str(dataset_root),
            "resolved_train_manifest": str(train_manifest),
            "resolved_val_manifest": str(val_manifest),
            "resolved_test_manifest": str(test_manifest) if test_manifest else "",
            "device": str(device),
            "phase_kind": phase_kind,
            "resolved_sam_model_name": model.backbone.resolved_name,
            "florence_backend": model.grounding.loaded_backend,
            "train_dataset_counts": manifest_domain_summary(train_rows),
            "val_dataset_counts": manifest_domain_summary(val_rows),
            "test_dataset_counts": manifest_domain_summary(test_rows),
            "total_parameters": total_params,
            "trainable_parameters": trainable_param_count,
            "lora_module_count": lora_count,
            "lora_modules": model.backbone.lora_modules,
        }
    )
    write_json(output_dir / "config.json", config)

    history_rows: List[Dict[str, Any]] = []
    history_json_rows: List[Dict[str, Any]] = []
    thresholds = create_thresholds(args)
    shadow_loader = test_loader if phase_kind == "pretraining" and test_loader is not None else None
    selector_loader = shadow_loader if shadow_loader is not None else val_loader
    selector_name = phase_selector_name(phase_kind=phase_kind, has_shadow_loader=shadow_loader is not None)
    best_epoch = 0

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        logger.info("Epoch %d/%d", epoch, args.epochs)

        train_metrics = run_train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            amp_enabled=args.amp,
            accumulation_steps=args.accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            threshold=best_threshold,
        )

        selector_eval = evaluate_loader(
            model=model,
            loader=selector_loader,
            criterion=criterion,
            device=device,
            amp_enabled=args.amp,
            threshold=best_threshold,
            tune_threshold=args.tune_threshold,
            thresholds=thresholds,
            save_preds_dir=None,
            collect_per_image=False,
            tta_scales=[1.0],
            tta_hflip=False,
        )
        epoch_threshold = float(selector_eval["selected_threshold"]) if args.tune_threshold else best_threshold
        if args.tune_threshold and abs(epoch_threshold - best_threshold) > 1e-8:
            selector_eval = evaluate_loader(
                model=model,
                loader=selector_loader,
                criterion=criterion,
                device=device,
                amp_enabled=args.amp,
                threshold=epoch_threshold,
                tune_threshold=False,
                thresholds=thresholds,
                save_preds_dir=None,
                collect_per_image=False,
                tta_scales=[1.0],
                tta_hflip=False,
            )

        aux_val_eval = None
        if shadow_loader is not None:
            aux_val_eval = evaluate_loader(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                amp_enabled=args.amp,
                threshold=epoch_threshold,
                tune_threshold=False,
                thresholds=thresholds,
                save_preds_dir=None,
                collect_per_image=False,
                tta_scales=[1.0],
                tta_hflip=False,
            )

        selector_metric = select_checkpoint_metric(selector_eval)
        improved = selector_metric > best_metric
        if improved:
            best_metric = selector_metric
            best_threshold = epoch_threshold
            best_epoch = epoch
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_metric,
                best_threshold=best_threshold,
                args=args,
                extra={"selector_name": selector_name},
            )
            logger.info(
                "New best checkpoint at epoch %d | %s f1=%.6f | threshold=%.4f",
                epoch,
                selector_name,
                best_metric,
                best_threshold,
            )

        save_checkpoint(
            output_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_metric=best_metric,
            best_threshold=best_threshold,
            args=args,
            extra={"selector_name": selector_name},
        )
        if args.save_every_epoch:
            save_checkpoint(
                output_dir / f"epoch_{epoch:03d}.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_metric,
                best_threshold=best_threshold,
                args=args,
                extra={"selector_name": selector_name},
            )

        epoch_seconds = time.time() - epoch_start
        epoch_record = {
            "epoch": epoch,
            "learning_rate": current_lr(optimizer),
            "epoch_seconds": epoch_seconds,
            "threshold": epoch_threshold,
            **flatten_metrics("train", train_metrics),
            **flatten_metrics(selector_name, selector_eval["metrics"]),
        }
        for dataset_name, dataset_metrics in selector_eval["per_dataset"].items():
            for key, value in dataset_metrics.items():
                epoch_record[f"{selector_name}_{dataset_name}_{key}"] = value
        for domain_name, domain_metrics in selector_eval["per_domain"].items():
            for key, value in domain_metrics.items():
                epoch_record[f"{selector_name}_domain_{domain_name}_{key}"] = value

        epoch_json: Dict[str, Any] = {
            "epoch": epoch,
            "learning_rate": current_lr(optimizer),
            "epoch_seconds": epoch_seconds,
            "selector_name": selector_name,
            "best_threshold_so_far": best_threshold,
            "train": train_metrics,
            selector_name: selector_eval["metrics"],
            f"{selector_name}_per_dataset": selector_eval["per_dataset"],
            f"{selector_name}_per_domain": selector_eval["per_domain"],
            "best_metric_so_far": best_metric,
            "improved": improved,
        }
        if aux_val_eval is not None:
            epoch_json["val"] = aux_val_eval["metrics"]
            epoch_json["val_per_dataset"] = aux_val_eval["per_dataset"]
            epoch_json["val_per_domain"] = aux_val_eval["per_domain"]
            epoch_record.update(flatten_metrics("val", aux_val_eval["metrics"]))
            for dataset_name, dataset_metrics in aux_val_eval["per_dataset"].items():
                for key, value in dataset_metrics.items():
                    epoch_record[f"val_{dataset_name}_{key}"] = value
            for domain_name, domain_metrics in aux_val_eval["per_domain"].items():
                for key, value in domain_metrics.items():
                    epoch_record[f"val_domain_{domain_name}_{key}"] = value

        history_rows.append(epoch_record)
        history_json_rows.append(epoch_json)
        write_json(output_dir / f"metrics_epoch_{epoch:03d}.json", epoch_json)
        write_csv(output_dir / "history.csv", history_rows)
        write_json(output_dir / "history.json", history_json_rows)
        logger.info(json.dumps(epoch_record, default=float))

    best_ckpt = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    best_threshold = float(best_ckpt.get("best_threshold", best_threshold))

    summary: Dict[str, Any] = {
        "phase_name": args.phase_name,
        "phase_kind": phase_kind,
        "dataset_root": str(dataset_root),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "test_manifest": str(test_manifest) if test_manifest else "",
        "output_dir": str(output_dir),
        "device": str(device),
        "model_name": args.model_name,
        "sam_model_name": args.sam_model_name,
        "resolved_sam_model_name": model.backbone.resolved_name,
        "florence_model_name": args.florence_model_name,
        "florence_backend": model.grounding.loaded_backend,
        "image_width": args.image_width,
        "image_height": args.image_height,
        "canvas_width": args.canvas_width,
        "canvas_height": args.canvas_height,
        "best_epoch": best_epoch,
        "best_selector_metric": best_metric,
        "best_threshold": best_threshold,
        "selector_name": selector_name,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "test_samples": len(test_rows),
        "train_dataset_counts": manifest_domain_summary(train_rows),
        "val_dataset_counts": manifest_domain_summary(val_rows),
        "test_dataset_counts": manifest_domain_summary(test_rows),
        "total_parameters": total_params,
        "trainable_parameters": trainable_param_count,
        "lora_module_count": lora_count,
        "artifacts": {
            "config_json": str(output_dir / "config.json"),
            "history_csv": str(output_dir / "history.csv"),
            "history_json": str(output_dir / "history.json"),
            "train_log": str(output_dir / "train.log"),
            "best_checkpoint": str(output_dir / "best.pt"),
            "last_checkpoint": str(output_dir / "last.pt"),
            "summary_json": str(output_dir / "summary.json"),
        },
    }

    final_val_eval = evaluate_loader(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        amp_enabled=args.amp,
        threshold=best_threshold,
        tune_threshold=False,
        thresholds=thresholds,
        save_preds_dir=(output_dir / "val_predictions") if args.save_preds else None,
        collect_per_image=args.save_preds,
        tta_scales=args.tta_scales,
        tta_hflip=args.tta_horizontal_flip,
    )
    summary["final_val_metrics"] = final_val_eval["metrics"]
    summary["final_val_per_dataset"] = final_val_eval["per_dataset"]
    summary["final_val_per_domain"] = final_val_eval["per_domain"]

    if test_loader is not None:
        test_pred_dir = output_dir / "test_predictions"
        final_test_eval = evaluate_loader(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            amp_enabled=args.amp,
            threshold=best_threshold,
            tune_threshold=False,
            thresholds=thresholds,
            save_preds_dir=test_pred_dir if args.save_preds else None,
            collect_per_image=True,
            tta_scales=args.tta_scales,
            tta_hflip=args.tta_horizontal_flip,
        )

        per_image_rows = final_test_eval["per_image_rows"]
        write_csv(output_dir / "test_per_image_metrics.csv", per_image_rows)
        macro_all = summarize_per_image_rows(per_image_rows)
        macro_by_dataset = group_summary(per_image_rows, "dataset")
        macro_by_domain = group_summary(per_image_rows, "domain")
        macro_real = summarize_per_image_rows([row for row in per_image_rows if str(row.get("domain", "")).lower() == "real"])
        macro_synthetic = summarize_per_image_rows([row for row in per_image_rows if str(row.get("domain", "")).lower() == "synthetic"])
        macro_masd = summarize_per_image_rows([row for row in per_image_rows if str(row.get("dataset", "")).upper() == "MASD"])
        macro_sbvpi = summarize_per_image_rows([row for row in per_image_rows if str(row.get("dataset", "")).upper() == "SBVPI"])
        test_metrics = {
            "threshold": best_threshold,
            "micro": final_test_eval["metrics"],
            "micro_per_dataset": final_test_eval["per_dataset"],
            "micro_per_domain": final_test_eval["per_domain"],
            "macro_all": macro_all,
            "macro_by_dataset": macro_by_dataset,
            "macro_by_domain": macro_by_domain,
            "macro_real": macro_real,
            "macro_synthetic": macro_synthetic,
            "macro_MASD": macro_masd,
            "macro_SBVPI": macro_sbvpi,
            "artifacts": {
                "per_image_csv": str(output_dir / "test_per_image_metrics.csv"),
                "probability_masks_dir": str(test_pred_dir / "probabilities"),
                "binary_masks_dir": str(test_pred_dir / "binary"),
            },
        }
        write_json(output_dir / "test_metrics.json", test_metrics)
        summary["test_metrics"] = test_metrics
        summary["artifacts"]["test_metrics_json"] = str(output_dir / "test_metrics.json")
        summary["artifacts"]["test_per_image_csv"] = str(output_dir / "test_per_image_metrics.csv")

    write_json(output_dir / "summary.json", summary)
    logger.info("Run complete. Summary written to %s", str(output_dir / "summary.json"))
    logger.info(json.dumps(summary, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

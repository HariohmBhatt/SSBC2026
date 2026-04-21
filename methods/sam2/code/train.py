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
from PIL import Image, ImageEnhance, ImageFilter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except ImportError as exc:
    raise RuntimeError(
        "This train.py requires PyTorch. Install torch/torchvision in the hosted environment."
    ) from exc


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_MODEL_ALIAS = "sam2_hiera_b_plus"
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
        description="SSBC 2026 Stage 1 Track 1 hosted foundation-model trainer"
    )

    parser.add_argument("--dataset-root", required=True, help="Root dataset directory")
    parser.add_argument("--train-manifest", required=True, help="Training CSV manifest")
    parser.add_argument("--val-manifest", required=True, help="Validation CSV manifest")
    parser.add_argument("--test-manifest", default="", help="Optional test CSV manifest")
    parser.add_argument("--output-dir", required=True, help="Run output directory")
    parser.add_argument("--phase-name", default="phase1_pretrain", help="Phase name")
    parser.add_argument(
        "--image-size",
        type=int,
        default=400,
        help="Legacy compatibility arg; ignored in favor of width/height",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Epoch count")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--limit-train", type=int, default=0, help="Optional train limit")
    parser.add_argument("--limit-val", type=int, default=0, help="Optional val limit")
    parser.add_argument("--limit-test", type=int, default=0, help="Optional test limit")
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")

    parser.add_argument("--image-width", type=int, default=400, help="Input width")
    parser.add_argument("--image-height", type=int, default=300, help="Input height")
    parser.add_argument(
        "--encoder-name",
        default=DEFAULT_MODEL_ALIAS,
        help="Legacy alias for the foundation backbone choice",
    )
    parser.add_argument(
        "--model-name",
        default="",
        help="Foundation backbone name or alias. Default resolves to a Hiera-B+ candidate.",
    )
    parser.add_argument(
        "--foundation-checkpoint",
        default="",
        help="Optional local timm-compatible pretrained backbone checkpoint",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pretrained foundation backbone weights when available",
    )
    parser.add_argument("--decoder-channels", type=int, default=256, help="Decoder width")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument(
        "--accumulation-steps", type=int, default=1, help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use mixed precision on CUDA",
    )
    parser.add_argument(
        "--tune-threshold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune binary threshold on validation",
    )
    parser.add_argument(
        "--save-preds",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save validation/test predictions",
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
        help="Pin DataLoader memory",
    )
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use persistent workers when num_workers > 0",
    )
    parser.add_argument("--edge-loss-weight", type=float, default=0.35, help="Edge loss weight")
    parser.add_argument("--dice-loss-weight", type=float, default=1.0, help="Dice loss weight")
    parser.add_argument("--bce-loss-weight", type=float, default=1.0, help="BCE loss weight")
    parser.add_argument(
        "--oversample-sbvpi",
        type=float,
        default=1.35,
        help="Extra sampling weight for SBVPI in finetuning",
    )
    parser.add_argument("--threshold-min", type=float, default=0.30, help="Threshold tuning min")
    parser.add_argument("--threshold-max", type=float, default=0.70, help="Threshold tuning max")
    parser.add_argument(
        "--threshold-steps", type=int, default=17, help="Threshold tuning step count"
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clip norm")
    parser.add_argument(
        "--save-every-epoch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save per-epoch checkpoints",
    )
    parser.add_argument("--drop-path-rate", type=float, default=0.10, help="Backbone drop-path")
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank for backbone attention")
    parser.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument(
        "--train-backbone-norms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep backbone normalization layers trainable",
    )
    parser.add_argument(
        "--train-backbone-positional",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep backbone positional embeddings trainable",
    )

    args = parser.parse_args()

    if args.image_width != 400 or args.image_height != 300:
        raise ValueError("This hosted trainer is fixed to the competition size: 400x300 (W x H).")
    if args.image_size != 400:
        print(
            f"[warning] --image-size={args.image_size} is ignored; using 400x300 as required.",
            file=sys.stderr,
        )
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be >= 1")
    if args.lora_rank < 0:
        raise ValueError("--lora-rank must be >= 0")

    args.model_name = args.model_name or args.encoder_name or DEFAULT_MODEL_ALIAS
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
    lower = phase_name.lower()
    if "finetune" in lower or "fine_tune" in lower:
        return "finetuning"
    return "pretraining"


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


class ManifestSegmentationDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        dataset_root: Path,
        image_size: Tuple[int, int],
        train_mode: bool,
    ) -> None:
        self.rows = list(rows)
        self.dataset_root = dataset_root
        self.image_width, self.image_height = image_size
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
                "Manifest row is missing image or mask path columns. "
                "Expected dataset_root_relative_* or repo_relative_*."
            )
        image_path = self.dataset_root / str(image_rel)
        mask_path = self.dataset_root / str(mask_rel)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        return SampleRecord(row=row, image_path=image_path, mask_path=mask_path)

    def _apply_train_augment(
        self, image: Image.Image, mask: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.15:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.0)))
        if random.random() < 0.20:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.20:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.20))
        if random.random() < 0.15:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.10))
        if random.random() < 0.10:
            image = ImageEnhance.Sharpness(image).enhance(random.uniform(0.8, 1.3))
        return image, mask

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self._resolve_paths(self.rows[index])

        with Image.open(record.image_path) as img_handle:
            image = img_handle.convert("RGB")
        with Image.open(record.mask_path) as mask_handle:
            mask = mask_handle.convert("L")

        image = image.resize((self.image_width, self.image_height), Image.Resampling.BILINEAR)
        mask = mask.resize((self.image_width, self.image_height), Image.Resampling.NEAREST)

        if self.train_mode:
            image, mask = self._apply_train_augment(image, mask)

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        mask_np = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        image_np = (image_np - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )

        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).contiguous()

        row = record.row
        sample_id = row.get("sample_id") or record.image_path.stem
        return {
            "image": image_tensor,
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
            "This trainer requires timm for the Hiera/SAM2-style foundation backbone. "
            "Install dependencies from requirements_hosted_train.txt."
        ) from exc
    return timm


def resolve_hiera_model_name(requested_name: str) -> str:
    timm = import_timm()
    available = set(timm.list_models())
    if requested_name in available:
        return requested_name

    alias = requested_name.lower().replace("+", "plus")
    if alias in {DEFAULT_MODEL_ALIAS, "sam2.1_hiera_b_plus", "sam2_hiera_bplus", "hiera_b_plus"}:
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
        f"Could not resolve --model-name={requested_name!r} to a timm Hiera model. "
        "Pass a valid timm model name available in the hosted environment."
    )


class LoRALinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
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
        positional_tokens = ("pos", "position", "relative_position", "rel_pos")
        for name, param in backbone.named_parameters():
            if any(token in name.lower() for token in positional_tokens):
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
        self.conv1 = ConvGNAct(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8 if channels >= 8 else 1, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        return self.act(x + residual)


class HieraBackbone(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        checkpoint_path: str,
        drop_path_rate: float,
        lora_rank: int,
        lora_alpha: float,
        lora_dropout: float,
        train_backbone_norms: bool,
        train_backbone_positional: bool,
    ) -> None:
        super().__init__()
        timm = import_timm()
        resolved_name = resolve_hiera_model_name(model_name)
        self.resolved_name = resolved_name
        # The hosted timm Hiera checkpoints used here are 224-native and do not
        # interpolate positional embeddings for arbitrary rectangular inputs.
        self.input_hw = (224, 224)

        create_kwargs = {
            "model_name": resolved_name,
            "pretrained": pretrained and not checkpoint_path,
            "features_only": True,
            "out_indices": (0, 1, 2, 3),
        }
        if drop_path_rate > 0:
            create_kwargs["drop_path_rate"] = drop_path_rate

        try:
            self.backbone = timm.create_model(**create_kwargs)
        except TypeError:
            create_kwargs.pop("drop_path_rate", None)
            self.backbone = timm.create_model(**create_kwargs)

        if checkpoint_path:
            payload = torch.load(Path(checkpoint_path).resolve(), map_location="cpu")
            state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
            if state_dict is None and isinstance(payload, dict):
                state_dict = payload.get("model")
            if state_dict is None:
                state_dict = payload
            missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
            if len(unexpected) > 0 and len(missing) > 0:
                logging.getLogger("ssbc_train").info(
                    "Foundation checkpoint loaded with missing=%d unexpected=%d",
                    len(missing),
                    len(unexpected),
                )

        self.out_channels = list(self.backbone.feature_info.channels())
        self.lora_modules = inject_lora_adapters(
            self.backbone,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )
        freeze_backbone_for_peft(
            self.backbone,
            train_backbone_norms=train_backbone_norms,
            train_backbone_positional=train_backbone_positional,
        )
        for module in self.backbone.modules():
            if isinstance(module, LoRALinear):
                module.lora_a.requires_grad = True
                module.lora_b.requires_grad = True

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = self.backbone(x)
        return list(features)


class FoundationFPNDecoder(nn.Module):
    def __init__(self, encoder_channels: Sequence[int], fpn_channels: int = 256) -> None:
        super().__init__()
        self.laterals = nn.ModuleList(
            [nn.Conv2d(ch, fpn_channels, kernel_size=1) for ch in encoder_channels]
        )
        self.smooth = nn.ModuleList([ConvGNAct(fpn_channels, fpn_channels) for _ in encoder_channels])
        self.fuse = nn.Sequential(
            ConvGNAct(fpn_channels * 4, fpn_channels),
            ResidualRefineBlock(fpn_channels),
            ResidualRefineBlock(fpn_channels),
        )
        self.low_level = nn.Sequential(
            ConvGNAct(encoder_channels[0], 64),
            ConvGNAct(64, 64),
        )
        self.context_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.seg_head = nn.Sequential(
            ConvGNAct(fpn_channels + 64, 128),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        self.edge_head = nn.Sequential(
            ConvGNAct(fpn_channels + 64, 128),
            nn.Conv2d(128, 1, kernel_size=1),
        )

    def forward(
        self, features: Sequence[torch.Tensor], out_hw: Tuple[int, int]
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
            ],
            dim=1,
        )
        fused = self.fuse(fused)
        fused = fused * self.context_gate(fused) + fused
        low_level = self.low_level(c1)
        low_level = F.interpolate(low_level, size=fused.shape[-2:], mode="bilinear", align_corners=False)
        decoder_feat = torch.cat([fused, low_level], dim=1)

        seg_logits = self.seg_head(decoder_feat)
        edge_logits = self.edge_head(decoder_feat)
        seg_logits = F.interpolate(seg_logits, size=out_hw, mode="bilinear", align_corners=False)
        edge_logits = F.interpolate(edge_logits, size=out_hw, mode="bilinear", align_corners=False)
        return {"seg_logits": seg_logits, "edge_logits": edge_logits}


class ScleraFoundationSegModel(nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.backbone = HieraBackbone(
            model_name=args.model_name,
            pretrained=args.pretrained,
            checkpoint_path=args.foundation_checkpoint,
            drop_path_rate=args.drop_path_rate,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            train_backbone_norms=args.train_backbone_norms,
            train_backbone_positional=args.train_backbone_positional,
        )
        self.decoder = FoundationFPNDecoder(
            encoder_channels=self.backbone.out_channels,
            fpn_channels=args.decoder_channels,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        backbone_input = x
        if backbone_input.shape[-2:] != self.backbone.input_hw:
            backbone_input = F.interpolate(
                backbone_input,
                size=self.backbone.input_hw,
                mode="bilinear",
                align_corners=False,
            )
        return self.decoder(self.backbone(backbone_input), out_hw=(x.shape[-2], x.shape[-1]))


def boundary_target(mask: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=3, stride=1, padding=1)
    return (dilated - eroded).clamp(0.0, 1.0)


def soft_dice_loss_from_probs(
    probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


class SegmentationCriterion(nn.Module):
    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        edge_weight: float = 0.35,
    ) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.edge_weight = edge_weight

    def forward(
        self, outputs: Dict[str, torch.Tensor], mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        seg_logits = outputs["seg_logits"]
        edge_logits = outputs["edge_logits"]
        seg_probs = torch.sigmoid(seg_logits)
        edge_probs = torch.sigmoid(edge_logits)
        edge_tgt = boundary_target(mask)

        seg_bce = self.bce(seg_logits, mask)
        seg_dice = soft_dice_loss_from_probs(seg_probs, mask)
        edge_bce = self.bce(edge_logits, edge_tgt)
        edge_dice = soft_dice_loss_from_probs(edge_probs, edge_tgt)
        edge_loss = 0.7 * edge_bce + 0.3 * edge_dice
        total = self.bce_weight * seg_bce + self.dice_weight * seg_dice + self.edge_weight * edge_loss

        return total, {
            "seg_bce": float(seg_bce.detach().item()),
            "seg_dice": float(seg_dice.detach().item()),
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


def per_image_metrics(
    prob: np.ndarray, mask: np.ndarray, threshold: float
) -> Dict[str, Optional[float]]:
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


def save_mask_png(path: Path, array01: np.ndarray) -> None:
    arr = np.clip(array01 * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def collate_metadata(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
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
        image_size=(args.image_width, args.image_height),
        train_mode=True,
    )
    val_ds = ManifestSegmentationDataset(
        val_rows,
        dataset_root=dataset_root,
        image_size=(args.image_width, args.image_height),
        train_mode=False,
    )
    test_ds = (
        ManifestSegmentationDataset(
            test_rows,
            dataset_root=dataset_root,
            image_size=(args.image_width, args.image_height),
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
                "Finetuning requires the pretrained phase-1 checkpoint. Pass --init-checkpoint "
                "or place phase1_pretrain/best.pt next to the finetune output dir."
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
            masks = batch["mask"].to(device, non_blocking=True)

            with autocast_context(device, amp_enabled):
                outputs = model(images)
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
                    prob_np = probs_cpu[i, 0].numpy()
                    mask_np = masks_cpu[i, 0].numpy()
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
                    prob_np = probs_cpu[i, 0].numpy()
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
        masks = batch["mask"].to(device, non_blocking=True)
        with autocast_context(device, amp_enabled):
            outputs = model(images)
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

    model = ScleraFoundationSegModel(args=args).to(device)
    criterion = SegmentationCriterion(
        bce_weight=args.bce_loss_weight,
        dice_weight=args.dice_loss_weight,
        edge_weight=args.edge_loss_weight,
    )

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / args.accumulation_steps)
    total_optimizer_steps = max(1, optimizer_steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        total_steps=total_optimizer_steps,
        pct_start=0.10,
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
    backbone_name = model.backbone.resolved_name
    lora_count = len(model.backbone.lora_modules)
    logger.info(
        "Foundation backbone: %s | LoRA modules: %d | trainable params: %d / %d",
        backbone_name,
        lora_count,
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
            "resolved_model_name": backbone_name,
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
        "resolved_model_name": backbone_name,
        "image_width": args.image_width,
        "image_height": args.image_height,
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
        )

        per_image_rows = final_test_eval["per_image_rows"]
        write_csv(output_dir / "test_per_image_metrics.csv", per_image_rows)

        macro_all = summarize_per_image_rows(per_image_rows)
        macro_by_dataset = group_summary(per_image_rows, "dataset")
        macro_by_domain = group_summary(per_image_rows, "domain")
        macro_real = summarize_per_image_rows(
            [row for row in per_image_rows if str(row.get("domain", "")).lower() == "real"]
        )
        macro_synthetic = summarize_per_image_rows(
            [row for row in per_image_rows if str(row.get("domain", "")).lower() == "synthetic"]
        )
        macro_masd = summarize_per_image_rows(
            [row for row in per_image_rows if str(row.get("dataset", "")).upper() == "MASD"]
        )
        macro_sbvpi = summarize_per_image_rows(
            [row for row in per_image_rows if str(row.get("dataset", "")).upper() == "SBVPI"]
        )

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

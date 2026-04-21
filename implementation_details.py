"""Code-backed implementation summary for the three Track 1 approaches.

This file is intentionally compact enough to be included in the PDF with
``\lstinputlisting`` while still preserving the key architecture and training
choices taken from the archived trainers and the saved run configs.
"""

IMPLEMENTATION_DETAILS = {
    "convnext_fpn": {
        "trainer_archive": "../workspace/analysis/trainers/convnext_baseline_train.py",
        "phase1_config": "../workspace/runs/phase1_pretrain/config.json",
        "phase2_config": "../workspace/runs/phase2_finetune/config.json",
        "architecture": {
            "encoder": "torchvision convnext_base with pretrained ImageNet weights",
            "decoder": "custom FPNDecoder with fpn_channels=256",
            "auxiliary_head": "edge head for boundary supervision",
            "output_heads": ["seg_logits", "edge_logits"],
        },
        "input_output": {
            "processed_input": "400x300 RGB",
            "backbone_input": "400x300",
            "competition_output": "400x300 PNG mask",
        },
        "phase1_hparams": {
            "batch_size": 8,
            "accumulation_steps": 1,
            "epochs": 20,
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "num_workers": 4,
            "amp": True,
        },
        "phase2_hparams": {
            "batch_size": 8,
            "accumulation_steps": 1,
            "epochs": 25,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "num_workers": 4,
            "amp": True,
            "init_checkpoint": "runs/phase1_pretrain/best.pt",
        },
        "loss": {
            "bce_loss_weight": 1.0,
            "dice_loss_weight": 1.0,
            "edge_loss_weight": 0.35,
            "edge_mix": "0.7 * BCE(edge) + 0.3 * Dice(edge)",
        },
    },
    "sam2_hiera_b_plus": {
        "trainer_archive": "../workspace/analysis/trainers/sam2_baseline_train.py",
        "phase1_config": "figures/run_compare/source/metrics/sam2_phase1/config.json",
        "phase2_config": "figures/run_compare/source/metrics/sam2_phase2/config.json",
        "architecture": {
            "encoder": "timm Hiera backbone resolved from sam2_hiera_b_plus",
            "resolved_model_name": "hiera_base_plus_224",
            "decoder": "FoundationFPNDecoder with decoder_channels=256",
            "adaptation": "LoRA on attention qkv/proj layers (48 injected modules)",
            "trainable_parameters": "8.97M / 77.93M total",
        },
        "input_output": {
            "processed_input": "400x300 RGB",
            "backbone_input": "224x224 after bilinear resize",
            "competition_output": "400x300 PNG mask",
        },
        "phase1_hparams": {
            "batch_size": 4,
            "accumulation_steps": 1,
            "epochs": 20,
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "decoder_channels": 256,
            "drop_path_rate": 0.10,
            "lora_rank": 8,
            "lora_alpha": 16.0,
            "lora_dropout": 0.05,
        },
        "phase2_hparams": {
            "batch_size": 4,
            "accumulation_steps": 1,
            "epochs": 20,
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "decoder_channels": 256,
            "threshold_range": [0.30, 0.70],
        },
        "loss": {
            "bce_loss_weight": 1.0,
            "dice_loss_weight": 1.0,
            "edge_loss_weight": 0.35,
            "oversample_sbvpi": 1.35,
        },
    },
    "fgo_sam2": {
        "trainer_archive": "../workspace/analysis/trainers/fgo_sam2_train.py",
        "phase1_config": "../workspace/analysis/three_approach/artifacts/remote_fgo_phase1/config.json",
        "phase2_config": "../workspace/analysis/three_approach/artifacts/remote_fgo_phase2/config.json",
        "architecture": {
            "encoder": "SAM-compatible Hiera backbone resolved from sam2_hiera_b",
            "resolved_model_name": "hiera_base_plus_224",
            "grounding_branch": "Florence-2-base image encoder with frozen weights",
            "decoder": "GroundedFPNDecoder with prompt conditioning",
            "refinement": "BoundaryRefinementHead with refinement and edge outputs",
            "adaptation": "LoRA on Hiera attention layers plus trainable decoder/refiner",
            "trainable_parameters": "7.55M / 308.02M total",
        },
        "input_output": {
            "processed_input": "400x300 RGB padded to a 672x448 canvas",
            "florence_input": "384x384 normalized tensor",
            "sam_backbone_input": "224x224 after bilinear resize",
            "competition_output": "400x300 PNG mask",
        },
        "phase1_hparams": {
            "batch_size": 16,
            "accumulation_steps": 1,
            "epochs": 20,
            "learning_rate": 1.5e-4,
            "decoder_learning_rate": 1.5e-4,
            "lora_learning_rate": 9e-5,
            "florence_learning_rate": 5e-6,
            "weight_decay": 1e-2,
            "warmup_ratio": 0.10,
            "prompt_channels": 128,
            "decoder_channels": 192,
            "refiner_channels": 96,
            "gradient_checkpointing": False,
        },
        "phase2_hparams": {
            "batch_size": 16,
            "accumulation_steps": 1,
            "epochs": 20,
            "learning_rate": 1.5e-4,
            "decoder_learning_rate": 1.5e-4,
            "lora_learning_rate": 9e-5,
            "florence_learning_rate": 5e-6,
            "weight_decay": 1e-2,
            "warmup_ratio": 0.10,
            "tta_scales": [1.0],
        },
        "loss": {
            "bce_loss_weight": 1.0,
            "dice_loss_weight": 1.0,
            "edge_loss_weight": 0.35,
            "iou_loss_weight": 0.25,
            "refine_loss_weight": 0.25,
            "oversample_sbvpi": 1.35,
        },
    },
}


def key_shapes() -> dict[str, tuple[str, str]]:
    return {
        name: (
            spec["input_output"].get("processed_input", "n/a"),
            spec["input_output"]["competition_output"],
        )
        for name, spec in IMPLEMENTATION_DETAILS.items()
    }


if __name__ == "__main__":
    import json

    print(json.dumps(IMPLEMENTATION_DETAILS, indent=2))

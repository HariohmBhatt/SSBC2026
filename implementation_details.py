r"""Code-backed implementation summary for the four Track 1 approaches.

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
    "pd_sam2": {
        "trainer_archive": "../workspace/analysis/trainers/pd_sam2_train.py",
        "model_archive": "../workspace/analysis/trainers/pd_sam2_model.py",
        "phase1_config": "../workspace/runs/pd_sam2_downloads/phase1_pdsam2_full_patched_8x2/config.json",
        "phase2_config": "../workspace/runs/pd_sam2_downloads/phase2_pdsam2_full_from_phase1_best/config.json",
        "architecture": {
            "core_model": "Hugging Face Sam2Model (sam2.1-hiera-base-plus)",
            "auxiliary_branch": "Frozen DINO-style auxiliary encoder; deployed run used facebook/dinov2-base",
            "prompt_module": "4-class prompt proposer for sclera / iris / skin / eyelid heatmaps",
            "decoder_head": "HQ mask head that fuses SAM decoder features, early high-resolution SAM features, and DINO features",
            "adaptation": "LoRA on SAM2 Hiera attention and SAM2 mask-decoder attention with prompt encoder frozen",
            "trainable_parameters": "5.52M / 165.42M total",
        },
        "input_output": {
            "processed_input": "400x300 RGB",
            "sam_input": "1024x1024 padded square path",
            "dino_input": "448x448 padded square path",
            "competition_output": "400x300 PNG mask",
        },
        "phase1_hparams": {
            "batch_size": 8,
            "accumulation_steps": 2,
            "oom_fallback": "4x4 to preserve effective batch 16",
            "epochs": 20,
            "learning_rate": 2e-4,
            "lora_learning_rate": 1e-4,
            "decoder_learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "amp": "bfloat16 auto",
            "gradient_checkpointing": True,
            "lora_rank": 8,
            "lora_alpha": 16.0,
            "lora_dropout": 0.05,
        },
        "phase2_hparams": {
            "batch_size": 8,
            "accumulation_steps": 2,
            "oom_fallback": "4x4 to preserve effective batch 16",
            "epochs": 20,
            "learning_rate": 2e-4,
            "lora_learning_rate": 1e-4,
            "decoder_learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "threshold_range": [0.30, 0.70],
            "tta_horizontal_flip": True,
        },
        "loss": {
            "bce_loss_weight": 1.0,
            "dice_loss_weight": 1.0,
            "edge_loss_weight": 0.35,
            "aux_loss_weight": 0.5,
            "prompt_loss_weight": 0.10,
            "iou_loss_weight": 0.05,
            "oversample_sbvpi": 1.35,
        },
    },
    "sclera_clip_hq_sam2": {
        "trainer_archive": "../workspace/jarvis_phase2_artifacts/train.py",
        "phase2_config": "../workspace/jarvis_phase2_artifacts/sclera_clip_hq_sam2_phase2/config.json",
        "phase2_summary": "../workspace/jarvis_phase2_artifacts/sclera_clip_hq_sam2_phase2/summary.json",
        "architecture": {
            "core_model": "Hugging Face Sam2Model (facebook/sam2.1-hiera-base-plus)",
            "adaptation": "Frozen SAM2 base with shared LoRA and domain-adaptive LoRA on vision and mask-decoder attention projections (76 adapted modules in the executed phase-2 run)",
            "text_branch": "Frozen CLIP text prototype bank from openai/clip-vit-base-patch32 via get_text_features, projected to decoder channels",
            "semantic_gating": "Text-conditioned semantic gates at 1/4, 1/8, and 1/16 scales",
            "decoder_head": "Boundary-aware HQ/FPN decoder with main mask head, boundary head, and auxiliary 1/4 and 1/8 mask heads",
            "domain_gate": "Two-pass SAM2 feature extraction: frozen no-adapter pass for domain gating, adapter-enabled pass for segmentation",
            "trainable_parameters": "8.07M / 81.40M total",
        },
        "input_output": {
            "processed_input": "400x300 RGB",
            "sam_input": "1024x1024 padded SAM2 path",
            "competition_output": "400x300 PNG mask",
        },
        "phase2_hparams": {
            "initializer": "runs/sclera_clip_hq_sam2_phase1_fast/best.pt",
            "batch_size": 4,
            "accumulation_steps": 4,
            "epochs": 30,
            "precision": "bf16",
            "gradient_checkpointing": False,
            "tta_horizontal_flip": False,
            "replay_ratio": 0.15,
            "phase2_sampling_targets": {"MASD": 0.45, "SBVPI": 0.40, "SYNCROI": 0.15},
            "limit_val": 256,
            "limit_test": 256,
            "save_preds": False,
            "consistency_start_epoch": 999,
        },
        "loss": {
            "bce_loss_weight": 1.0,
            "dice_loss_weight": 1.0,
            "edge_loss_weight": 0.35,
            "aux_1_4_loss_weight": 0.30,
            "aux_1_8_loss_weight": 0.20,
            "text_loss_weight": 0.10,
            "domain_loss_weight": 0.05,
            "consistency_loss_weight": 0.05,
            "edge_mix": "0.7 * BCE(boundary) + 0.3 * Dice(boundary)",
            "consistency_effective": "disabled in the executed run because consistency_start_epoch=999",
        },
        "phase2_metrics": {
            "best_epoch": 30,
            "best_selector_f1": 0.963673150759091,
            "best_threshold": 0.6499996781349182,
            "val_iou": 0.9304632130516206,
            "val_precision": 0.9635260693886506,
            "val_recall": 0.9650775475441264,
            "test_f1": 0.9631264153421379,
            "test_iou": 0.9296037095148403,
            "test_precision": 0.9621329350742267,
            "test_recall": 0.9653703027094118,
            "test_auc": 0.9984504557458989,
            "mean_epoch_minutes": 10.31,
            "peak_cuda_allocated_gb": 29.77,
            "estimated_training_cost_inr": 371.79,
            "evaluation_scope": "Capped MASD-only validation/test (256 samples each); SBVPI, SynCROI, and full mixed final-test values unavailable for this run",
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

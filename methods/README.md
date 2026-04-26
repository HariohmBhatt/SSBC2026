# Method Tracking

Each method lives in its own folder with this layout:

- `code/train.py`: the trainer used for that method
- `metrics/phase1/`: phase-1 run artifacts tracked in git
- `metrics/phase2/`: phase-2 run artifacts tracked in git

This branch is intended to preserve comparable run code and metrics snapshots for analysis.

Tracked method folders:

- `sam2/`: LoRA-adapted SAM2/Hiera baseline artifacts.
- `pd_sam2/`: prompt-driven SAM2 artifacts.
- `fgo_sam2/`: Florence-grounded SAM2 artifacts.
- `sclera_clip_hq_sam2/`: ScleraCLIP-HQ-SAM2 artifacts with CLIP text grounding, domain-adaptive LoRA, and HQ boundary decoding.

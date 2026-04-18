from __future__ import annotations

import numpy as np


class Predictor:
    def __init__(self, checkpoint_path: str | None = None, device: str = "cpu") -> None:
        self.checkpoint_path = checkpoint_path
        self.device = device

    def predict_probability(self, image_rgb: np.ndarray, sample: object | None = None) -> np.ndarray:
        rgb = image_rgb.astype(np.float32) / 255.0
        intensity = rgb.mean(axis=2)
        maxc = rgb.max(axis=2)
        minc = rgb.min(axis=2)
        saturation = np.where(maxc > 1e-6, (maxc - minc) / np.maximum(maxc, 1e-6), 0.0)
        score = 0.55 * intensity + 0.30 * (1.0 - saturation) + 0.15 * maxc
        score -= score.min()
        denom = score.max() - score.min()
        if denom > 1e-8:
            score /= denom
        return np.clip(score, 0.0, 1.0)

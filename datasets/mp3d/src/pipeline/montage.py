# pipeline/montage.py
from __future__ import annotations
import os
import math
from typing import List
import numpy as np
import cv2
import matplotlib.pyplot as plt


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def overlay_green(img_rgb: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = img_rgb.astype(np.float32).copy()
    m = (mask_u8 > 0)
    if m.any():
        green = np.array([0, 255, 0], dtype=np.float32)[None, None, :]
        out[m] = out[m] * (1.0 - alpha) + green * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_keep_aspect(img: np.ndarray, target_w: int) -> np.ndarray:
    if target_w <= 0:
        return img
    h, w = img.shape[:2]
    if w == target_w:
        return img
    scale = target_w / float(w)
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img, (target_w, nh), interpolation=cv2.INTER_AREA)


def make_montage(overlays: List[np.ndarray], titles: List[str], cols: int, out_path: str, dpi: int = 120) -> None:
    n = len(overlays)
    rows = int(math.ceil(n / cols))
    fig_w = cols * 4.2
    fig_h = rows * 3.2
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h))

    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])
    axes = axes.reshape(rows, cols)

    for i in range(rows * cols):
        r = i // cols
        c = i % cols
        ax = axes[r, c]
        ax.axis("off")
        if i < n:
            ax.imshow(overlays[i])
            ax.set_title(titles[i], fontsize=9)

    plt.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

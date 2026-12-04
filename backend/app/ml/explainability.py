"""Explainable AI methods preserved from GliomaScope_v2_Improved.ipynb."""

import random
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def gradcam_pp(model: nn.Module, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Closed-form Grad-CAM++ heatmap on model.features output, normalized to [0, 1]."""
    model.eval()
    with torch.enable_grad():
        fmap = model.features(x)
        logits = model.head(model.pool(fmap))
        grads = torch.autograd.grad(logits[0, class_idx], fmap)[0]

    g2, g3 = grads ** 2, grads ** 3
    sum_a = fmap.sum(dim=(2, 3), keepdim=True)
    alpha = g2 / (2 * g2 + sum_a * g3 + 1e-8)
    w = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True))

    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam_np = cam.detach().cpu().numpy()
    return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)


@torch.no_grad()
def occlusion_map(
    model: nn.Module,
    x: torch.Tensor,
    class_idx: int,
    patch: int = 32,
    stride: int = 16,
) -> np.ndarray:
    """Gradient-free sliding-window occlusion sensitivity heatmap, normalized to [0, 1]."""
    model.eval()
    base = F.softmax(model(x), 1)[0, class_idx].item()
    h = w = x.shape[-1]
    batch, coords = [], []
    for i in range(0, h - patch + 1, stride):
        for j in range(0, w - patch + 1, stride):
            xo = x.clone()
            xo[:, :, i : i + patch, j : j + patch] = 0
            batch.append(xo)
            coords.append((i, j))

    batch_t = torch.cat(batch)
    probs = torch.cat(
        [F.softmax(model(batch_t[k : k + 64]), 1)[:, class_idx] for k in range(0, len(batch_t), 64)]
    )
    drops = base - probs.cpu().numpy()

    heat, cnt = np.zeros((h, w)), np.zeros((h, w))
    for (i, j), d in zip(coords, drops):
        heat[i : i + patch, j : j + patch] += d
        cnt[i : i + patch, j : j + patch] += 1

    heat = np.clip(heat / np.maximum(cnt, 1), 0, None)
    return (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)


def agreement_score(cam_a: np.ndarray, cam_b: np.ndarray, top_frac: float = 0.25) -> float:
    """Explanation Agreement Score (EAS): IoU of top-25% salient pixels across two XAI maps."""
    a = cam_a >= np.quantile(cam_a, 1 - top_frac)
    b = cam_b >= np.quantile(cam_b, 1 - top_frac)
    return float((a & b).sum() / max((a | b).sum(), 1))


@torch.no_grad()
def faithfulness_gain(
    model: nn.Module,
    x: torch.Tensor,
    cam: np.ndarray,
    class_idx: int,
    frac: float = 0.2,
    n_random: int = 5,
) -> Tuple[float, float, float]:
    """Compare confidence drop from erasing top-20% explained pixels vs random rolled masks."""
    model.eval()
    p0 = F.softmax(model(x), 1)[0, class_idx].item()
    mask = (cam >= np.quantile(cam, 1 - frac)).astype(np.float32)

    def drop_with(m: np.ndarray) -> float:
        mt = torch.tensor(m)[None, None].to(x.device)
        return p0 - F.softmax(model(x * (1 - mt)), 1)[0, class_idx].item()

    d_exp = drop_with(mask)
    d_rand = float(
        np.mean(
            [
                drop_with(np.roll(mask, (random.randint(20, 200), random.randint(20, 200)), (0, 1)))
                for _ in range(n_random)
            ]
        )
    )
    return float(d_exp - d_rand), float(d_exp), float(d_rand)


def localise(cam: np.ndarray, thr: float = 0.5) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """Extract largest connected salient region >= thr as (x, y, w, h) and percentage area."""
    m = (cam >= thr).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0.0
    c = max(cnts, key=cv2.contourArea)
    box = cv2.boundingRect(c)
    area_pct = float(100 * cv2.contourArea(c) / m.size)
    return (int(box[0]), int(box[1]), int(box[2]), int(box[3])), area_pct


def colorize_heatmap(heat: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] heatmap to RGB JET array."""
    return cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[:, :, ::-1]


def overlay(img_rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend JET heatmap semi-transparently onto RGB MRI image."""
    hm = colorize_heatmap(heat)
    return np.uint8((1 - alpha) * img_rgb + alpha * hm)

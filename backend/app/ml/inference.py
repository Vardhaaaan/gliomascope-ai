"""Test-Time Augmentation (TTA) + Monte Carlo Dropout inference from GliomaScope_v2_Improved.ipynb."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def mc_predict(model: nn.Module, x: torch.Tensor, T: int = 30) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Perform 4-view TTA + T-pass Monte Carlo Dropout inference.

    Views: original, horizontal flip, roll(+8,+8), roll(-8,-8).
    Returns (mean_probs, std_probs, normalized_entropy).
    """
    model.eval()
    views = [
        x,
        torch.flip(x, [3]),
        torch.roll(x, (8, 8), (2, 3)),
        torch.roll(x, (-8, -8), (2, 3)),
    ]
    pooled = torch.cat([model.pool(model.features(v)) for v in views])

    for m in model.head.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    probs = torch.stack([F.softmax(model.head(pooled), 1) for _ in range(T)])
    probs = probs.mean(1, keepdim=True)
    model.eval()

    mean, std = probs.mean(0)[0], probs.std(0)[0]
    entropy = -(mean * torch.log(mean + 1e-8)).sum() / np.log(len(mean))
    return mean.cpu().numpy(), std.cpu().numpy(), float(entropy.item())

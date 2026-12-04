"""GliomaNet ResNet-50 architecture and singleton checkpoint loader."""

import logging
import threading
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torchvision import models

from app.ml.preprocessing import CLASSES

logger = logging.getLogger(__name__)


class GliomaNet(nn.Module):
    """Exact ResNet-50 + Dropout classifier head from GliomaScope_v2_Improved.ipynb."""

    def __init__(self, n_classes: int = 4, p: float = 0.4, pretrained_backbone: bool = False):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained_backbone else None
        base = models.resnet50(weights=weights)

        self.features = nn.Sequential(*list(base.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p),
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve torch.device safely based on availability and configuration."""
    pref = (preference or "auto").lower().strip()
    if pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "mps":
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        return torch.device("mps" if mps_ok else "cpu")
    if pref == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelManager:
    """Thread-safe singleton holding the loaded GliomaNet checkpoint."""

    def __init__(self) -> None:
        self.model: Optional[GliomaNet] = None
        self.device: torch.device = torch.device("cpu")
        self.checkpoint_path: Optional[Path] = None
        self.loaded: bool = False
        self.load_error: Optional[str] = None
        self.lock = threading.Lock()

    def load(self, checkpoint_path: Path, device_pref: str = "auto") -> None:
        """Load glioma_best.pt once without retraining or downloading backbone weights."""
        self.checkpoint_path = checkpoint_path
        self.device = resolve_device(device_pref)

        if not checkpoint_path.exists():
            self.model = None
            self.loaded = False
            self.load_error = (
                f"Trained checkpoint not found at '{checkpoint_path}'. "
                "Export glioma_best.pt from Google Colab and place it at this path."
            )
            logger.warning(self.load_error)
            return

        try:
            net = GliomaNet(n_classes=len(CLASSES), p=0.4, pretrained_backbone=False)
            try:
                state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            except TypeError:
                state = torch.load(checkpoint_path, map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            net.load_state_dict(state)
            net.to(self.device)
            net.eval()

            self.model = net
            self.loaded = True
            self.load_error = None
            logger.info("Loaded GliomaNet checkpoint from %s on device %s", checkpoint_path, self.device)
        except Exception as exc:
            self.model = None
            self.loaded = False
            self.load_error = f"Failed to load checkpoint '{checkpoint_path}': {exc}"
            logger.exception("Failed to load GliomaNet checkpoint")


model_manager = ModelManager()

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


def resolve_remote_checkpoint_url(
    download_url: str = "",
    hf_repo: str = "",
    hf_filename: str = "glioma_best.pt",
) -> str:
    """Resolve direct checkpoint download URL from MODEL_DOWNLOAD_URL or HF_MODEL_REPO."""
    url = (download_url or "").strip()
    if url:
        return url
    repo = (hf_repo or "").strip().strip("/")
    fname = (hf_filename or "glioma_best.pt").strip().lstrip("/")
    if repo:
        return f"https://huggingface.co/{repo}/resolve/main/{fname}"
    return ""


def ensure_checkpoint(
    checkpoint_path: Path,
    download_url: str = "",
    hf_repo: str = "",
    hf_filename: str = "glioma_best.pt",
    hf_token: str = "",
) -> Optional[str]:
    """Download glioma_best.pt once at startup if missing locally and remote URL/HF repo is configured."""
    if checkpoint_path.exists():
        return None

    url = resolve_remote_checkpoint_url(download_url, hf_repo, hf_filename)
    if not url:
        return None

    import httpx

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(".pt.downloading")
    headers = {}
    token = (hf_token or "").strip()
    if token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"

    logger.info("Downloading GliomaNet checkpoint from %s to %s", url, checkpoint_path)
    try:
        with httpx.Client(follow_redirects=True, timeout=300.0) as client:
            with client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
        tmp_path.replace(checkpoint_path)
        logger.info("Downloaded checkpoint to %s", checkpoint_path)
        return None
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        err = f"Failed to download checkpoint from '{url}': {exc}"
        logger.error(err)
        return err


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

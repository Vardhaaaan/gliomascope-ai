"""
Reproducible training script matching GliomaScope_v2_Improved.ipynb (Steps 2-6).

Downloads the Brain Tumor MRI Dataset via kagglehub, trains GliomaNet (ResNet-50)
for 15 epochs with the exact notebook hyperparameters, saves the best validation
checkpoint directly to backend/weights/glioma_best.pt, and evaluates on the test set.
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.model import GliomaNet, resolve_device  # noqa: E402
from app.ml.preprocessing import CropBrain, IMG, MEAN, STD  # noqa: E402


def find_dir(base: str, name: str) -> str:
    for d, subs, _ in os.walk(base):
        if name in subs:
            return os.path.join(d, name)
    raise FileNotFoundError(f"Could not find directory '{name}' inside '{base}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GliomaNet from GliomaScope_v2_Improved.ipynb")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs (notebook default: 15)")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size (notebook default: 32)")
    parser.add_argument(
        "--output",
        type=Path,
        default=BACKEND_DIR / "weights" / "glioma_best.pt",
        help="Output checkpoint path",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps")
    args = parser.parse_args()

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    import kagglehub

    root = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
    print("Dataset at:", root)
    train_dir = find_dir(root, "Training")
    test_dir = find_dir(root, "Testing")

    train_tf = transforms.Compose(
        [
            CropBrain(),
            transforms.Resize((IMG, IMG)),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            CropBrain(),
            transforms.Resize((IMG, IMG)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )

    full_train = datasets.ImageFolder(train_dir, transform=train_tf)
    full_val = datasets.ImageFolder(train_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)

    classes = full_train.classes
    glioma_idx = classes.index("glioma")
    print("Classes:", classes)

    idx = np.random.permutation(len(full_train))
    n_val = int(0.1 * len(idx))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    num_workers = 2 if device.type == "cuda" else 0
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        Subset(full_train, tr_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        Subset(full_val, val_idx),
        batch_size=64,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=64,
        shuffle=False,
        num_workers=num_workers,
    )
    print(f"train={len(tr_idx)}  val={len(val_idx)}  test={len(test_ds)}")

    model = GliomaNet(n_classes=len(classes), p=0.4, pretrained_backbone=True).to(device)

    class_w = torch.ones(len(classes))
    class_w[glioma_idx] = 1.5
    criterion = nn.CrossEntropyLoss(weight=class_w.to(device), label_smoothing=0.05)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[2e-4, 1e-3],
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def run_epoch(loader: DataLoader, train: bool = True):
        model.train(train)
        tot_loss, correct, n = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model(x)
                    loss = criterion(out, y)
                if train:
                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                tot_loss += loss.item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
                n += len(y)
        return tot_loss / n, correct / n

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(train_loader, train=True)
        vl, va = run_epoch(val_loader, train=False)
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), args.output)
        print(
            f"Epoch {ep}/{args.epochs} | train loss {tl:.3f} acc {ta:.3f} | "
            f"val loss {vl:.3f} acc {va:.3f} | {time.time() - t0:.0f}s"
        )

    model.load_state_dict(torch.load(args.output, map_location=device, weights_only=True))
    print(f"Best validation accuracy: {best_acc:.4f}")
    print(f"Saved checkpoint to: {args.output}")

    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            gts += y.tolist()

    print("\nTest Set Evaluation:")
    print(classification_report(gts, preds, target_names=classes, digits=3))


if __name__ == "__main__":
    main()

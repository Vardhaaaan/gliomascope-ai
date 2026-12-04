"""Preprocessing pipeline and notebook constants preserved from GliomaScope_v2_Improved.ipynb."""

import numpy as np
from PIL import Image
from torchvision import transforms

# Exact class ordering from ImageFolder on Brain Tumor MRI Dataset
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

GLIOMA_IDX = CLASSES.index("glioma")
NOTUMOR_IDX = CLASSES.index("notumor")

IMG = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Validation-tuned glioma-sensitive threshold from Step 6 error analysis
GLIOMA_THR = 0.25


class CropBrain:
    """Remove black background borders around the brain and pad to square (v2 domain alignment)."""

    def __init__(self, thr: int = 15, margin: int = 8):
        self.thr = thr
        self.margin = margin

    def __call__(self, pil: Image.Image) -> Image.Image:
        g = np.array(pil.convert("L"))
        ys, xs = np.where(g > self.thr)
        if len(ys) < 500:
            return pil
        m = self.margin
        x0, x1 = max(int(xs.min()) - m, 0), min(int(xs.max()) + m, g.shape[1])
        y0, y1 = max(int(ys.min()) - m, 0), min(int(ys.max()) + m, g.shape[0])
        crop = pil.convert("RGB").crop((x0, y0, x1, y1))
        w, h = crop.size
        s = max(w, h)
        sq = Image.new("RGB", (s, s), (0, 0, 0))
        sq.paste(crop, ((s - w) // 2, (s - h) // 2))
        return sq


brain_crop = CropBrain()

eval_tf = transforms.Compose(
    [
        CropBrain(),
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)

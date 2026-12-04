"""Trust triage logic and full MRI analysis pipeline from GliomaScope_v2_Improved.ipynb."""

import base64
import io
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from app.ml.explainability import (
    agreement_score,
    colorize_heatmap,
    faithfulness_gain,
    gradcam_pp,
    localise,
    occlusion_map,
    overlay,
)
from app.ml.inference import mc_predict
from app.ml.preprocessing import (
    CLASSES,
    DISPLAY_NAMES,
    GLIOMA_IDX,
    GLIOMA_THR,
    IMG,
    NOTUMOR_IDX,
    brain_crop,
    eval_tf,
)


def trust_triage(conf: float, entropy: float, eas: float, fg: float) -> Tuple[str, str, List[str]]:
    """
    Exact rule-based trust triage from GliomaScope_v2_Improved.ipynb.

    Thresholds:
    - conf < 0.80 -> "low confidence"
    - entropy > 0.35 -> "high uncertainty"
    - eas < 0.25 -> "XAI methods disagree"
    - fg < 0.05 -> "weak explanation faithfulness"
    """
    flags: List[str] = []
    if conf < 0.80:
        flags.append("low confidence")
    if entropy > 0.35:
        flags.append("high uncertainty")
    if eas < 0.25:
        flags.append("XAI methods disagree")
    if fg < 0.05:
        flags.append("weak explanation faithfulness")

    if len(flags) == 0:
        return "HIGH TRUST", "green", flags
    elif len(flags) == 1:
        return "REVIEW SUGGESTED", "orange", flags
    else:
        return "EXPERT REVIEW REQUIRED", "red", flags


def _np_to_data_url(arr: np.ndarray) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _pil_to_data_url(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_full_analysis(
    model: torch.nn.Module,
    device: torch.device,
    pil_image: Image.Image,
    mc_passes: int = 30,
) -> Dict[str, Any]:
    """Execute the complete GliomaScope v2 pipeline on a single PIL image."""
    pil_rgb = pil_image.convert("RGB")
    cropped_pil = brain_crop(pil_rgb).resize((IMG, IMG))
    img_np = np.array(cropped_pil)

    # Displayable square-fit original image (preserving original view before cropping)
    orig_display = pil_rgb.copy()
    orig_display.thumbnail((512, 512))

    x = eval_tf(pil_rgb).unsqueeze(0).to(device)

    # 1. Prediction + uncertainty via 4-view TTA & MC-Dropout
    mean_p, std_p, ent = mc_predict(model, x, T=mc_passes)
    pred = int(mean_p.argmax())
    conf = float(mean_p[pred])

    # 2. Explainable AI maps
    cam = gradcam_pp(model, x, pred)
    occ = occlusion_map(model, x, pred)

    # 3. Explanation quality + localization + trust triage
    eas = agreement_score(cam, occ)
    fg, d_exp, d_rand = faithfulness_gain(model, x, cam, pred)
    box, area = localise(cam)
    status, color, flags = trust_triage(conf, ent, eas, fg)

    # 4. Glioma-sensitive safety rule (v2)
    glioma_prob = float(mean_p[GLIOMA_IDX])
    glioma_possible = (pred != GLIOMA_IDX) and (glioma_prob >= GLIOMA_THR)
    if glioma_possible:
        flags.append(
            f"glioma probability {glioma_prob * 100:.0f}% (>= {GLIOMA_THR * 100:.0f}% threshold)"
        )
        status, color = "EXPERT REVIEW REQUIRED", "red"

    # 5. Plain-language verdict
    p_tumor = float(1.0 - mean_p[NOTUMOR_IDX])
    if pred == NOTUMOR_IDX:
        verdict = "NO TUMOR DETECTED"
    elif pred == GLIOMA_IDX:
        verdict = "GLIOMA DETECTED"
    else:
        verdict = f"NON-GLIOMA TUMOR ({CLASSES[pred].upper()})"

    if glioma_possible:
        verdict += "  - GLIOMA NOT EXCLUDED"

    # 6. Render visual outputs
    gradcam_heatmap_rgb = colorize_heatmap(cam)
    gradcam_overlay_rgb = overlay(img_np, cam)
    occlusion_heatmap_rgb = colorize_heatmap(occ)
    occlusion_overlay_rgb = overlay(img_np, occ)

    localization_overlay_rgb = gradcam_overlay_rgb.copy()
    has_box = box is not None and pred != NOTUMOR_IDX
    if has_box and box is not None:
        x0, y0, w, h = box
        cv2.rectangle(localization_overlay_rgb, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 2)

    # Thumbnail for session history
    thumb = cropped_pil.copy()
    thumb.thumbnail((128, 128))

    class_probs = [
        {
            "class_key": CLASSES[i],
            "class_name": DISPLAY_NAMES[CLASSES[i]],
            "probability": float(mean_p[i]),
            "std": float(std_p[i]),
            "is_predicted": i == pred,
            "is_glioma": i == GLIOMA_IDX,
        }
        for i in range(len(CLASSES))
    ]

    box_dict: Optional[Dict[str, Any]] = None
    if has_box and box is not None:
        box_dict = {
            "x": box[0],
            "y": box[1],
            "width": box[2],
            "height": box[3],
            "area_percent": round(area, 2),
        }

    return {
        "predicted_class": CLASSES[pred],
        "predicted_label": DISPLAY_NAMES[CLASSES[pred]],
        "verdict": verdict,
        "confidence": conf,
        "tumor_probability": p_tumor,
        "glioma_probability": glioma_prob,
        "glioma_threshold": GLIOMA_THR,
        "glioma_not_excluded": glioma_possible,
        "mc_dropout_passes": mc_passes,
        "class_probabilities": class_probs,
        "uncertainty": {
            "normalized_entropy": ent,
            "predicted_class_std": float(std_p[pred]),
            "mean_std_across_classes": float(np.mean(std_p)),
        },
        "explainability": {
            "explanation_agreement_score": eas,
            "faithfulness_gain": fg,
            "explained_drop": d_exp,
            "random_drop": d_rand,
            "localization_box": box_dict,
            "localization_note": (
                "Approximate bounding box derived from Grad-CAM++ activation >= 0.50. "
                "This is an interpretability indicator, NOT a clinical tumor segmentation mask."
            ),
        },
        "trust": {
            "status": status,
            "color": color,
            "flags": flags,
            "thresholds": {
                "min_confidence": 0.80,
                "max_entropy": 0.35,
                "min_eas": 0.25,
                "min_faithfulness_gain": 0.05,
                "glioma_escalation_threshold": GLIOMA_THR,
            },
        },
        "images": {
            "original_mri": _pil_to_data_url(orig_display),
            "cropped_mri": _np_to_data_url(img_np),
            "gradcam_heatmap": _np_to_data_url(gradcam_heatmap_rgb),
            "gradcam_overlay": _np_to_data_url(gradcam_overlay_rgb),
            "occlusion_heatmap": _np_to_data_url(occlusion_heatmap_rgb),
            "occlusion_overlay": _np_to_data_url(occlusion_overlay_rgb),
            "localization_overlay": _np_to_data_url(localization_overlay_rgb),
            "thumbnail": _pil_to_data_url(thumb),
        },
    }

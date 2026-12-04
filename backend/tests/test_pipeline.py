"""Comprehensive unit and API tests for GliomaScope AI backend."""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.ml.explainability import agreement_score, localise
from app.ml.model import GliomaNet
from app.ml.preprocessing import CLASSES, GLIOMA_THR, CropBrain
from app.ml.trust import run_full_analysis, trust_triage
from app.services.knowledge_base import retriever
from app.services.report import generate_pdf_report


def _make_mri_like_image(size=(256, 256)) -> Image.Image:
    """Create a synthetic grayscale-like RGB MRI test image with dark borders and bright brain ellipse."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    yy, xx = np.ogrid[: size[1], : size[0]]
    cx, cy = size[0] // 2, size[1] // 2
    mask = ((xx - cx) / 70.0) ** 2 + ((yy - cy) / 85.0) ** 2 <= 1.0
    arr[mask] = [140, 140, 140]
    lesion = ((xx - (cx + 20)) / 18.0) ** 2 + ((yy - (cy - 15)) / 18.0) ** 2 <= 1.0
    arr[lesion] = [235, 235, 235]
    return Image.fromarray(arr, mode="RGB")


def test_crop_brain_removes_black_borders():
    img = _make_mri_like_image((300, 300))
    cropped = CropBrain()(img)
    assert cropped.size[0] == cropped.size[1]
    assert cropped.size[0] < 300


def test_trust_triage_exact_notebook_rules():
    assert trust_triage(0.92, 0.10, 0.45, 0.30) == ("HIGH TRUST", "green", [])
    status, color, flags = trust_triage(0.75, 0.10, 0.45, 0.30)
    assert status == "REVIEW SUGGESTED"
    assert color == "orange"
    assert flags == ["low confidence"]

    status2, color2, flags2 = trust_triage(0.70, 0.40, 0.10, 0.01)
    assert status2 == "EXPERT REVIEW REQUIRED"
    assert color2 == "red"
    assert len(flags2) == 4


def test_agreement_and_localise():
    a = np.zeros((224, 224), dtype=np.float32)
    b = np.zeros((224, 224), dtype=np.float32)
    a[40:100, 40:100] = 0.9
    b[40:100, 40:100] = 0.8
    assert agreement_score(a, b) == pytest.approx(1.0, abs=1e-4)
    box, area = localise(a, thr=0.5)
    assert box is not None
    assert area > 5.0


def test_full_pipeline_and_pdf_with_untrained_state_dict():
    net = GliomaNet(n_classes=len(CLASSES), p=0.4, pretrained_backbone=False)
    net.eval()
    img = _make_mri_like_image()
    result = run_full_analysis(net, torch.device("cpu"), img, mc_passes=4)

    assert result["predicted_class"] in CLASSES
    assert len(result["class_probabilities"]) == 4
    assert sum(c["probability"] for c in result["class_probabilities"]) == pytest.approx(1.0, abs=1e-3)
    assert result["trust"]["status"] in {"HIGH TRUST", "REVIEW SUGGESTED", "EXPERT REVIEW REQUIRED"}
    assert result["glioma_threshold"] == GLIOMA_THR
    assert result["images"]["gradcam_overlay"].startswith("data:image/png;base64,")
    assert result["images"]["occlusion_overlay"].startswith("data:image/png;base64,")

    record = {
        "analysis_id": "test1234",
        "session_id": "sess1",
        "filename": "test_mri.png",
        "created_at": "2026-12-04 12:00:00 UTC",
        "device_used": "cpu",
        "inference_time_ms": 500,
        "disclaimer": "Research prototype only.",
        **result,
    }
    pdf_bytes = generate_pdf_report(record)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_knowledge_retriever():
    docs = retriever.retrieve("What is Grad-CAM++ and Faithfulness Gain?", top_k=3)
    titles = [d.title for d in docs]
    assert any("Grad-CAM++" in t for t in titles)


def test_api_endpoints_without_and_with_temp_checkpoint(tmp_path: Path, monkeypatch):
    # 1. Without checkpoint -> degraded health & 503 on /api/analyze
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["classes"] == CLASSES
        assert data["glioma_threshold"] == GLIOMA_THR

        img = _make_mri_like_image()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        if not data["model_loaded"]:
            r_fail = client.post(
                "/api/analyze",
                files={"file": ("scan.png", buf.getvalue(), "image/png")},
                data={"session_id": "s1"},
            )
            assert r_fail.status_code == 503

    # 2. Save a valid state_dict checkpoint to tmp_path and test full API lifecycle
    ckpt = tmp_path / "glioma_best.pt"
    net = GliomaNet(n_classes=len(CLASSES), p=0.4, pretrained_backbone=False)
    torch.save(net.state_dict(), ckpt)

    monkeypatch.setenv("MODEL_CHECKPOINT_PATH", str(ckpt))
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("MC_DROPOUT_PASSES", "4")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    from app.config import get_settings
    get_settings.cache_clear()

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True

        buf = io.BytesIO()
        _make_mri_like_image().save(buf, format="PNG")

        # Invalid extension check
        r_bad = client.post(
            "/api/analyze",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"session_id": "test-sess"},
        )
        assert r_bad.status_code == 400

        # Valid MRI analysis
        r_ok = client.post(
            "/api/analyze",
            files={"file": ("brain.png", buf.getvalue(), "image/png")},
            data={"session_id": "test-sess"},
        )
        assert r_ok.status_code == 200
        analysis = r_ok.json()
        aid = analysis["analysis_id"]

        # History endpoint
        r_hist = client.get("/api/history", params={"session_id": "test-sess"})
        assert r_hist.status_code == 200
        assert len(r_hist.json()["items"]) == 1
        assert r_hist.json()["items"][0]["analysis_id"] == aid

        # PDF report endpoint
        r_pdf = client.get(f"/api/report/{aid}", params={"session_id": "test-sess"})
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert r_pdf.content.startswith(b"%PDF")

        # Chat endpoint without GEMINI_API_KEY should cleanly return 503
        r_chat = client.post(
            "/api/chat",
            json={
                "session_id": "test-sess",
                "analysis_id": aid,
                "message": "Explain my MRI analysis.",
                "history": [],
            },
        )
        assert r_chat.status_code == 503

    get_settings.cache_clear()


def test_remote_checkpoint_url_and_noop_when_exists(tmp_path: Path):
    from app.ml.model import ensure_checkpoint, resolve_remote_checkpoint_url

    assert (
        resolve_remote_checkpoint_url(hf_repo="Vardhaaaan/gliomascope-weights", hf_filename="glioma_best.pt")
        == "https://huggingface.co/Vardhaaaan/gliomascope-weights/resolve/main/glioma_best.pt"
    )
    assert resolve_remote_checkpoint_url(download_url="https://example.com/a.pt") == "https://example.com/a.pt"

    existing = tmp_path / "glioma_best.pt"
    existing.write_bytes(b"ok")
    assert ensure_checkpoint(existing, hf_repo="Vardhaaaan/gliomascope-weights") is None


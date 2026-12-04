"""FastAPI application entrypoint for GliomaScope AI."""

import os
from pathlib import Path
import io
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import time
from typing import Any, Callable, Dict, Optional, Tuple

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.config import get_settings
from app.ml.model import ensure_checkpoint, model_manager
from app.ml.preprocessing import CLASSES, GLIOMA_THR
from app.ml.trust import run_full_analysis
from app.schemas import (
    AnalysisResult,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    HistoryItem,
    HistoryResponse,
)
from app.services.chatbot import (
    ChatbotUnavailableError,
    build_suggested_questions,
    generate_chat_reply,
)
from app.services.history import history_store
from app.services.report import generate_pdf_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("gliomascope")

MEDICAL_DISCLAIMER = (
    "GliomaScope AI is an experimental AI research and educational tool. Its predictions and visual "
    "explanations are not a medical diagnosis. Results must not be used independently to make medical "
    "decisions. Please consult a qualified radiologist or healthcare professional."
)

COLAB_EXPORT_INSTRUCTIONS = (
    "In Google Colab (GliomaScope_v2_Improved.ipynb), save the trained state_dict using:\n"
    "  torch.save(model.state_dict(), 'glioma_best.pt')\n"
    "Download 'glioma_best.pt' (or copy from Google Drive) and place it at 'backend/weights/glioma_best.pt' "
    "(or set MODEL_CHECKPOINT_PATH in backend/.env), then restart the backend."
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    dl_err = ensure_checkpoint(
        settings.checkpoint_path,
        download_url=settings.MODEL_DOWNLOAD_URL,
        hf_repo=settings.HF_MODEL_REPO,
        hf_filename=settings.HF_MODEL_FILENAME,
        hf_token=settings.HF_TOKEN,
    )
    model_manager.load(settings.checkpoint_path, settings.DEVICE)
    if dl_err and not model_manager.loaded:
        model_manager.load_error = dl_err
    yield


settings = get_settings()
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Interpretable Brain MRI Detection, Classification & Educational AI Assistant",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    cfg = get_settings()
    ckpt = cfg.checkpoint_path
    if not model_manager.loaded and ckpt.exists():
        with model_manager.lock:
            if not model_manager.loaded:
                model_manager.load(ckpt, cfg.DEVICE)
    return HealthResponse(
        status="ok" if model_manager.loaded else "degraded_missing_checkpoint",
        app_name=cfg.APP_NAME,
        version=cfg.APP_VERSION,
        model_loaded=model_manager.loaded,
        checkpoint_path=str(ckpt),
        checkpoint_exists=ckpt.exists(),
        load_error=model_manager.load_error,
        device=str(model_manager.device),
        gemini_configured=bool(cfg.GEMINI_API_KEY and cfg.GEMINI_API_KEY.strip()),
        gemini_model=cfg.GEMINI_MODEL,
        mc_dropout_passes=cfg.MC_DROPOUT_PASSES,
        glioma_threshold=GLIOMA_THR,
        classes=CLASSES,
        colab_export_instructions=COLAB_EXPORT_INSTRUCTIONS,
    )


def _default_analysis_runner(pil_img: Image.Image, mc_passes: int) -> Tuple[Dict[str, Any], str]:
    with model_manager.lock:
        result = run_full_analysis(
            model=model_manager.model,
            device=model_manager.device,
            pil_image=pil_img,
            mc_passes=mc_passes,
        )
    return result, str(model_manager.device)


_analysis_runner: Callable[[Image.Image, int], Tuple[Dict[str, Any], str]] = _default_analysis_runner


def set_analysis_runner(runner: Callable[[Image.Image, int], Tuple[Dict[str, Any], str]]) -> None:
    global _analysis_runner
    _analysis_runner = runner


@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze_mri(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    x_session_id: Optional[str] = Header(default=None),
) -> AnalysisResult:
    cfg = get_settings()
    sid = (session_id or x_session_id or "default-session").strip()[:128]

    if not model_manager.loaded and cfg.checkpoint_path.exists():
        with model_manager.lock:
            if not model_manager.loaded:
                model_manager.load(cfg.checkpoint_path, cfg.DEVICE)

    if not model_manager.loaded or model_manager.model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_checkpoint_unavailable",
                "message": model_manager.load_error or "Model checkpoint glioma_best.pt is not loaded.",
                "checkpoint_path": str(cfg.checkpoint_path),
                "instructions": COLAB_EXPORT_INSTRUCTIONS,
            },
        )

    filename = file.filename or "uploaded_mri.png"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    content_type = (file.content_type or "").lower()
    if ext not in ALLOWED_EXTENSIONS and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a JPG, JPEG, or PNG brain MRI image.",
        )

    raw_bytes = await file.read()
    max_bytes = cfg.MAX_UPLOAD_MB * 1024 * 1024
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {cfg.MAX_UPLOAD_MB} MB.",
        )

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
        if pil_img.format and pil_img.format.upper() not in {"JPEG", "JPG", "PNG"}:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported decoded image format '{pil_img.format}'. Only JPG, JPEG, and PNG are supported.",
            )
    except HTTPException:
        raise
    except (UnidentifiedImageError, Exception) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}") from exc

    t0 = time.perf_counter()
    result, device_used = _analysis_runner(pil_img, cfg.MC_DROPOUT_PASSES)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    analysis_id = uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    record = {
        "analysis_id": analysis_id,
        "session_id": sid,
        "filename": filename,
        "created_at": created_at,
        "device_used": device_used,
        "inference_time_ms": elapsed_ms,
        **result,
        "disclaimer": MEDICAL_DISCLAIMER,
    }
    record["suggested_questions"] = build_suggested_questions(record)

    history_store.add(sid, record)
    return AnalysisResult(**record)


@app.post("/api/chat", response_model=ChatResponse)
def chat_with_assistant(payload: ChatRequest) -> ChatResponse:
    cfg = get_settings()

    analysis = None
    if payload.analysis_id:
        analysis = history_store.get(payload.session_id, payload.analysis_id)
        if analysis is None:
            raise HTTPException(
                status_code=404,
                detail="Referenced analysis_id was not found in this session. Please select a valid analysis or upload an MRI.",
            )

    turns = [{"role": t.role, "content": t.content} for t in payload.history]
    try:
        reply, topics, suggestions, model_used = generate_chat_reply(
            settings=cfg,
            user_message=payload.message,
            analysis=analysis,
            history=turns,
        )
    except ChatbotUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChatResponse(
        reply=reply,
        analysis_id=payload.analysis_id,
        retrieved_topics=topics,
        suggested_questions=suggestions,
        model_used=model_used,
    )


@app.get("/api/history", response_model=HistoryResponse)
def list_history(
    session_id: str = Query(..., min_length=1, max_length=128),
) -> HistoryResponse:
    records = history_store.list_items(session_id)
    items = [
        HistoryItem(
            analysis_id=r["analysis_id"],
            filename=r["filename"],
            created_at=r["created_at"],
            predicted_class=r["predicted_class"],
            predicted_label=r["predicted_label"],
            verdict=r["verdict"],
            confidence=r["confidence"],
            glioma_probability=r["glioma_probability"],
            glioma_not_excluded=r["glioma_not_excluded"],
            trust_status=r["trust"]["status"],
            trust_color=r["trust"]["color"],
            thumbnail=r["images"]["thumbnail"],
        )
        for r in records
    ]
    return HistoryResponse(session_id=session_id, items=items)


@app.get("/api/history/{analysis_id}", response_model=AnalysisResult)
def get_history_item(
    analysis_id: str,
    session_id: str = Query(..., min_length=1, max_length=128),
) -> AnalysisResult:
    record = history_store.get(session_id, analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis record not found for this session.")
    return AnalysisResult(**record)


@app.delete("/api/history/{analysis_id}")
def delete_history_item(
    analysis_id: str,
    session_id: str = Query(..., min_length=1, max_length=128),
):
    deleted = history_store.delete(session_id, analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis record not found for this session.")
    return {"deleted": True, "analysis_id": analysis_id}


@app.get("/api/report/{analysis_id}")
def download_pdf_report(
    analysis_id: str,
    session_id: str = Query(..., min_length=1, max_length=128),
):
    record = history_store.get(session_id, analysis_id)
    if not record:
        raise HTTPException(
            status_code=404,
            detail="Analysis not found in current session. Re-run analysis to export PDF.",
        )

    pdf_bytes = generate_pdf_report(record)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in record["filename"].rsplit(".", 1)[0])
    filename = f"GliomaScope_Report_{safe_name}_{analysis_id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"


def mount_frontend_spa(target_app: FastAPI) -> None:
    logger.info("Mounting frontend SPA from %s (exists=%s)", FRONTEND_DIST, FRONTEND_DIST.is_dir())
    if not FRONTEND_DIST.is_dir():
        return
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        target_app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @target_app.get("/", include_in_schema=False)
    @target_app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str = ""):
        if full_path.startswith(("api/", "gradio/")) or full_path in {"api", "gradio"}:
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and FRONTEND_DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


if os.getenv("DEFER_FRONTEND_MOUNT") != "1":
    mount_frontend_spa(app)

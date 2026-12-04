"""Hugging Face Spaces (Gradio SDK + ZeroGPU) entrypoint serving React + FastAPI."""

import os
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

# Keep CUDA uninitialized in the main process (required by ZeroGPU) and defer SPA catch-all
os.environ.setdefault("DEVICE", "cpu")
os.environ.setdefault("DEFER_FRONTEND_MOUNT", "1")
os.environ.setdefault("MODEL_CHECKPOINT_PATH", "/tmp/glioma_best.pt")

# IMPORTANT: `spaces` MUST be imported before `gradio`, `torch`, or any model modules
import spaces  # noqa: E402
import gradio as gr  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from PIL import Image  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, mount_frontend_spa, set_analysis_runner  # noqa: E402
from app.ml.model import model_manager  # noqa: E402
from app.ml.trust import run_full_analysis  # noqa: E402


def _run_analysis_impl(pil_img: Image.Image, mc_passes: int):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = model_manager.model
    if net is None:
        raise RuntimeError("GliomaNet model is not loaded.")
    net.to(dev)
    try:
        result = run_full_analysis(
            model=net,
            device=dev,
            pil_image=pil_img,
            mc_passes=mc_passes,
        )
        return result, f"zerogpu ({dev.type})"
    finally:
        net.to("cpu")


@spaces.GPU(duration=60)
def zerogpu_run_analysis(pil_img: Image.Image, mc_passes: int):
    return _run_analysis_impl(pil_img, mc_passes)


set_analysis_runner(zerogpu_run_analysis)


@spaces.GPU(duration=60)
def _gradio_quick_analyze(image: Image.Image) -> str:
    if image is None:
        return "Please upload a brain MRI image (or open the full React UI at `/` )."
    res, _ = _run_analysis_impl(image, 30)
    return (
        f"Verdict: {res['verdict']}\n"
        f"Predicted: {res['predicted_label']} ({res['confidence']*100:.1f}%)\n"
        f"Trust Triage: {res['trust']['status']}"
    )


with gr.Blocks(title="GliomaScope AI") as demo:
    gr.Markdown(
        "# GliomaScope AI\n"
        "Open the full clinical React dashboard at `/` (this `/gradio` route powers ZeroGPU SDK compatibility)."
    )
    inp = gr.Image(type="pil", label="Brain MRI")
    out = gr.Textbox(label="Quick Summary")
    gr.Button("Analyze").click(_gradio_quick_analyze, inputs=inp, outputs=out)

app = gr.mount_gradio_app(app, demo, path="/gradio")
mount_frontend_spa(app)

# Ensure any startup/lifespan exception prints a full traceback to Container logs
_inner_lifespan = app.router.lifespan_context


@asynccontextmanager
async def _logging_lifespan(target_app):
    try:
        print("HF Space lifespan starting...", flush=True)
        async with _inner_lifespan(target_app):
            print("HF Space lifespan ready; binding HTTP server.", flush=True)
            yield
    except Exception:
        print("FATAL ERROR DURING HF SPACE LIFESPAN:", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise


app.router.lifespan_context = _logging_lifespan

if __name__ == "__main__":
    port = int(os.getenv("HF_FORCE_PORT", "7860"))
    print(
        f"Binding uvicorn on 0.0.0.0:{port} "
        f"(env PORT={os.getenv('PORT')}, GRADIO_SERVER_PORT={os.getenv('GRADIO_SERVER_PORT')})",
        flush=True,
    )
    try:
        uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise

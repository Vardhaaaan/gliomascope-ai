"""
Deploy GliomaScope AI to a free Hugging Face Docker Space in one command.

Usage:
  .venv/bin/pip install huggingface_hub
  .venv/bin/python scripts/deploy_hf_space.py --space-name gliomascope-ai
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DEFAULT_WEIGHTS = BACKEND_DIR / "weights" / "glioma_best.pt"

SPACE_README_TEMPLATE = """---
title: GliomaScope AI
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# GliomaScope AI

Interpretable Brain MRI Detection, Classification & Educational Medical Assistant.
Research & educational prototype only — not a medical diagnosis.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy GliomaScope AI to Hugging Face Spaces")
    parser.add_argument("--space-name", default="gliomascope-ai", help="Space repo name")
    parser.add_argument("--weights-repo", default="gliomascope-weights", help="HF Model repo for glioma_best.pt")
    parser.add_argument("--private", action="store_true", help="Create private Space and weights repo")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN", ""), help="Hugging Face write token")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is not installed. Run: .venv/bin/pip install huggingface_hub"
        ) from exc

    token = args.token.strip() or None
    api = HfApi(token=token)
    who = api.whoami()
    username = who["name"]

    space_id = f"{username}/{args.space_name}"
    weights_id = f"{username}/{args.weights_repo}"

    if not DEFAULT_WEIGHTS.exists():
        raise SystemExit(f"Trained weights not found at {DEFAULT_WEIGHTS}")

    print(f"1/4 Creating/updating weights model repo: {weights_id}")
    api.create_repo(repo_id=weights_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(DEFAULT_WEIGHTS),
        path_in_repo="glioma_best.pt",
        repo_id=weights_id,
        repo_type="model",
    )

    print(f"2/4 Creating/updating Docker Space: {space_id}")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="docker",
        space_hardware="cpu-basic",
        private=args.private,
        exist_ok=True,
    )
    api.request_space_hardware(repo_id=space_id, hardware="cpu-basic")

    env_vals = dotenv_values(BACKEND_DIR / ".env") if (BACKEND_DIR / ".env").exists() else {}
    gemini_key = (env_vals.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    gemini_model = (env_vals.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()

    print("3/4 Configuring Space variables & secrets")
    api.add_space_variable(repo_id=space_id, key="HF_MODEL_REPO", value=weights_id)
    api.add_space_variable(repo_id=space_id, key="HF_MODEL_FILENAME", value="glioma_best.pt")
    api.add_space_variable(repo_id=space_id, key="GEMINI_MODEL", value=gemini_model)
    if args.private and token:
        api.add_space_secret(repo_id=space_id, key="HF_TOKEN", value=token)
    if gemini_key:
        api.add_space_secret(repo_id=space_id, key="GEMINI_API_KEY", value=gemini_key)
    else:
        print("Warning: GEMINI_API_KEY not found in backend/.env; add it in Space Settings -> Secrets.")

    print("4/4 Packaging and uploading Space files")
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        (stage / "README.md").write_text(SPACE_README_TEMPLATE, encoding="utf-8")
        shutil.copy2(ROOT_DIR / "Dockerfile", stage / "Dockerfile")
        shutil.copy2(ROOT_DIR / ".dockerignore", stage / ".dockerignore")
        shutil.copytree(
            BACKEND_DIR,
            stage / "backend",
            ignore=shutil.ignore_patterns(".venv", ".env", "__pycache__", ".pytest_cache", "*.pt", "*.pth"),
        )
        shutil.copytree(
            ROOT_DIR / "frontend",
            stage / "frontend",
            ignore=shutil.ignore_patterns("node_modules", "dist", ".env", "*.tsbuildinfo"),
        )
        api.upload_folder(
            folder_path=str(stage),
            repo_id=space_id,
            repo_type="space",
            commit_message="Deploy GliomaScope AI to Hugging Face Spaces",
        )

    print(f"\nDeployed! Open your Space build at: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()

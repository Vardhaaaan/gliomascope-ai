# GliomaScope AI — Interpretable Brain MRI Detection, Classification & Educational Medical Assistant

> **"Understand Brain MRI Through Explainable Artificial Intelligence."**

GliomaScope AI is a full-stack explainable AI web application built directly around the research pipeline in `GliomaScope_v2_Improved.ipynb`. It preserves the exact trained ResNet-50 architecture, `CropBrain` preprocessing, 4-view Test-Time Augmentation (TTA), 30-pass Monte Carlo Dropout uncertainty estimation, Grad-CAM++, Occlusion Sensitivity, Explanation Agreement Score (EAS), Faithfulness Gain (FG), suspicious-region localization, Trust Triage rules, and the Glioma-sensitive (`>= 0.25`) safety escalation rule—and pairs them with a RAG-grounded Gemini educational assistant and downloadable PDF reports.

> **Medical Disclaimer:** GliomaScope AI is an experimental AI research and educational tool. Its predictions and visual explanations are **not a medical diagnosis**. Results must not be used independently to make medical decisions. Please consult a qualified radiologist or healthcare professional.

---

## Project Architecture

```text
Glioscope/
├── backend/
│   ├── app/
│   │   ├── config.py                # Environment settings (checkpoint path, Gemini key, CORS)
│   │   ├── main.py                  # FastAPI REST endpoints & startup model loading
│   │   ├── schemas.py               # Pydantic request/response models
│   │   ├── ml/
│   │   │   ├── preprocessing.py     # CropBrain(thr=15, margin=8), 224x224 eval_tf, CLASSES, GLIOMA_THR=0.25
│   │   │   ├── model.py             # GliomaNet (ResNet-50 features + pool + Dropout head) & singleton loader
│   │   │   ├── inference.py         # 4-view TTA + T=30 Monte Carlo Dropout + Normalized Entropy
│   │   │   ├── explainability.py    # Grad-CAM++, Occlusion Sensitivity, EAS, Faithfulness Gain, Localise
│   │   │   └── trust.py             # Trust Triage rules, Glioma-Not-Excluded escalation, image rendering
│   │   └── services/
│   │       ├── knowledge_base.py    # Curated neuro-oncology & XAI knowledge base + TF-IDF retriever (RAG)
│   │       ├── chatbot.py           # Gemini API integration with strict per-analysis context isolation
│   │       ├── history.py           # Ephemeral session-scoped history store (no permanent image disk storage)
│   │       └── report.py            # ReportLab PDF report generator
│   ├── tests/
│   │   └── test_pipeline.py         # Unit & FastAPI integration tests
│   ├── weights/                     # Place exported glioma_best.pt here
│   ├── requirements.txt
│   ├── .env.example
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── api/client.ts            # Typed REST client & ephemeral session ID
│   │   ├── types/analysis.ts        # TypeScript contracts
│   │   └── components/              # 8-module clinical AI UI (Overview, Upload, Results, XAI, Trust, Assistant, History, About)
│   ├── package.json
│   ├── .env.example
│   ├── nginx.conf
│   └── Dockerfile
├── docker-compose.yml
├── render.yaml
└── README.md
```

---

## Step 1: Export & Place `glioma_best.pt` from Google Colab

In `GliomaScope_v2_Improved.ipynb`, Step 5 saves the best validation weights to `glioma_best.pt`. **Do not retrain during deployment.** Export your already-trained weights from Colab:

```python
# Option A: Download directly from Colab runtime
from google.colab import files
files.download("glioma_best.pt")

# Option B: Save to Google Drive (from Cell 26 of the notebook)
from google.colab import drive
drive.mount("/content/drive")
torch.save(model.state_dict(), "/content/drive/MyDrive/glioma_best.pt")
```

Place the downloaded `glioma_best.pt` file at:

```text
backend/weights/glioma_best.pt
```

*(Alternatively, set `MODEL_CHECKPOINT_PATH` in `backend/.env` to point to its path.)*

---

## Step 2: Configure Environment Variables

### Backend (`backend/.env`)

```bash
cp backend/.env.example backend/.env
```

Edit `backend/.env`:

```env
MODEL_CHECKPOINT_PATH=weights/glioma_best.pt
DEVICE=auto
MC_DROPOUT_PASSES=30
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
MAX_UPLOAD_MB=15
```

- `GEMINI_API_KEY` stays strictly on the backend and is never exposed in frontend code.
- If `glioma_best.pt` is missing, `/api/health` reports `model_loaded: false` and `/api/analyze` returns a clear `503` error with export instructions rather than returning simulated predictions.

### Frontend (`frontend/.env`, optional for dev)

In local dev, Vite proxies `/api` to `http://localhost:8000` automatically. For separate hosting (e.g. Render static site pointing to backend URL), set:

```env
VITE_API_BASE_URL=https://your-backend-url.onrender.com
```

---

## Step 3: Run Locally

### 1. Start the FastAPI Backend

```bash
cd backend
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Verify backend health at `http://localhost:8000/api/health` and OpenAPI docs at `http://localhost:8000/docs`.

### 2. Start the React Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Step 4: Run Tests & Verification

```bash
# Backend unit & API integration tests
cd backend
.venv/bin/pytest -v

# Frontend TypeScript check & production build
cd frontend
npm run build
```

---

## Step 5: Deployment Options

### Option A: Hugging Face Spaces (Free 16 GB RAM Docker Space)

Hugging Face Spaces `cpu-basic` runs a single combined container (React frontend + FastAPI + PyTorch on port `7860`) using the root `Dockerfile`:

1. Create a **Write** access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Run the automated deployment script from `backend/`:
   ```bash
   cd backend
   .venv/bin/pip install huggingface_hub
   HF_TOKEN=hf_your_token_here .venv/bin/python scripts/deploy_hf_space.py --space-name gliomascope-ai
   ```
   This uploads `glioma_best.pt` to `<your-hf-user>/gliomascope-weights`, creates the Docker Space `<your-hf-user>/gliomascope-ai`, sets `HF_MODEL_REPO` and `GEMINI_API_KEY` automatically, and triggers the Space build.

### Option B: Docker Compose

Ensure `backend/weights/glioma_best.pt` and `backend/.env` exist, then run:

```bash
docker compose up --build
```

- Frontend: `http://localhost:8080`
- Backend API: `http://localhost:8000`

### Option C: Render / Railway

1. **Backend Service** (`backend/`):
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - Choose an instance with sufficient RAM for PyTorch + ResNet-50 inference (at least **2 GB RAM** recommended).
   - Mount/provide `glioma_best.pt` at `weights/glioma_best.pt` (via persistent disk or private artifact download in build/release) and set `GEMINI_API_KEY` and `CORS_ORIGINS`.
2. **Frontend Static Site** (`frontend/`):
   - Build command: `npm ci && npm run build`
   - Publish directory: `dist`
   - Environment variable: `VITE_API_BASE_URL=https://<your-backend-domain>`

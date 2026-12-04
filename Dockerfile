# Single-container production Dockerfile for Hugging Face Spaces (Docker SDK, port 7860)
# Stage 1: Build React + Vite frontend
FROM node:22-alpine AS frontend-build
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

# Stage 2: FastAPI + PyTorch backend serving API + built frontend
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend/app /app/backend/app
COPY --from=frontend-build /build/frontend/dist /app/frontend/dist

RUN mkdir -p /app/backend/weights && chown -R user:user /app

USER user
WORKDIR /app/backend

ENV PYTHONUNBUFFERED=1 \
    PORT=7860 \
    MODEL_CHECKPOINT_PATH=/app/backend/weights/glioma_best.pt \
    DEVICE=cpu \
    CORS_ORIGINS=*

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

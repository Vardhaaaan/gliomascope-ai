"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(BASE_DIR / ".env"), str(BASE_DIR.parent / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "GliomaScope AI"
    APP_VERSION: str = "2.0.0"

    MODEL_CHECKPOINT_PATH: str = "weights/glioma_best.pt"
    MODEL_DOWNLOAD_URL: str = ""
    HF_MODEL_REPO: str = ""
    HF_MODEL_FILENAME: str = "glioma_best.pt"
    HF_TOKEN: str = ""
    DEVICE: str = "auto"
    MC_DROPOUT_PASSES: int = 30

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    MAX_UPLOAD_MB: int = 15
    SESSION_HISTORY_LIMIT: int = 25

    @property
    def checkpoint_path(self) -> Path:
        p = Path(self.MODEL_CHECKPOINT_PATH)
        if not p.is_absolute():
            p = BASE_DIR / p
        return p

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

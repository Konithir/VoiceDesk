from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VOICEDESK_",
        extra="ignore",
    )

    mode: Literal["demo", "local-ai"] = "demo"
    database_url: str = "sqlite+aiosqlite:///./data/voicedesk.db"
    upload_dir: Path = Path("./data/uploads")
    whisper_model: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "auto"
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    emotion_model: str = "superb/wav2vec2-base-superb-er"
    huggingface_token: str | None = None
    max_upload_mb: int = Field(default=250, ge=1, le=2_000)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

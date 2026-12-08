"""Configuration settings for the Automated Annotation System."""

from enum import IntEnum
from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class OutputHeight(IntEnum):
    HD = 720
    FULL_HD = 1080


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    sarvam_api_key: str = Field(default="", description="Optional Sarvam AI API key for Saaras v4")

    nvidia_api_key: SecretStr = Field(default=SecretStr(""), description="Optional NVIDIA fallback API key")

    @property
    def has_generation_provider(self) -> bool:
        return bool(self.gemini_api_key.strip() or self.nvidia_api_key.get_secret_value().strip())

    # Model IDs
    gemini_pro_model: str = Field(default="gemini-3.8-flash")
    gemini_flash_model: str = Field(default="gemini-3.5-flash-lite")
    whisper_mlx_model: str = Field(default="mlx-community/whisper-large-v3-turbo")

    # Pipeline toggles
    enable_local_mlx_whisper: bool = Field(default=True)
    enable_web_grounding: bool = Field(default=True)
    enable_pen_cursor: bool = Field(default=True)
    enable_proactive_diagrams: bool = Field(default=True)

    # Quality & Verification Thresholds
    min_checker_score: float = Field(default=0.95, ge=0.5, le=1.0)
    max_checker_retries: int = Field(default=3, ge=1, le=5)
    max_sync_drift_ms: float = Field(default=150.0, ge=20.0, le=1000.0)

    # Rendering settings
    output_fps: int = Field(default=30, ge=15, le=60)
    output_height: OutputHeight = OutputHeight.HD
    use_videotoolbox: bool = Field(default=True)
    runs_dir: Path = Field(default=Path("runs"))


def get_settings(**overrides) -> Settings:
    """Load settings from .env/environment with optional runtime overrides."""
    clean_overrides = {k: v for k, v in overrides.items() if v is not None and v != ""}
    return Settings(**clean_overrides)

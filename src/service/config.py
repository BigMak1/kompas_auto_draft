"""Конфигурация HTTP-сервиса инференса 3D-моделей из переменных окружения."""

import os
from pathlib import Path
from typing import Literal

from pydantic import Field

from src.core.config import AgentSettings, CadSettings, StrictSettings
from src.core.utils import ROOT


def _env_str(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped or default


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    return int(raw) if raw is not None else default


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name)
    return float(raw) if raw is not None else default


def _env_users() -> dict[str, str]:
    users: dict[str, str] = {}
    raw_list = _env_str("KOMPAS_AUTH_USERS")
    if raw_list:
        for pair in raw_list.split(","):
            if ":" not in pair:
                continue
            username, password = pair.split(":", 1)
            username = username.strip()
            password = password.strip()
            if username and password:
                users[username] = password
    single_user = _env_str("KOMPAS_AUTH_USER")
    single_password = _env_str("KOMPAS_AUTH_PASSWORD")
    if single_user and single_password:
        users[single_user] = single_password
    return users


class ServiceSettings(StrictSettings):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    vlm_mode: Literal["auto", "openai", "replay"] = "auto"
    vlm_base_url: str = "https://api.openai.com/v1"
    vlm_model: str = "gpt-6.1-sol"
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    image_detail: Literal["low", "high", "auto"] = "high"
    api_key: str | None = None
    auth_users: dict[str, str] = Field(default_factory=dict)
    session_secret: str | None = None
    session_ttl_seconds: int = Field(default=7 * 24 * 3600, ge=60)
    daily_openai_limit: int = Field(default=20, ge=0)
    max_concurrent_vlm: int = Field(default=4, ge=1, le=64)
    max_concurrent_cad: int = Field(default=4, ge=1, le=64)
    max_queue_size: int = Field(default=32, ge=1, le=1000)
    min_image_side_px: int = Field(default=256, ge=16, le=4096)
    max_image_side_px: int = Field(default=4096, ge=256, le=8192)
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    max_image_pixels: int = Field(default=40_000_000, ge=1024)
    route_timeout_seconds: float = Field(default=900.0, gt=0)
    max_output_tokens: int = Field(default=16384, gt=0)
    reading_max_output_tokens: int = Field(default=8192, gt=0)
    cad_timeout_seconds: float = Field(default=60.0, gt=0)
    stl_tolerance_mm: float = Field(default=0.01, gt=0)
    stl_angle_rad: float = Field(default=0.05, gt=0)
    replay_delay_seconds: float = Field(default=0.0, ge=0.0)
    storage_dir: Path = ROOT / "logs/service_jobs"

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        base_url = (
            _env_str("KOMPAS_VLM_BASE_URL") or _env_str("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        )
        storage = _env_str("KOMPAS_STORAGE_DIR")
        return cls(
            host=_env_str("KOMPAS_HOST", "127.0.0.1") or "127.0.0.1",
            port=_env_int("KOMPAS_PORT", 8000),
            vlm_mode=_env_str("KOMPAS_VLM_MODE", "auto"),  # type: ignore[arg-type]
            vlm_base_url=base_url,
            vlm_model=_env_str("KOMPAS_VLM_MODEL", "gpt-6.1-sol") or "gpt-6.1-sol",
            reasoning_effort=_env_str("KOMPAS_REASONING_EFFORT", "medium"),  # type: ignore[arg-type]
            image_detail=_env_str("KOMPAS_IMAGE_DETAIL", "high"),  # type: ignore[arg-type]
            api_key=_env_str("KOMPAS_SERVICE_API_KEY"),
            auth_users=_env_users(),
            session_secret=_env_str("KOMPAS_SESSION_SECRET"),
            session_ttl_seconds=_env_int("KOMPAS_SESSION_TTL_SECONDS", 7 * 24 * 3600),
            daily_openai_limit=_env_int("KOMPAS_DAILY_OPENAI_LIMIT", 20),
            max_concurrent_vlm=_env_int("KOMPAS_MAX_CONCURRENT_VLM", 4),
            max_concurrent_cad=_env_int("KOMPAS_MAX_CONCURRENT_CAD", 4),
            max_queue_size=_env_int("KOMPAS_MAX_QUEUE_SIZE", 32),
            min_image_side_px=_env_int("KOMPAS_MIN_IMAGE_SIDE_PX", 256),
            max_image_side_px=_env_int("KOMPAS_MAX_IMAGE_SIDE_PX", 4096),
            max_upload_bytes=_env_int("KOMPAS_MAX_UPLOAD_BYTES", 20 * 1024 * 1024),
            max_image_pixels=_env_int("KOMPAS_MAX_IMAGE_PIXELS", 40_000_000),
            route_timeout_seconds=_env_float("KOMPAS_ROUTE_TIMEOUT_SECONDS", 900.0),
            max_output_tokens=_env_int("KOMPAS_MAX_OUTPUT_TOKENS", 16384),
            reading_max_output_tokens=_env_int("KOMPAS_READING_MAX_OUTPUT_TOKENS", 8192),
            cad_timeout_seconds=_env_float("KOMPAS_CAD_TIMEOUT_SECONDS", 60.0),
            replay_delay_seconds=_env_float("KOMPAS_REPLAY_DELAY_SECONDS", 0.0),
            storage_dir=Path(storage) if storage else ROOT / "logs/service_jobs",
        )

    def resolved_vlm_mode(self) -> Literal["openai", "replay"]:
        if self.vlm_mode == "auto":
            return "openai" if bool(os.environ.get("OPENAI_API_KEY", "").strip()) else "replay"
        return self.vlm_mode

    def agent_settings(self) -> AgentSettings:
        return AgentSettings(
            model=self.vlm_model,
            reasoning_effort=self.reasoning_effort,
            timeout_seconds=self.route_timeout_seconds,
            max_output_tokens=self.max_output_tokens,
            image_detail=self.image_detail,
            image_max_side=self.max_image_side_px,
        )

    def cad_settings(self) -> CadSettings:
        return CadSettings(
            stl_tolerance_mm=self.stl_tolerance_mm,
            stl_angle_rad=self.stl_angle_rad,
        )

"""Application configuration settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for the restoration server."""

    app_name: str = "CleanSlate Studio — AI Image Restoration"
    app_version: str = "1.0.0"

    # Server & static paths
    static_dir: Path = field(default_factory=lambda: BASE_DIR / "static")
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))

    # Upload validation limits
    max_upload_bytes: int = field(
        default_factory=lambda: _env_int("MAX_UPLOAD_MB", 25) * 1024 * 1024
    )
    max_image_dimension: int = field(
        default_factory=lambda: _env_int("MAX_IMAGE_DIMENSION", 8192)
    )
    max_image_pixels: int = field(
        default_factory=lambda: _env_int("MAX_IMAGE_PIXELS", 40_000_000)
    )
    allowed_mime_types: frozenset[str] = frozenset(
        {"image/png", "image/jpeg", "image/webp"}
    )
    allowed_pil_formats: frozenset[str] = frozenset({"PNG", "JPEG", "WEBP"})

    # Mask preprocessing defaults (cv2.dilate)
    default_dilation_px: int = field(
        default_factory=lambda: _env_int("DEFAULT_DILATION_PX", 7)
    )
    min_dilation_px: int = 0
    max_dilation_px: int = 30
    default_feather_px: int = field(
        default_factory=lambda: _env_int("DEFAULT_FEATHER_PX", 2)
    )
    max_feather_px: int = 12
    mask_threshold: int = 127

    # LaMa model configuration
    # Device: "auto" (CUDA -> MPS -> CPU), "cuda", "mps", or "cpu"
    device_preference: str = field(
        default_factory=lambda: os.getenv("LAMA_DEVICE", "auto").strip().lower()
    )
    preload_model: bool = field(
        default_factory=lambda: _env_bool("LAMA_PRELOAD", False)
    )
    local_model_path: str | None = field(
        default_factory=lambda: os.getenv("LAMA_MODEL") or None
    )

    # Smart ROI crop settings: keeps 1:1 original resolution while avoiding
    # unnecessary full-frame FFT convolutions on high-resolution photos.
    smart_crop_min_side: int = field(
        default_factory=lambda: _env_int("SMART_CROP_MIN_SIDE", 1280)
    )
    smart_crop_padding_px: int = field(
        default_factory=lambda: _env_int("SMART_CROP_PADDING_PX", 192)
    )
    smart_crop_min_box_px: int = field(
        default_factory=lambda: _env_int("SMART_CROP_MIN_BOX_PX", 512)
    )


settings = Settings()

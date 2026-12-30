"""Pydantic schemas for REST API status and metadata responses."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Lightweight health check payload."""

    status: Literal["ok"] = "ok"
    app: str
    version: str
    device: str
    model_loaded: bool


class ModelStatusResponse(BaseModel):
    """Detailed state of the LaMa inpainting model."""

    state: Literal["unloaded", "loading", "ready", "error"]
    device: str
    device_label: str
    model_source: str
    load_time_ms: float | None = None
    error: str | None = None


class ConfigResponse(BaseModel):
    """Public UI defaults exposed so frontend stays in sync with backend limits."""

    max_upload_mb: int = Field(ge=1)
    max_image_dimension: int = Field(ge=1)
    allowed_formats: list[str]
    default_dilation_px: int
    min_dilation_px: int
    max_dilation_px: int
    default_feather_px: int
    max_feather_px: int
    device: str
    device_label: str


class ErrorResponse(BaseModel):
    """Structured error body returned on 4xx/5xx responses."""

    detail: str

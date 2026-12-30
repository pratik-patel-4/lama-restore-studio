"""FastAPI server for CleanSlate Studio — AI Image Restoration & Object Removal."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.image_utils import (
    ImageValidationError,
    dilate_mask,
    encode_lossless_png,
    load_and_validate_image,
    load_binary_mask,
)
from app.inpainting import inpainting_engine
from app.schemas import ConfigResponse, HealthResponse, ModelStatusResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Optionally warm up the LaMa model in a background thread on startup."""
    if settings.preload_model:
        logger.info("LAMA_PRELOAD enabled; warming up LaMa model in background...")
        threading.Thread(
            target=_safe_preload,
            name="lama-preload",
            daemon=True,
        ).start()
    yield


def _safe_preload() -> None:
    try:
        inpainting_engine.ensure_loaded()
    except Exception:
        logger.exception("Background LaMa preload failed.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Local-first AI image restoration and unwanted object removal powered by "
        "LaMa (Large Mask Inpainting) and OpenCV mask dilation."
    ),
    lifespan=lifespan,
)

# Restrict CORS to local development origins by default.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        f"http://{settings.host}:{settings.port}",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=[
        "X-Image-Width",
        "X-Image-Height",
        "X-Processing-Ms",
        "X-Dilation-Px",
        "X-Feather-Px",
        "X-Mask-Coverage-Raw",
        "X-Mask-Coverage-Dilated",
        "X-Smart-Crop",
        "X-Device",
    ],
)


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """Liveness endpoint returning device info and model load state."""
    return HealthResponse(
        app=settings.app_name,
        version=settings.app_version,
        device=inpainting_engine.device,
        model_loaded=inpainting_engine.is_loaded,
    )


@app.get("/api/config", response_model=ConfigResponse, tags=["system"])
async def get_config() -> ConfigResponse:
    """Expose upload limits and preprocessing defaults to the UI."""
    return ConfigResponse(
        max_upload_mb=settings.max_upload_bytes // (1024 * 1024),
        max_image_dimension=settings.max_image_dimension,
        allowed_formats=sorted(settings.allowed_pil_formats),
        default_dilation_px=settings.default_dilation_px,
        min_dilation_px=settings.min_dilation_px,
        max_dilation_px=settings.max_dilation_px,
        default_feather_px=settings.default_feather_px,
        max_feather_px=settings.max_feather_px,
        device=inpainting_engine.device,
        device_label=inpainting_engine.device_label,
    )


@app.get("/api/model/status", response_model=ModelStatusResponse, tags=["model"])
async def get_model_status() -> ModelStatusResponse:
    """Return current LaMa model load status."""
    return ModelStatusResponse(**inpainting_engine.get_status())


@app.post("/api/model/preload", response_model=ModelStatusResponse, tags=["model"])
async def preload_model() -> ModelStatusResponse:
    """Trigger loading/downloading of big-lama.pt without running inference yet."""
    if not inpainting_engine.is_loaded and inpainting_engine.get_status()["state"] != "loading":
        threading.Thread(
            target=_safe_preload,
            name="lama-preload",
            daemon=True,
        ).start()
    return ModelStatusResponse(**inpainting_engine.get_status())


@app.post("/api/mask/preview-dilation", tags=["inpainting"])
async def preview_dilated_mask(
    mask: UploadFile = File(..., description="Binary PNG mask matching image resolution"),
    width: int = Form(..., ge=1, le=settings.max_image_dimension),
    height: int = Form(..., ge=1, le=settings.max_image_dimension),
    dilation_px: int = Form(
        settings.default_dilation_px,
        ge=settings.min_dilation_px,
        le=settings.max_dilation_px,
    ),
) -> Response:
    """Return the cv2.dilate-expanded mask as a transparent PNG overlay preview."""
    try:
        mask_bytes = await mask.read()
        binary = load_binary_mask(mask_bytes, target_width=width, target_height=height)
        dilated = dilate_mask(binary, dilation_px)
        png_bytes = encode_lossless_png(
            # Render the expanded mask ring in single-channel L PNG for fast previewing.
            rgb=dilated[:, :, None].repeat(3, axis=2),
            alpha=dilated,
        )
        return Response(content=png_bytes, media_type="image/png")
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/inpaint", tags=["inpainting"])
async def inpaint_image(
    image: UploadFile = File(..., description="Original image (PNG, JPG, or WEBP)"),
    mask: UploadFile = File(..., description="Binary brush mask (white = remove, black = keep)"),
    dilation_px: int = Form(
        settings.default_dilation_px,
        ge=settings.min_dilation_px,
        le=settings.max_dilation_px,
        description="OpenCV elliptical mask dilation radius in pixels (0–30)",
    ),
    feather_px: int = Form(
        settings.default_feather_px,
        ge=0,
        le=settings.max_feather_px,
        description="Inward Gaussian feather width for seamless blending (0–12)",
    ),
    smart_crop: bool = Form(
        True,
        description="Crop a padded 1:1 context window around masks on large images",
    ),
) -> Response:
    """Restore an image by removing masked objects using OpenCV dilation + LaMa.

    Returns the full-resolution restored image in lossless PNG format, with
    diagnostic metrics attached in response headers.
    """
    try:
        image_bytes = await image.read()
        mask_bytes = await mask.read()

        loaded_img = load_and_validate_image(image_bytes, label="image")
        binary_mask = load_binary_mask(
            mask_bytes,
            target_width=loaded_img.width,
            target_height=loaded_img.height,
        )

        # Execute heavy OpenCV + PyTorch inference in FastAPI's threadpool.
        result = await run_in_threadpool(
            inpainting_engine.inpaint,
            original_rgb=loaded_img.rgb,
            raw_binary_mask=binary_mask,
            dilation_px=dilation_px,
            feather_px=feather_px,
            smart_crop=smart_crop,
        )

        png_bytes = encode_lossless_png(
            rgb=result.rgb,
            alpha=loaded_img.alpha,
            icc_profile=loaded_img.icc_profile,
        )

        headers = {
            "Content-Disposition": 'inline; filename="restored.png"',
            "Cache-Control": "no-store",
            "X-Image-Width": str(result.width),
            "X-Image-Height": str(result.height),
            "X-Processing-Ms": str(result.processing_ms),
            "X-Dilation-Px": str(result.dilation_px),
            "X-Feather-Px": str(result.feather_px),
            "X-Mask-Coverage-Raw": str(result.mask_stats_raw["coverage_pct"]),
            "X-Mask-Coverage-Dilated": str(result.mask_stats_dilated["coverage_pct"]),
            "X-Smart-Crop": "true" if result.used_smart_crop else "false",
            "X-Device": inpainting_engine.device,
        }
        return Response(content=png_bytes, media_type="image/png", headers=headers)

    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled error during /api/inpaint")
        return JSONResponse(
            status_code=500,
            content={"detail": f"Inpainting failed: {exc}"},
        )


# Serve static frontend assets (CSS, JS) and SPA root.
if settings.static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the interactive CleanSlate Studio web interface."""
    index_path = settings.static_dir / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)

"""Thread-safe LaMa (Large Mask Inpainting) engine using simple-lama-inpainting."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.image_utils import (
    composite_inpainted,
    compute_mask_stats,
    dilate_mask,
)

logger = logging.getLogger(__name__)


def resolve_device(preference: str = "auto") -> tuple[torch.device, str]:
    """Select the best available PyTorch compute device."""
    pref = preference.lower().strip()

    if pref == "cuda":
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return torch.device("cuda"), f"CUDA GPU ({name})"
        logger.warning("LAMA_DEVICE=cuda requested, but CUDA is unavailable. Falling back to CPU.")

    if pref == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), "Apple Silicon (MPS)"
        logger.warning("LAMA_DEVICE=mps requested, but MPS is unavailable. Falling back to CPU.")

    if pref == "auto":
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return torch.device("cuda"), f"CUDA GPU ({name})"
        # Note: LaMa uses FFT convolutions; PyTorch MPS can fall back on some ops,
        # so we only enable MPS automatically if the user sets PYTORCH_ENABLE_MPS_FALLBACK
        # or explicitly requests LAMA_DEVICE=mps.
        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
        ):
            return torch.device("mps"), "Apple Silicon (MPS)"

    return torch.device("cpu"), "CPU"


@dataclass(frozen=True)
class InpaintResult:
    """Result returned by the LaMa inpainting pipeline."""

    rgb: np.ndarray
    width: int
    height: int
    dilation_px: int
    feather_px: int
    processing_ms: float
    used_smart_crop: bool
    crop_region: list[int] | None  # [x0, y0, x1, y1] or None for full frame
    mask_stats_raw: dict[str, int | float | list[int] | None]
    mask_stats_dilated: dict[str, int | float | list[int] | None]


class LamaInpaintingEngine:
    """Singleton wrapper around SimpleLama with safe lazy loading and mod-8 crop fix."""

    def __init__(self) -> None:
        self._device, self._device_label = resolve_device(settings.device_preference)
        self._model = None
        self._state: str = "unloaded"  # unloaded | loading | ready | error
        self._error: str | None = None
        self._load_time_ms: float | None = None
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        return str(self._device)

    @property
    def device_label(self) -> str:
        return self._device_label

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._state == "ready"

    def get_status(self) -> dict[str, object]:
        source = (
            f"local:{settings.local_model_path}"
            if settings.local_model_path
            else "simple-lama-inpainting (big-lama.pt)"
        )
        return {
            "state": self._state,
            "device": str(self._device),
            "device_label": self._device_label,
            "model_source": source,
            "load_time_ms": self._load_time_ms,
            "error": self._error,
        }

    def ensure_loaded(self) -> None:
        """Load SimpleLama once (downloads big-lama.pt ~200 MB on first run)."""
        if self._model is not None and self._state == "ready":
            return

        with self._lock:
            if self._model is not None and self._state == "ready":
                return

            self._state = "loading"
            self._error = None
            start = time.perf_counter()
            logger.info("Loading LaMa model on %s...", self._device_label)

            try:
                # Import lazily so server startup and non-inference tests remain fast.
                from simple_lama_inpainting import SimpleLama

                self._model = SimpleLama(device=self._device)
                self._load_time_ms = round((time.perf_counter() - start) * 1000.0, 1)
                self._state = "ready"
                logger.info("LaMa model ready in %.1f ms on %s.", self._load_time_ms, self._device_label)
            except Exception as exc:
                self._state = "error"
                self._error = str(exc)
                logger.exception("Failed to load LaMa model")
                raise

    def _run_model(self, rgb: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """Invoke SimpleLama on an RGB + binary mask pair and crop mod-8 padding."""
        orig_h, orig_w = rgb.shape[:2]
        pil_img = Image.fromarray(rgb, mode="RGB")
        pil_mask = Image.fromarray(binary_mask, mode="L")

        with self._lock:
            assert self._model is not None
            try:
                result_pil = self._model(pil_img, pil_mask)
            except RuntimeError as exc:
                # Transparent CPU fallback if an accelerator op fails (e.g., MPS/CUDA OOM).
                if self._device.type != "cpu":
                    logger.warning(
                        "LaMa inference failed on %s (%s). Retrying on CPU.",
                        self._device_label,
                        exc,
                    )
                    from simple_lama_inpainting import SimpleLama

                    self._device = torch.device("cpu")
                    self._device_label = "CPU (fallback)"
                    self._model = SimpleLama(device=self._device)
                    result_pil = self._model(pil_img, pil_mask)
                else:
                    raise

        # simple-lama-inpainting pads images upward to multiples of 8 without
        # cropping the output back; always crop to the exact original dimensions.
        if result_pil.size != (orig_w, orig_h):
            result_pil = result_pil.crop((0, 0, orig_w, orig_h))

        return np.asarray(result_pil.convert("RGB"), dtype=np.uint8)

    @staticmethod
    def _compute_smart_crop_box(
        width: int,
        height: int,
        bbox: list[int],
        padding: int,
        min_box: int,
    ) -> tuple[int, int, int, int]:
        """Compute a context-rich crop box around the masked area at 1:1 resolution."""
        x0, y0, x1, y1 = bbox
        cx0 = max(0, x0 - padding)
        cy0 = max(0, y0 - padding)
        cx1 = min(width, x1 + padding)
        cy1 = min(height, y1 + padding)

        # Ensure sufficient surrounding context for LaMa's Fourier convolutions.
        bw = cx1 - cx0
        bh = cy1 - cy0
        if bw < min_box and width >= min_box:
            extra = min_box - bw
            shift_l = extra // 2
            shift_r = extra - shift_l
            cx0 = max(0, cx0 - shift_l)
            cx1 = min(width, cx1 + shift_r)
            if cx1 - cx0 < min_box:
                if cx0 == 0:
                    cx1 = min(width, min_box)
                else:
                    cx0 = max(0, width - min_box)

        if bh < min_box and height >= min_box:
            extra = min_box - bh
            shift_t = extra // 2
            shift_b = extra - shift_t
            cy0 = max(0, cy0 - shift_t)
            cy1 = min(height, cy1 + shift_b)
            if cy1 - cy0 < min_box:
                if cy0 == 0:
                    cy1 = min(height, min_box)
                else:
                    cy0 = max(0, height - min_box)

        return int(cx0), int(cy0), int(cx1), int(cy1)

    def inpaint(
        self,
        original_rgb: np.ndarray,
        raw_binary_mask: np.ndarray,
        dilation_px: int = settings.default_dilation_px,
        feather_px: int = settings.default_feather_px,
        smart_crop: bool = True,
    ) -> InpaintResult:
        """Full restoration pipeline: dilate -> LaMa inference -> seamless composite."""
        start = time.perf_counter()

        height, width = original_rgb.shape[:2]
        stats_raw = compute_mask_stats(raw_binary_mask)
        if stats_raw["masked_pixels"] == 0:
            raise ValueError("The drawn mask is empty. Paint over an area to remove first.")

        # Step 1: Automated mask dilation via cv2.dilate (covers halos & fringes).
        dilated = dilate_mask(raw_binary_mask, dilation_px)
        stats_dilated = compute_mask_stats(dilated)

        # Step 2: Ensure LaMa model is ready.
        self.ensure_loaded()

        # Step 3: Run LaMa at native 1:1 resolution (full frame or context ROI crop).
        bbox = stats_dilated["bbox"]
        used_smart_crop = False
        crop_region: list[int] | None = None

        should_crop = (
            smart_crop
            and bbox is not None
            and max(width, height) > settings.smart_crop_min_side
        )

        if should_crop and isinstance(bbox, list):
            cx0, cy0, cx1, cy1 = self._compute_smart_crop_box(
                width=width,
                height=height,
                bbox=bbox,
                padding=settings.smart_crop_padding_px,
                min_box=settings.smart_crop_min_box_px,
            )
            crop_area = (cx1 - cx0) * (cy1 - cy0)
            full_area = width * height
            # Only crop when it actually saves meaningful compute (< 80% of full frame).
            if crop_area < full_area * 0.80:
                used_smart_crop = True
                crop_region = [cx0, cy0, cx1, cy1]
                crop_rgb = original_rgb[cy0:cy1, cx0:cx1]
                crop_mask = dilated[cy0:cy1, cx0:cx1]
                crop_inpainted = self._run_model(crop_rgb, crop_mask)

                # Composite inside ROI, preserving untouched pixels outside mask bit-for-bit.
                composited_roi = composite_inpainted(
                    original_rgb=crop_rgb,
                    inpainted_rgb=crop_inpainted,
                    dilated_mask=crop_mask,
                    feather_px=feather_px,
                )
                output_rgb = original_rgb.copy()
                output_rgb[cy0:cy1, cx0:cx1] = composited_roi
            else:
                raw_inpainted = self._run_model(original_rgb, dilated)
                output_rgb = composite_inpainted(
                    original_rgb=original_rgb,
                    inpainted_rgb=raw_inpainted,
                    dilated_mask=dilated,
                    feather_px=feather_px,
                )
        else:
            raw_inpainted = self._run_model(original_rgb, dilated)
            output_rgb = composite_inpainted(
                original_rgb=original_rgb,
                inpainted_rgb=raw_inpainted,
                dilated_mask=dilated,
                feather_px=feather_px,
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
        return InpaintResult(
            rgb=output_rgb,
            width=width,
            height=height,
            dilation_px=int(dilation_px),
            feather_px=int(feather_px),
            processing_ms=elapsed_ms,
            used_smart_crop=used_smart_crop,
            crop_region=crop_region,
            mask_stats_raw=stats_raw,
            mask_stats_dilated=stats_dilated,
        )


# Shared application engine instance.
inpainting_engine = LamaInpaintingEngine()

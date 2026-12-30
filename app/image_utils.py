"""Computer vision preprocessing, mask dilation, compositing, and PNG encoding."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings


class ImageValidationError(ValueError):
    """Raised when an uploaded image or mask fails validation."""


@dataclass(frozen=True)
class LoadedImage:
    """Normalized original image preserving native resolution and optional alpha."""

    rgb: np.ndarray  # H x W x 3, uint8, RGB
    alpha: np.ndarray | None  # H x W, uint8 or None
    source_format: str
    width: int
    height: int
    icc_profile: bytes | None = None


def load_and_validate_image(raw_bytes: bytes, label: str = "image") -> LoadedImage:
    """Decode bytes, verify format & bounds, apply EXIF orientation, keep alpha."""
    if not raw_bytes:
        raise ImageValidationError(f"Uploaded {label} file is empty.")

    if len(raw_bytes) > settings.max_upload_bytes:
        max_mb = settings.max_upload_bytes // (1024 * 1024)
        raise ImageValidationError(
            f"Uploaded {label} exceeds the {max_mb} MB size limit."
        )

    # Guard against decompression bombs while permitting high-resolution photos.
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in settings.allowed_pil_formats:
                allowed = ", ".join(sorted(settings.allowed_pil_formats))
                raise ImageValidationError(
                    f"Unsupported {label} format '{fmt or 'unknown'}'. Allowed: {allowed}."
                )

            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageValidationError(f"Invalid {label} dimensions: {width}x{height}.")
            if width > settings.max_image_dimension or height > settings.max_image_dimension:
                raise ImageValidationError(
                    f"{label.capitalize()} dimensions ({width}x{height}) exceed "
                    f"the maximum of {settings.max_image_dimension}px per side."
                )

            icc_profile = img.info.get("icc_profile")

            # Respect camera EXIF orientation so server coordinates match browser display.
            img = ImageOps.exif_transpose(img)
            img.load()

            # Preserve alpha channel if present in PNG / WEBP / palette-with-transparency.
            has_alpha = img.mode in {"RGBA", "LA"} or (
                img.mode == "P" and "transparency" in img.info
            )
            if has_alpha:
                rgba = img.convert("RGBA")
                arr = np.asarray(rgba, dtype=np.uint8)
                rgb = arr[:, :, :3].copy()
                alpha = arr[:, :, 3].copy()
            else:
                rgb_img = img.convert("RGB")
                rgb = np.asarray(rgb_img, dtype=np.uint8).copy()
                alpha = None

    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(f"Uploaded {label} is too large to decode safely.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(f"Could not decode uploaded {label}: {exc}") from exc

    final_h, final_w = rgb.shape[:2]
    return LoadedImage(
        rgb=rgb,
        alpha=alpha,
        source_format=fmt,
        width=final_w,
        height=final_h,
        icc_profile=icc_profile,
    )


def load_binary_mask(
    mask_bytes: bytes,
    target_width: int,
    target_height: int,
    threshold: int = settings.mask_threshold,
) -> np.ndarray:
    """Decode an uploaded mask image into a strict binary uint8 array (0 or 255).

    Supports:
    - Single-channel grayscale PNG/WEBP (white = remove, black = keep)
    - RGB PNG/WEBP (uses luminance; white = remove)
    - RGBA transparent overlay masks (if RGB is pure black/empty but alpha varies)
    """
    if not mask_bytes:
        raise ImageValidationError("Uploaded mask file is empty.")

    if len(mask_bytes) > settings.max_upload_bytes:
        raise ImageValidationError("Uploaded mask exceeds the maximum upload size.")

    try:
        with Image.open(io.BytesIO(mask_bytes)) as img:
            img.load()
            if img.mode in {"RGBA", "LA"}:
                rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
                gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
                # If the user sent a transparent stroke layer (alpha carries the mask)
                if np.max(gray) == 0 and np.max(rgba[:, :, 3]) > 0:
                    gray = rgba[:, :, 3]
            else:
                gray = np.asarray(img.convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(f"Could not decode uploaded mask: {exc}") from exc

    # Ensure mask aligns pixel-for-pixel with the original image resolution.
    if gray.shape[1] != target_width or gray.shape[0] != target_height:
        gray = cv2.resize(
            gray,
            (target_width, target_height),
            interpolation=cv2.INTER_NEAREST,
        )

    # Strict binary mask: 0 (keep) or 255 (remove).
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return binary.astype(np.uint8)


def dilate_mask(binary_mask: np.ndarray, dilation_px: int) -> np.ndarray:
    """Expand a binary mask using OpenCV elliptical dilation (cv2.dilate).

    Expanding the mask by ~5–10 pixels ensures anti-aliased text fringes,
    drop shadows, and compression halos around logos/overlays are completely
    covered so LaMa blends cleanly against untouched background pixels.
    """
    radius = int(np.clip(dilation_px, settings.min_dilation_px, settings.max_dilation_px))
    if radius == 0:
        return binary_mask.copy()

    # Elliptical kernel produces isotropic rounded expansion around brush strokes.
    kernel_size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(binary_mask, kernel, iterations=1)
    return dilated.astype(np.uint8)


def compute_mask_stats(binary_mask: np.ndarray) -> dict[str, int | float | list[int] | None]:
    """Compute pixel count, coverage percentage, and tight bounding box."""
    total_pixels = int(binary_mask.shape[0] * binary_mask.shape[1])
    nonzero_pixels = int(np.count_nonzero(binary_mask))
    coverage_pct = round((nonzero_pixels / total_pixels) * 100.0, 2) if total_pixels else 0.0

    if nonzero_pixels == 0:
        return {
            "masked_pixels": 0,
            "total_pixels": total_pixels,
            "coverage_pct": 0.0,
            "bbox": None,
        }

    ys, xs = np.where(binary_mask > 0)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return {
        "masked_pixels": nonzero_pixels,
        "total_pixels": total_pixels,
        "coverage_pct": coverage_pct,
        "bbox": bbox,
    }


def composite_inpainted(
    original_rgb: np.ndarray,
    inpainted_rgb: np.ndarray,
    dilated_mask: np.ndarray,
    feather_px: int = settings.default_feather_px,
) -> np.ndarray:
    """Composite the reconstructed region onto the original image.

    Pixels strictly outside the dilated mask are preserved bit-for-bit from the
    original image. When feather_px > 0, an inward-feathered matte softens the
    transition along the outer boundary of the dilated mask so there are no
    hard seams.
    """
    if inpainted_rgb.shape[:2] != original_rgb.shape[:2]:
        inpainted_rgb = inpainted_rgb[: original_rgb.shape[0], : original_rgb.shape[1]]

    mask_f = (dilated_mask > 0).astype(np.float32)

    feather = int(np.clip(feather_px, 0, settings.max_feather_px))
    if feather > 0:
        # Inward feathering: keep 0 outside dilated_mask, ramp smoothly inside its edge.
        k = 2 * feather + 1
        blurred = cv2.GaussianBlur(mask_f, (k, k), sigmaX=feather * 0.6)
        blend_alpha = np.where(mask_f > 0, np.clip(blurred * 1.15, 0.0, 1.0), 0.0)
        # Ensure the interior core stays 100% replaced (1.0).
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        core = cv2.erode(dilated_mask, erode_kernel, iterations=1)
        blend_alpha = np.where(core > 0, 1.0, blend_alpha)
    else:
        blend_alpha = mask_f

    alpha_3d = blend_alpha[:, :, np.newaxis]
    blended = (
        inpainted_rgb.astype(np.float32) * alpha_3d
        + original_rgb.astype(np.float32) * (1.0 - alpha_3d)
    )
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def encode_lossless_png(
    rgb: np.ndarray,
    alpha: np.ndarray | None = None,
    icc_profile: bytes | None = None,
) -> bytes:
    """Encode an RGB (or RGBA) numpy array to lossless PNG bytes."""
    if alpha is not None:
        rgba = np.dstack([rgb, alpha])
        img = Image.fromarray(rgba, mode="RGBA")
    else:
        img = Image.fromarray(rgb, mode="RGB")

    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {"format": "PNG", "compress_level": 6}
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile
    img.save(buf, **save_kwargs)
    return buf.getvalue()

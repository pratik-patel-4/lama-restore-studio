"""Unit and API tests for CleanSlate Studio image preprocessing & FastAPI routes."""

from __future__ import annotations

import io
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.image_utils import (
    ImageValidationError,
    composite_inpainted,
    compute_mask_stats,
    dilate_mask,
    encode_lossless_png,
    load_and_validate_image,
    load_binary_mask,
)
from app.inpainting import LamaInpaintingEngine
from app.main import app


def _make_image_bytes(width: int = 123, height: int = 89, fmt: str = "PNG", mode: str = "RGB") -> bytes:
    """Create a synthetic image with non-multiple-of-8 dimensions to test padding crop."""
    rng = np.random.default_rng(42)
    channels = 4 if mode == "RGBA" else 3
    arr = rng.integers(0, 255, size=(height, width, channels), dtype=np.uint8)
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_mask_bytes(width: int = 123, height: int = 89, box: tuple[int, int, int, int] = (40, 30, 60, 45)) -> bytes:
    arr = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_load_and_validate_supported_formats() -> None:
    for fmt in ("PNG", "JPEG", "WEBP"):
        raw = _make_image_bytes(width=100, height=75, fmt=fmt)
        loaded = load_and_validate_image(raw)
        assert loaded.width == 100
        assert loaded.height == 75
        assert loaded.rgb.shape == (75, 100, 3)
        assert loaded.source_format == fmt


def test_rgba_alpha_channel_preserved() -> None:
    raw = _make_image_bytes(width=80, height=60, fmt="PNG", mode="RGBA")
    loaded = load_and_validate_image(raw)
    assert loaded.alpha is not None
    assert loaded.alpha.shape == (60, 80)

    png_out = encode_lossless_png(loaded.rgb, alpha=loaded.alpha)
    with Image.open(io.BytesIO(png_out)) as out_img:
        assert out_img.format == "PNG"
        assert out_img.mode == "RGBA"
        assert out_img.size == (80, 60)


def test_rejects_empty_and_invalid_image() -> None:
    try:
        load_and_validate_image(b"")
        assert False, "Expected ImageValidationError for empty bytes"
    except ImageValidationError:
        pass

    try:
        load_and_validate_image(b"not an image at all")
        assert False, "Expected ImageValidationError for invalid bytes"
    except ImageValidationError:
        pass


def test_mask_binarization_and_resize_alignment() -> None:
    # Mask intentionally created at half resolution; loader must align to image size.
    raw_mask = _make_mask_bytes(width=50, height=40, box=(10, 10, 20, 20))
    binary = load_binary_mask(raw_mask, target_width=100, target_height=80)
    assert binary.shape == (80, 100)
    assert set(np.unique(binary)).issubset({0, 255})
    assert np.count_nonzero(binary) > 0


def test_mask_dilation_expands_area_strictly() -> None:
    raw_mask = _make_mask_bytes(width=120, height=100, box=(50, 40, 60, 50))
    binary = load_binary_mask(raw_mask, target_width=120, target_height=100)
    dilated_0 = dilate_mask(binary, 0)
    dilated_7 = dilate_mask(binary, 7)

    raw_count = np.count_nonzero(binary)
    assert np.count_nonzero(dilated_0) == raw_count
    assert np.count_nonzero(dilated_7) > raw_count
    assert set(np.unique(dilated_7)).issubset({0, 255})

    stats = compute_mask_stats(dilated_7)
    assert stats["bbox"] == [43, 33, 67, 57]


def test_composite_preserves_unmasked_pixels_bit_exact() -> None:
    orig = np.full((64, 64, 3), 40, dtype=np.uint8)
    inpainted = np.full((64, 64, 3), 210, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:40, 20:40] = 255

    out = composite_inpainted(orig, inpainted, mask, feather_px=2)
    # Center of mask is completely replaced.
    assert np.all(out[30, 30] == 210)
    # Every pixel outside mask is bit-exact untouched.
    unmasked = mask == 0
    assert np.array_equal(out[unmasked], orig[unmasked])


def test_engine_crops_mod8_padded_model_output() -> None:
    """Verify SimpleLama mod-8 padding is cropped back to exact original size."""
    engine = LamaInpaintingEngine()
    orig = np.full((89, 123, 3), 90, dtype=np.uint8)
    mask = np.zeros((89, 123), dtype=np.uint8)
    mask[30:45, 40:60] = 255

    # Simulate SimpleLama returning a padded 128x96 image (multiple of 8).
    def fake_model(pil_img: Image.Image, _pil_mask: Image.Image) -> Image.Image:
        assert pil_img.size == (123, 89)
        return Image.new("RGB", (128, 96), color=(180, 180, 180))

    with patch.object(engine, "ensure_loaded"), patch.object(engine, "_model", fake_model):
        engine._state = "ready"
        res = engine.inpaint(orig, mask, dilation_px=5, feather_px=1, smart_crop=False)

    assert res.width == 123
    assert res.height == 89
    assert res.rgb.shape == (89, 123, 3)
    assert res.mask_stats_dilated["masked_pixels"] > res.mask_stats_raw["masked_pixels"]


def test_api_health_config_and_index() -> None:
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert cfg["default_dilation_px"] == 7
    assert "PNG" in cfg["allowed_formats"]

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "CleanSlate Studio" in r_idx.text


def test_api_inpaint_endpoint_and_validation() -> None:
    client = TestClient(app)
    img_bytes = _make_image_bytes(width=115, height=91, fmt="PNG")
    mask_bytes = _make_mask_bytes(width=115, height=91, box=(30, 30, 50, 50))
    empty_mask = _make_mask_bytes(width=115, height=91, box=(0, 0, 0, 0))

    # Empty mask should return HTTP 400.
    r_empty = client.post(
        "/api/inpaint",
        files={
            "image": ("sample.png", img_bytes, "image/png"),
            "mask": ("mask.png", empty_mask, "image/png"),
        },
        data={"dilation_px": "7", "feather_px": "2"},
    )
    assert r_empty.status_code == 400

    # Valid mask with mocked model returns lossless PNG at exact original resolution.
    def fake_model(pil_img: Image.Image, _pil_mask: Image.Image) -> Image.Image:
        return Image.new("RGB", (pil_img.size[0] + 5, pil_img.size[1] + 5), color=(200, 200, 200))

    from app.inpainting import inpainting_engine

    with patch.object(inpainting_engine, "ensure_loaded"), patch.object(
        inpainting_engine, "_model", fake_model
    ):
        inpainting_engine._state = "ready"
        r_ok = client.post(
            "/api/inpaint",
            files={
                "image": ("sample.png", img_bytes, "image/png"),
                "mask": ("mask.png", mask_bytes, "image/png"),
            },
            data={"dilation_px": "7", "feather_px": "2", "smart_crop": "false"},
        )

    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "image/png"
    assert r_ok.headers["x-image-width"] == "115"
    assert r_ok.headers["x-image-height"] == "91"
    assert float(r_ok.headers["x-mask-coverage-dilated"]) > float(r_ok.headers["x-mask-coverage-raw"])

    with Image.open(io.BytesIO(r_ok.content)) as out_img:
        assert out_img.format == "PNG"
        assert out_img.size == (115, 91)


def test_api_preview_dilation() -> None:
    client = TestClient(app)
    mask_bytes = _make_mask_bytes(width=100, height=80, box=(40, 30, 50, 40))
    res = client.post(
        "/api/mask/preview-dilation",
        files={"mask": ("mask.png", mask_bytes, "image/png")},
        data={"width": "100", "height": "80", "dilation_px": "8"},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(res.content)) as out:
        assert out.size == (100, 80)
        assert out.mode == "RGBA"

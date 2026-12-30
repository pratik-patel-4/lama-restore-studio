# CleanSlate Studio — AI Image Restoration & Object Removal

A local-first, production-ready web application for removing logos, text overlays, timestamps, and blemishes from user-owned images using **LaMa (Large Mask Inpainting)** via `simple-lama-inpainting`, **OpenCV** automated mask dilation (`cv2.dilate`), **FastAPI**, and a custom high-DPI **HTML5 Canvas** frontend.

## Features

- **Full-Resolution Upload & Preview**: Supports PNG, JPG, and WEBP (drag-and-drop, file picker, or `Ctrl+V` paste) while preserving original resolution, EXIF orientation, ICC color profile, and RGBA transparency.
- **Interactive Brush Masking**: Native-resolution HTML5 Canvas with adjustable brush size, Brush/Eraser tools, overlay opacity, zoom & pan (`Space` + drag, scroll wheel), undo/redo history, and live circular brush cursor.
- **Automated Mask Dilation (`cv2.dilate`)**: Expands the user-drawn binary mask with an elliptical OpenCV kernel (default `7 px`, configurable `0–30 px`) to absorb anti-aliased edges, text fringes, and halos. Includes a live boundary preview toggle.
- **Seamless LaMa Inpainting Pipeline**: Runs `big-lama.pt` locally on CUDA GPU, Apple Silicon (MPS), or CPU. Fixes `simple-lama-inpainting`'s mod-8 padding crop bug, preserves unmasked pixels bit-for-bit, supports optional inward Gaussian edge feathering, and uses smart 1:1 context ROI cropping on large photos for fast CPU execution.
- **Before / After Comparison & Lossless PNG Download**: Interactive **Split Slider** (pointer + keyboard arrow keys) and **Side-by-Side** views, iterative "Use Result for Another Pass" workflow, and one-click lossless PNG download.
- **Privacy First**: Everything runs locally in memory — no cloud APIs, no tracking, and uploaded images are never saved to disk.

## Folder Structure

```text
lama-restore-studio/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI server, REST endpoints, static asset serving
│   ├── config.py        # Typed runtime settings (env-overridable)
│   ├── schemas.py       # Pydantic API response models
│   ├── image_utils.py   # Validation, EXIF/alpha handling, cv2.dilate, compositing, PNG export
│   └── inpainting.py    # Thread-safe SimpleLama wrapper, mod-8 crop fix, smart ROI cropping
├── static/
│   ├── index.html       # Semantic HTML5 darkroom studio interface
│   ├── sample.jpg       # Built-in demo photo with timestamp overlay
│   ├── css/
│   │   └── styles.css   # Precision darkroom design system (Vanilla CSS)
│   └── js/
│       ├── canvas.js    # Native-resolution interactive brush masking engine
│       └── app.js       # Upload, API orchestration, comparison slider, download, shortcuts
├── tests/
│   └── test_pipeline.py # Unit & API tests (pytest)
├── requirements.txt     # Pinned, compatible dependency versions (Python 3.10–3.11)
└── README.md
```

## Quick Start (Local Execution)

### 1. Create and Activate a Virtual Environment

**Python 3.10 or 3.11 is recommended** so `pillow==9.5.0` (required by `simple-lama-inpainting==0.1.2` metadata) installs cleanly from prebuilt wheels on all operating systems.

**macOS / Linux:**
```bash
cd lama-restore-studio
python3.11 -m venv .venv   # or python3.10
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
cd lama-restore-studio
py -3.11 -m venv .venv     # or py -3.10
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

Upgrade `pip` and install the pinned requirements:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **NVIDIA CUDA GPU (optional, faster inference):** Install the CUDA-enabled PyTorch wheel matching your driver before `pip install -r requirements.txt`, e.g.:
> ```bash
> pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
> pip install -r requirements.txt
> ```

> **Linux headless servers (`libGL.so.1` error):** If `import cv2` complains about `libGL.so.1`, either install `sudo apt-get install -y libgl1` or swap to headless OpenCV:
> ```bash
> pip uninstall -y opencv-python && pip install opencv-python-headless==4.11.0.86
> ```

> **Python 3.12+ on Linux/macOS:** `pillow==9.5.0` only ships prebuilt cp312 wheels for Windows. If you must run on Python 3.12+ on Linux/macOS, install `pillow==11.1.0` and bypass the outdated metadata pin in `simple-lama-inpainting`:
> ```bash
> pip install fastapi==0.115.12 uvicorn==0.34.2 pydantic==2.10.6 python-multipart==0.0.20 \
>   numpy==1.26.4 opencv-python==4.11.0.86 pillow==11.1.0 \
>   torch==2.5.1 torchvision==0.20.1 fire==0.5.0 pytest==8.3.5 httpx==0.28.1
> pip install --no-deps simple-lama-inpainting==0.1.2
> ```

### 3. Run the Application

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

On the **first** restoration (or if you click the **LaMa Standby** pill in the top bar), `simple-lama-inpainting` automatically downloads the `big-lama.pt` (~200 MB) TorchScript weights into PyTorch's hub cache (`~/.cache/torch/hub/checkpoints/big-lama.pt`). Subsequent runs load straight from disk.

### 4. Run Tests

```bash
pytest -v
```

## Optional Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server bind address |
| `LAMA_DEVICE` | `auto` | Compute device: `auto`, `cuda`, `mps`, or `cpu` |
| `LAMA_PRELOAD` | `false` | Set `true` to warm up `big-lama.pt` on server startup |
| `LAMA_MODEL` | unset | Path to a local `big-lama.pt` file for fully offline use |
| `DEFAULT_DILATION_PX` | `7` | Default `cv2.dilate` radius in pixels |
| `MAX_UPLOAD_MB` | `25` | Maximum upload file size in megabytes |
| `SMART_CROP_MIN_SIDE` | `1280` | Enables 1:1 context ROI cropping above this side length |

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `B` / `E` | Switch to Brush / Eraser |
| `[` / `]` | Decrease / increase brush size |
| `Space` + Drag | Pan canvas |
| Scroll Wheel | Zoom toward cursor |
| `0` | Fit image to viewport |
| `Ctrl` + `Z` / `Ctrl` + `Shift` + `Z` | Undo / Redo mask stroke |
| `Ctrl` + `Enter` | Run Remove & Restore |
| `←` / `→` | Nudge Split Compare slider |

## API Endpoints

- `GET /api/health` — Liveness check, active device, and model loaded state
- `GET /api/config` — Backend upload limits and preprocessing defaults
- `GET /api/model/status` — Current LaMa model lifecycle state
- `POST /api/model/preload` — Trigger background loading of `big-lama.pt`
- `POST /api/mask/preview-dilation` — Return dilated mask preview PNG
- `POST /api/inpaint` — Multipart upload (`image`, `mask`, `dilation_px`, `feather_px`, `smart_crop`) returning lossless restored PNG + diagnostic headers (`X-Processing-Ms`, `X-Mask-Coverage-Raw`, `X-Mask-Coverage-Dilated`, etc.)

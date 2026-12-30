/**
 * MaskCanvasController
 * High-DPI, native-resolution interactive mask painting engine.
 * Supports brush/eraser, smooth zoom & pan, live cursor, undo/redo,
 * mask coverage calculation, and lossless binary PNG export.
 */
class MaskCanvasController {
  /**
   * @param {Object} opts
   * @param {HTMLElement} opts.stage
   * @param {HTMLElement} opts.transformEl
   * @param {HTMLCanvasElement} opts.imageCanvas
   * @param {HTMLCanvasElement} opts.dilationCanvas
   * @param {HTMLCanvasElement} opts.maskCanvas
   * @param {HTMLElement} opts.cursorEl
   * @param {(state: { coveragePct: number, hasMask: boolean, canUndo: boolean, canRedo: boolean, zoom: number }) => void} opts.onStateChange
   * @param {() => void} [opts.onMaskStrokeEnd]
   */
  constructor(opts) {
    this.stage = opts.stage;
    this.transformEl = opts.transformEl;
    this.imageCanvas = opts.imageCanvas;
    this.dilationCanvas = opts.dilationCanvas;
    this.maskCanvas = opts.maskCanvas;
    this.cursorEl = opts.cursorEl;
    this.onStateChange = opts.onStateChange;
    this.onMaskStrokeEnd = opts.onMaskStrokeEnd || (() => {});

    this.imageCtx = this.imageCanvas.getContext("2d");
    this.dilationCtx = this.dilationCanvas.getContext("2d");
    this.maskCtx = this.maskCanvas.getContext("2d", { willReadFrequently: true });

    // State
    this.width = 0;
    this.height = 0;
    this.hasImage = false;
    this.tool = "brush"; // "brush" | "eraser"
    this.brushSize = 36; // in original image pixels
    this.maskOpacity = 0.55;

    // View transform (image px -> stage screen px)
    this.zoom = 1;
    this.minZoom = 0.05;
    this.maxZoom = 8;
    this.panX = 0;
    this.panY = 0;

    // Interaction state
    this.isSpaceHeld = false;
    this.isDrawing = false;
    this.isPanning = false;
    this.lastPoint = null;
    this.panStart = null;
    this.pointerInside = false;
    this.strokeChanged = false;

    // Undo / redo (stores compact alpha-only Uint8Array snapshots)
    this.undoStack = [];
    this.redoStack = [];
    this.maxHistory = 18;
    this.coveragePct = 0;
    this.hasMask = false;

    this._bindEvents();
  }

  _bindEvents() {
    this.stage.addEventListener("pointerdown", (e) => this._handlePointerDown(e));
    window.addEventListener("pointermove", (e) => this._handlePointerMove(e));
    window.addEventListener("pointerup", (e) => this._handlePointerUp(e));
    this.stage.addEventListener("pointerenter", () => {
      this.pointerInside = true;
      this._updateCursorMode();
    });
    this.stage.addEventListener("pointerleave", () => {
      this.pointerInside = false;
      this.cursorEl.hidden = true;
    });
    this.stage.addEventListener("wheel", (e) => this._handleWheel(e), { passive: false });
    window.addEventListener("resize", () => {
      if (this.hasImage && !this.stage.hidden) {
        this._clampPan();
        this._applyTransform();
      }
    });
  }

  /**
   * Load an HTMLImageElement into the canvas at its full native resolution.
   * @param {HTMLImageElement} img
   */
  loadImage(img) {
    this.width = img.naturalWidth;
    this.height = img.naturalHeight;

    this.imageCanvas.width = this.width;
    this.imageCanvas.height = this.height;
    this.dilationCanvas.width = this.width;
    this.dilationCanvas.height = this.height;
    this.maskCanvas.width = this.width;
    this.maskCanvas.height = this.height;

    this.imageCtx.clearRect(0, 0, this.width, this.height);
    this.imageCtx.drawImage(img, 0, 0, this.width, this.height);

    this.dilationCtx.clearRect(0, 0, this.width, this.height);
    this.maskCtx.clearRect(0, 0, this.width, this.height);

    // Keep memory usage sensible for ultra-high-resolution images.
    const megapixels = (this.width * this.height) / 1_000_000;
    this.maxHistory = megapixels > 16 ? 6 : megapixels > 8 ? 10 : 18;

    this.undoStack = [];
    this.redoStack = [];
    this.coveragePct = 0;
    this.hasMask = false;
    this.hasImage = true;

    this.maskCanvas.style.opacity = String(this.maskOpacity);
    this.fitToViewport();
    this._updateCursorMode();
    this._emitState();
  }

  fitToViewport() {
    if (!this.hasImage) return;
    const rect = this.stage.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    const padX = 56;
    const padY = 92; // room for floating bottom toolbar
    const availW = Math.max(100, rect.width - padX);
    const availH = Math.max(100, rect.height - padY);

    const scale = Math.min(availW / this.width, availH / this.height, 1.5);
    this.zoom = Math.max(this.minZoom, Math.min(this.maxZoom, scale));
    this.panX = (rect.width - this.width * this.zoom) / 2;
    this.panY = (rect.height - this.height * this.zoom) / 2 - 14;
    this._applyTransform();
    this._emitState();
  }

  setActualSize() {
    if (!this.hasImage) return;
    const rect = this.stage.getBoundingClientRect();
    this.zoom = 1;
    this.panX = (rect.width - this.width) / 2;
    this.panY = (rect.height - this.height) / 2;
    this._applyTransform();
    this._emitState();
  }

  zoomBy(factor, clientX = null, clientY = null) {
    if (!this.hasImage) return;
    const rect = this.stage.getBoundingClientRect();
    const anchorX = clientX !== null ? clientX - rect.left : rect.width / 2;
    const anchorY = clientY !== null ? clientY - rect.top : rect.height / 2;

    const prevZoom = this.zoom;
    const nextZoom = Math.max(this.minZoom, Math.min(this.maxZoom, prevZoom * factor));
    if (nextZoom === prevZoom) return;

    const imgX = (anchorX - this.panX) / prevZoom;
    const imgY = (anchorY - this.panY) / prevZoom;

    this.zoom = nextZoom;
    this.panX = anchorX - imgX * nextZoom;
    this.panY = anchorY - imgY * nextZoom;
    this._clampPan();
    this._applyTransform();
    this._emitState();
  }

  setTool(tool) {
    this.tool = tool === "eraser" ? "eraser" : "brush";
    this._updateCursorMode();
  }

  setBrushSize(sizePx) {
    this.brushSize = Math.max(2, Math.min(300, Number(sizePx) || 36));
    this._refreshCursorSize();
  }

  setMaskOpacity(opacity) {
    this.maskOpacity = Math.max(0.1, Math.min(1, Number(opacity) || 0.55));
    this.maskCanvas.style.opacity = String(this.maskOpacity);
  }

  setSpaceHeld(held) {
    this.isSpaceHeld = Boolean(held);
    this._updateCursorMode();
  }

  clearDilationPreview() {
    this.dilationCtx.clearRect(0, 0, this.width, this.height);
  }

  /**
   * Render an amber halo preview returned by /api/mask/preview-dilation.
   * @param {HTMLImageElement} dilatedImg
   */
  drawDilationPreview(dilatedImg) {
    if (!this.hasImage) return;
    this.dilationCtx.clearRect(0, 0, this.width, this.height);
    this.dilationCtx.save();
    this.dilationCtx.drawImage(dilatedImg, 0, 0, this.width, this.height);
    // Tint white opaque dilated region amber using source-in compositing.
    this.dilationCtx.globalCompositeOperation = "source-in";
    this.dilationCtx.fillStyle = "#f59e0b";
    this.dilationCtx.fillRect(0, 0, this.width, this.height);
    this.dilationCtx.restore();
  }

  clearMask() {
    if (!this.hasImage || !this.hasMask) return;
    this._pushUndoSnapshot();
    this.maskCtx.clearRect(0, 0, this.width, this.height);
    this.clearDilationPreview();
    this._recomputeStats();
    this.onMaskStrokeEnd();
  }

  undo() {
    if (!this.undoStack.length) return;
    this.redoStack.push(this._captureAlphaSnapshot());
    const snap = this.undoStack.pop();
    this._restoreAlphaSnapshot(snap);
    this._recomputeStats();
    this.onMaskStrokeEnd();
  }

  redo() {
    if (!this.redoStack.length) return;
    this.undoStack.push(this._captureAlphaSnapshot());
    const snap = this.redoStack.pop();
    this._restoreAlphaSnapshot(snap);
    this._recomputeStats();
    this.onMaskStrokeEnd();
  }

  /**
   * Export the painted mask as a lossless binary PNG Blob (white = remove, black = keep)
   * matching the original image resolution pixel-for-pixel.
   * @returns {Promise<Blob>}
   */
  async exportBinaryMaskBlob() {
    if (!this.hasImage) {
      throw new Error("No image loaded.");
    }

    const outCanvas = document.createElement("canvas");
    outCanvas.width = this.width;
    outCanvas.height = this.height;
    const outCtx = outCanvas.getContext("2d");

    const src = this.maskCtx.getImageData(0, 0, this.width, this.height);
    const dst = outCtx.createImageData(this.width, this.height);
    const srcData = src.data;
    const dstData = dst.data;

    for (let i = 0; i < srcData.length; i += 4) {
      const val = srcData[i + 3] > 20 ? 255 : 0;
      dstData[i] = val;
      dstData[i + 1] = val;
      dstData[i + 2] = val;
      dstData[i + 3] = 255;
    }

    outCtx.putImageData(dst, 0, 0);

    return new Promise((resolve, reject) => {
      outCanvas.toBlob(
        (blob) => {
          if (blob) resolve(blob);
          else reject(new Error("Failed to serialize mask PNG."));
        },
        "image/png"
      );
    });
  }

  // ---------------------------------------------------------------------------
  // Internals
  // ---------------------------------------------------------------------------

  _applyTransform() {
    this.transformEl.style.transform = `translate3d(${this.panX}px, ${this.panY}px, 0) scale(${this.zoom})`;
    this._refreshCursorSize();
  }

  _clampPan() {
    if (!this.hasImage) return;
    const rect = this.stage.getBoundingClientRect();
    const scaledW = this.width * this.zoom;
    const scaledH = this.height * this.zoom;
    const margin = 60;

    const minX = margin - scaledW;
    const maxX = rect.width - margin;
    const minY = margin - scaledH;
    const maxY = rect.height - margin;

    this.panX = Math.max(minX, Math.min(maxX, this.panX));
    this.panY = Math.max(minY, Math.min(maxY, this.panY));
  }

  _clientToImagePoint(clientX, clientY) {
    const rect = this.stage.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.panX) / this.zoom,
      y: (clientY - rect.top - this.panY) / this.zoom,
    };
  }

  _updateCursorMode() {
    this.stage.classList.toggle("pan-mode", this.isSpaceHeld && !this.isPanning);
    this.stage.classList.toggle("panning", this.isPanning);
    this.stage.classList.toggle("draw-mode", this.hasImage && !this.isSpaceHeld && !this.isPanning);
    this.cursorEl.classList.toggle("eraser", this.tool === "eraser");
    if (!this.pointerInside || this.isSpaceHeld || this.isPanning || !this.hasImage || this.stage.hidden) {
      this.cursorEl.hidden = true;
    }
  }

  _refreshCursorSize() {
    const diameter = Math.max(4, this.brushSize * this.zoom);
    this.cursorEl.style.width = `${diameter}px`;
    this.cursorEl.style.height = `${diameter}px`;
  }

  _positionCursor(clientX, clientY) {
    if (this.isSpaceHeld || this.isPanning || !this.hasImage || this.stage.hidden || !this.pointerInside) {
      this.cursorEl.hidden = true;
      return;
    }
    this._refreshCursorSize();
    this.cursorEl.style.left = `${clientX}px`;
    this.cursorEl.style.top = `${clientY}px`;
    this.cursorEl.hidden = false;
  }

  _handlePointerDown(e) {
    if (!this.hasImage || this.stage.hidden) return;
    // Ignore clicks on the floating bottom toolbar.
    if (e.target.closest(".viewport-toolbar")) return;

    // Middle mouse button or Space + primary click pans.
    if (e.button === 1 || this.isSpaceHeld) {
      e.preventDefault();
      this.isPanning = true;
      this.panStart = { x: e.clientX - this.panX, y: e.clientY - this.panY };
      this._updateCursorMode();
      return;
    }

    if (e.button !== 0) return;

    e.preventDefault();
    this._pushUndoSnapshot();
    this.isDrawing = true;
    this.strokeChanged = true;

    const pt = this._clientToImagePoint(e.clientX, e.clientY);
    this.lastPoint = pt;
    this._drawDot(pt.x, pt.y);
  }

  _handlePointerMove(e) {
    this._positionCursor(e.clientX, e.clientY);

    if (this.isPanning && this.panStart) {
      this.panX = e.clientX - this.panStart.x;
      this.panY = e.clientY - this.panStart.y;
      this._clampPan();
      this._applyTransform();
      return;
    }

    if (!this.isDrawing || !this.lastPoint) return;
    const pt = this._clientToImagePoint(e.clientX, e.clientY);
    this._drawSegment(this.lastPoint, pt);
    this.lastPoint = pt;
  }

  _handlePointerUp() {
    if (this.isPanning) {
      this.isPanning = false;
      this.panStart = null;
      this._updateCursorMode();
    }

    if (this.isDrawing) {
      this.isDrawing = false;
      this.lastPoint = null;
      if (this.strokeChanged) {
        this.strokeChanged = false;
        this._recomputeStats();
        this.onMaskStrokeEnd();
      }
    }
  }

  _handleWheel(e) {
    if (!this.hasImage || this.stage.hidden) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    this.zoomBy(factor, e.clientX, e.clientY);
  }

  _configureStrokeContext() {
    const ctx = this.maskCtx;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = this.brushSize;
    if (this.tool === "eraser") {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0, 0, 0, 1)";
      ctx.fillStyle = "rgba(0, 0, 0, 1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "#ff5c4d";
      ctx.fillStyle = "#ff5c4d";
    }
  }

  _drawDot(x, y) {
    const ctx = this.maskCtx;
    ctx.save();
    this._configureStrokeContext();
    ctx.beginPath();
    ctx.arc(x, y, this.brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawSegment(p0, p1) {
    const ctx = this.maskCtx;
    ctx.save();
    this._configureStrokeContext();
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
    ctx.restore();
  }

  _captureAlphaSnapshot() {
    const imgData = this.maskCtx.getImageData(0, 0, this.width, this.height);
    const data = imgData.data;
    const alpha = new Uint8Array(this.width * this.height);
    for (let i = 0, p = 3; i < alpha.length; i++, p += 4) {
      alpha[i] = data[p];
    }
    return alpha;
  }

  _restoreAlphaSnapshot(alpha) {
    const imgData = this.maskCtx.createImageData(this.width, this.height);
    const data = imgData.data;
    for (let i = 0, p = 0; i < alpha.length; i++, p += 4) {
      const a = alpha[i];
      if (a > 0) {
        data[p] = 255;
        data[p + 1] = 92;
        data[p + 2] = 77;
        data[p + 3] = a;
      }
    }
    this.maskCtx.putImageData(imgData, 0, 0);
  }

  _pushUndoSnapshot() {
    this.undoStack.push(this._captureAlphaSnapshot());
    if (this.undoStack.length > this.maxHistory) {
      this.undoStack.shift();
    }
    this.redoStack = [];
  }

  _recomputeStats() {
    const imgData = this.maskCtx.getImageData(0, 0, this.width, this.height);
    const data = imgData.data;
    let masked = 0;
    const total = this.width * this.height;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] > 20) masked++;
    }
    this.hasMask = masked > 0;
    this.coveragePct = total > 0 ? Math.round((masked / total) * 1000) / 10 : 0;
    this._emitState();
  }

  _emitState() {
    this.onStateChange({
      coveragePct: this.coveragePct,
      hasMask: this.hasMask,
      canUndo: this.undoStack.length > 0,
      canRedo: this.redoStack.length > 0,
      zoom: this.zoom,
    });
  }
}

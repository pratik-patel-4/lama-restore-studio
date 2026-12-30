/**
 * CleanSlate Studio — Frontend Application Controller
 * Coordinates upload, model lifecycle status, OpenCV dilation preview,
 * LaMa restoration API calls, before/after comparison, and lossless PNG download.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const els = {
    // Topbar
    modeSwitch: $("modeSwitch"),
    viewEditBtn: $("viewEditBtn"),
    viewSliderBtn: $("viewSliderBtn"),
    viewSideBtn: $("viewSideBtn"),
    modelStatusBtn: $("modelStatusBtn"),
    modelStatusDot: $("modelStatusDot"),
    modelStatusText: $("modelStatusText"),
    newImageBtn: $("newImageBtn"),
    fileInput: $("fileInput"),

    // Viewport & stages
    viewport: $("viewport"),
    dropzone: $("dropzone"),
    browseBtn: $("browseBtn"),
    loadSampleBtn: $("loadSampleBtn"),
    uploadLimitHint: $("uploadLimitHint"),
    editorStage: $("editorStage"),
    canvasTransform: $("canvasTransform"),
    imageCanvas: $("imageCanvas"),
    dilationCanvas: $("dilationCanvas"),
    maskCanvas: $("maskCanvas"),
    brushCursor: $("brushCursor"),

    // Floating toolbar
    undoBtn: $("undoBtn"),
    redoBtn: $("redoBtn"),
    clearMaskBtn: $("clearMaskBtn"),
    zoomOutBtn: $("zoomOutBtn"),
    zoomInBtn: $("zoomInBtn"),
    zoomReadout: $("zoomReadout"),
    zoomFitBtn: $("zoomFitBtn"),
    zoomActualBtn: $("zoomActualBtn"),

    // Comparison stages
    sliderStage: $("sliderStage"),
    compareFrame: $("compareFrame"),
    compareBeforeWrap: $("compareBeforeWrap"),
    compareBeforeImg: $("compareBeforeImg"),
    compareAfterImg: $("compareAfterImg"),
    compareDivider: $("compareDivider"),
    sideStage: $("sideStage"),
    sideBeforeImg: $("sideBeforeImg"),
    sideAfterImg: $("sideAfterImg"),

    // Overlay
    processingOverlay: $("processingOverlay"),
    processingTitle: $("processingTitle"),
    processingSub: $("processingSub"),

    // Inspector
    imageFormatTag: $("imageFormatTag"),
    metricResolution: $("metricResolution"),
    metricMasked: $("metricMasked"),
    imageFilename: $("imageFilename"),
    toolBrushBtn: $("toolBrushBtn"),
    toolEraserBtn: $("toolEraserBtn"),
    brushSizeInput: $("brushSizeInput"),
    brushSizeVal: $("brushSizeVal"),
    maskOpacityInput: $("maskOpacityInput"),
    maskOpacityVal: $("maskOpacityVal"),
    dilationInput: $("dilationInput"),
    dilationVal: $("dilationVal"),
    featherInput: $("featherInput"),
    featherVal: $("featherVal"),
    previewDilationToggle: $("previewDilationToggle"),
    smartCropToggle: $("smartCropToggle"),
    restoreBtn: $("restoreBtn"),
    resultActions: $("resultActions"),
    downloadBtn: $("downloadBtn"),
    applyAndContinueBtn: $("applyAndContinueBtn"),

    // Stats
    runStatsSection: $("runStatsSection"),
    statDevice: $("statDevice"),
    statTime: $("statTime"),
    statCoverage: $("statCoverage"),
    statMode: $("statMode"),
    statOutput: $("statOutput"),

    toastContainer: $("toastContainer"),
  };

  const state = {
    originalBlob: null,
    originalUrl: null,
    originalName: "image",
    originalFormat: "",
    imageWidth: 0,
    imageHeight: 0,
    restoredBlob: null,
    restoredUrl: null,
    viewMode: "edit", // "edit" | "slider" | "side"
    hasMask: false,
    isProcessing: false,
    modelPollTimer: null,
    dilationDebounceTimer: null,
    splitPercent: 50,
    maxUploadMb: 25,
    allowedExtensions: [".png", ".jpg", ".jpeg", ".webp"],
    allowedMimeTypes: ["image/png", "image/jpeg", "image/webp"],
  };

  const canvasCtrl = new MaskCanvasController({
    stage: els.editorStage,
    transformEl: els.canvasTransform,
    imageCanvas: els.imageCanvas,
    dilationCanvas: els.dilationCanvas,
    maskCanvas: els.maskCanvas,
    cursorEl: els.brushCursor,
    onStateChange: (info) => {
      state.hasMask = info.hasMask;
      els.metricMasked.textContent = `${info.coveragePct.toFixed(1)}%`;
      els.undoBtn.disabled = !info.canUndo;
      els.redoBtn.disabled = !info.canRedo;
      els.clearMaskBtn.disabled = !info.hasMask;
      els.zoomReadout.textContent = `${Math.round(info.zoom * 100)}%`;
      els.restoreBtn.disabled = !state.originalBlob || !info.hasMask || state.isProcessing;
    },
    onMaskStrokeEnd: () => {
      scheduleDilationPreview();
    },
  });

  // ---------------------------------------------------------------------------
  // Notifications
  // ---------------------------------------------------------------------------

  function showToast(message, type = "info", durationMs = 4200) {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    els.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.2s ease";
      setTimeout(() => toast.remove(), 220);
    }, durationMs);
  }

  // ---------------------------------------------------------------------------
  // Backend Config & Model Status
  // ---------------------------------------------------------------------------

  async function loadBackendConfig() {
    try {
      const res = await fetch("/api/config");
      if (!res.ok) return;
      const cfg = await res.json();
      state.maxUploadMb = cfg.max_upload_mb;
      els.uploadLimitHint.textContent = `Up to ${cfg.max_upload_mb} MB • Full Resolution`;

      els.dilationInput.min = cfg.min_dilation_px;
      els.dilationInput.max = cfg.max_dilation_px;
      els.dilationInput.value = cfg.default_dilation_px;
      els.dilationVal.textContent = `${cfg.default_dilation_px} px`;

      els.featherInput.max = cfg.max_feather_px;
      els.featherInput.value = cfg.default_feather_px;
      els.featherVal.textContent = `${cfg.default_feather_px} px`;
    } catch {
      // Keep built-in defaults if config fetch fails temporarily.
    }
  }

  function renderModelStatus(status) {
    els.modelStatusBtn.dataset.state = status.state;
    const dev = (status.device || "cpu").toUpperCase();
    if (status.state === "ready") {
      els.modelStatusText.textContent = `LaMa Ready · ${dev}`;
      els.modelStatusBtn.title = `Model loaded on ${status.device_label}`;
      stopModelPolling();
    } else if (status.state === "loading") {
      els.modelStatusText.textContent = `Loading LaMa…`;
      els.modelStatusBtn.title = "Downloading/initializing big-lama.pt (~200 MB on first run)";
      startModelPolling();
    } else if (status.state === "error") {
      els.modelStatusText.textContent = `Model Error`;
      els.modelStatusBtn.title = status.error || "Failed to load model. Click to retry.";
      stopModelPolling();
    } else {
      els.modelStatusText.textContent = `LaMa Standby · ${dev}`;
      els.modelStatusBtn.title = "Click to preload big-lama.pt weights now";
      stopModelPolling();
    }
  }

  async function refreshModelStatus() {
    try {
      const res = await fetch("/api/model/status");
      if (!res.ok) return;
      renderModelStatus(await res.json());
    } catch {
      els.modelStatusBtn.dataset.state = "error";
      els.modelStatusText.textContent = "Server Offline";
    }
  }

  function startModelPolling() {
    if (state.modelPollTimer) return;
    state.modelPollTimer = setInterval(refreshModelStatus, 1800);
  }

  function stopModelPolling() {
    if (state.modelPollTimer) {
      clearInterval(state.modelPollTimer);
      state.modelPollTimer = null;
    }
  }

  async function triggerModelPreload() {
    try {
      const res = await fetch("/api/model/preload", { method: "POST" });
      if (!res.ok) throw new Error("Preload request failed");
      const status = await res.json();
      renderModelStatus(status);
      if (status.state === "loading" || status.state === "unloaded") {
        showToast("Downloading/warming up LaMa weights in background…");
        startModelPolling();
      }
    } catch (err) {
      showToast(`Could not preload model: ${err.message}`, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // Image Loading & Validation
  // ---------------------------------------------------------------------------

  function validateFileClientSide(file) {
    const lower = (file.name || "").toLowerCase();
    const hasValidExt = state.allowedExtensions.some((ext) => lower.endsWith(ext));
    const hasValidMime = state.allowedMimeTypes.includes(file.type);
    if (!hasValidMime && !hasValidExt) {
      throw new Error("Unsupported file type. Please upload a PNG, JPG, or WEBP image.");
    }
    const maxBytes = state.maxUploadMb * 1024 * 1024;
    if (file.size > maxBytes) {
      throw new Error(`File exceeds the ${state.maxUploadMb} MB upload limit.`);
    }
  }

  function stripExtension(name) {
    const idx = name.lastIndexOf(".");
    return idx > 0 ? name.slice(0, idx) : name;
  }

  function formatTagFromFile(file) {
    if (file.type === "image/png" || file.name.toLowerCase().endsWith(".png")) return "PNG";
    if (file.type === "image/webp" || file.name.toLowerCase().endsWith(".webp")) return "WEBP";
    return "JPG";
  }

  function loadImageElement(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not decode the selected image file."));
      img.src = url;
    });
  }

  async function openImageBlob(blob, filename = "image.png", fmtTag = "PNG") {
    const nextUrl = URL.createObjectURL(blob);
    let img;
    try {
      img = await loadImageElement(nextUrl);
    } catch (err) {
      URL.revokeObjectURL(nextUrl);
      showToast(err.message, "error");
      return;
    }

    // Revoke previous object URLs cleanly.
    if (state.originalUrl) URL.revokeObjectURL(state.originalUrl);
    if (state.restoredUrl) URL.revokeObjectURL(state.restoredUrl);

    state.originalBlob = blob;
    state.originalUrl = nextUrl;
    state.originalName = stripExtension(filename);
    state.originalFormat = fmtTag;
    state.imageWidth = img.naturalWidth;
    state.imageHeight = img.naturalHeight;
    state.restoredBlob = null;
    state.restoredUrl = null;

    // Update UI metadata.
    els.imageFormatTag.textContent = fmtTag;
    els.metricResolution.textContent = `${img.naturalWidth} × ${img.naturalHeight}`;
    els.imageFilename.textContent = filename;
    els.imageFilename.title = filename;

    els.dropzone.hidden = true;
    els.newImageBtn.hidden = false;
    els.modeSwitch.hidden = true;
    els.resultActions.hidden = true;
    els.runStatsSection.hidden = true;

    // Suggest a sensible initial brush size relative to image width.
    const suggestedBrush = Math.max(12, Math.min(96, Math.round(img.naturalWidth * 0.03)));
    els.brushSizeInput.value = suggestedBrush;
    els.brushSizeVal.textContent = `${suggestedBrush} px`;
    canvasCtrl.setBrushSize(suggestedBrush);

    setViewMode("edit");
    canvasCtrl.loadImage(img);
  }

  async function handleFileSelected(file) {
    if (!file) return;
    try {
      validateFileClientSide(file);
    } catch (err) {
      showToast(err.message, "error");
      return;
    }
    await openImageBlob(file, file.name || "uploaded.png", formatTagFromFile(file));
  }

  async function loadDemoPhoto() {
    try {
      const res = await fetch("/static/sample.jpg");
      if (!res.ok) throw new Error("Demo photo unavailable.");
      const blob = await res.blob();
      await openImageBlob(blob, "harbor-timestamp-demo.jpg", "JPG");
      showToast("Paint over the timestamp in the bottom-right corner and click Remove & Restore.", "info", 5200);
    } catch (err) {
      showToast(`Could not load demo photo: ${err.message}`, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // View Mode Switching (Edit / Split Slider / Side-by-Side)
  // ---------------------------------------------------------------------------

  function setViewMode(mode) {
    state.viewMode = mode;

    els.editorStage.hidden = mode !== "edit";
    els.sliderStage.hidden = mode !== "slider";
    els.sideStage.hidden = mode !== "side";

    for (const btn of [els.viewEditBtn, els.viewSliderBtn, els.viewSideBtn]) {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    }

    if (mode !== "edit") {
      els.brushCursor.hidden = true;
    } else if (canvasCtrl.hasImage) {
      requestAnimationFrame(() => canvasCtrl.fitToViewport());
    }
  }

  // ---------------------------------------------------------------------------
  // OpenCV Dilation Boundary Preview
  // ---------------------------------------------------------------------------

  function scheduleDilationPreview() {
    if (!els.previewDilationToggle.checked || !state.hasMask || !state.originalBlob) {
      canvasCtrl.clearDilationPreview();
      return;
    }
    clearTimeout(state.dilationDebounceTimer);
    state.dilationDebounceTimer = setTimeout(fetchDilationPreview, 180);
  }

  async function fetchDilationPreview() {
    if (!els.previewDilationToggle.checked || !state.hasMask) {
      canvasCtrl.clearDilationPreview();
      return;
    }
    try {
      const maskBlob = await canvasCtrl.exportBinaryMaskBlob();
      const form = new FormData();
      form.append("mask", maskBlob, "mask.png");
      form.append("width", String(state.imageWidth));
      form.append("height", String(state.imageHeight));
      form.append("dilation_px", els.dilationInput.value);

      const res = await fetch("/api/mask/preview-dilation", {
        method: "POST",
        body: form,
      });
      if (!res.ok) return;

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      try {
        const img = await loadImageElement(url);
        if (els.previewDilationToggle.checked) {
          canvasCtrl.drawDilationPreview(img);
        }
      } finally {
        URL.revokeObjectURL(url);
      }
    } catch {
      // Non-fatal preview error.
    }
  }

  // ---------------------------------------------------------------------------
  // LaMa Inpainting Request
  // ---------------------------------------------------------------------------

  async function runRestoration() {
    if (!state.originalBlob || !state.hasMask || state.isProcessing) return;

    state.isProcessing = true;
    els.restoreBtn.disabled = true;
    els.processingOverlay.hidden = false;

    const modelState = els.modelStatusBtn.dataset.state;
    els.processingTitle.textContent =
      modelState === "ready" ? "Restoring image…" : "Loading LaMa & restoring…";
    els.processingSub.textContent =
      modelState === "ready"
        ? `Dilating mask (${els.dilationInput.value}px) and reconstructing background.`
        : "First run downloads big-lama.pt (~200 MB) and caches it locally.";

    try {
      const maskBlob = await canvasCtrl.exportBinaryMaskBlob();
      const form = new FormData();
      form.append("image", state.originalBlob, `${state.originalName}.${state.originalFormat.toLowerCase()}`);
      form.append("mask", maskBlob, "mask.png");
      form.append("dilation_px", els.dilationInput.value);
      form.append("feather_px", els.featherInput.value);
      form.append("smart_crop", els.smartCropToggle.checked ? "true" : "false");

      const res = await fetch("/api/inpaint", {
        method: "POST",
        body: form,
      });

      if (!res.ok) {
        let detail = `Server error (${res.status})`;
        try {
          const payload = await res.json();
          if (payload.detail) detail = payload.detail;
        } catch {
          // Use fallback message.
        }
        throw new Error(detail);
      }

      const restoredBlob = await res.blob();
      if (state.restoredUrl) URL.revokeObjectURL(state.restoredUrl);
      state.restoredBlob = restoredBlob;
      state.restoredUrl = URL.createObjectURL(restoredBlob);

      // Update comparison views.
      els.compareBeforeImg.src = state.originalUrl;
      els.compareAfterImg.src = state.restoredUrl;
      els.sideBeforeImg.src = state.originalUrl;
      els.sideAfterImg.src = state.restoredUrl;
      setSplitPercent(50);

      // Populate diagnostics.
      const procMs = Number(res.headers.get("X-Processing-Ms") || 0);
      const rawCov = res.headers.get("X-Mask-Coverage-Raw") || "0";
      const dilCov = res.headers.get("X-Mask-Coverage-Dilated") || "0";
      const smartCropUsed = res.headers.get("X-Smart-Crop") === "true";
      const outW = res.headers.get("X-Image-Width") || state.imageWidth;
      const outH = res.headers.get("X-Image-Height") || state.imageHeight;
      const device = (res.headers.get("X-Device") || "cpu").toUpperCase();

      els.statDevice.textContent = device;
      els.statTime.textContent = procMs >= 1000 ? `${(procMs / 1000).toFixed(2)} s` : `${Math.round(procMs)} ms`;
      els.statCoverage.textContent = `${rawCov}% → ${dilCov}%`;
      els.statMode.textContent = smartCropUsed ? "Smart ROI (1:1)" : "Full Frame";
      els.statOutput.textContent = `${outW} × ${outH} PNG`;

      els.modeSwitch.hidden = false;
      els.resultActions.hidden = false;
      els.runStatsSection.hidden = false;

      setViewMode("slider");
      refreshModelStatus();
      showToast("Image restored seamlessly at full resolution.", "success");
    } catch (err) {
      showToast(err.message || "Inpainting failed.", "error", 6000);
      refreshModelStatus();
    } finally {
      state.isProcessing = false;
      els.processingOverlay.hidden = true;
      els.restoreBtn.disabled = !state.originalBlob || !state.hasMask;
    }
  }

  // ---------------------------------------------------------------------------
  // Before / After Comparison Slider
  // ---------------------------------------------------------------------------

  function setSplitPercent(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    state.splitPercent = clamped;
    els.compareBeforeWrap.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    els.compareDivider.style.left = `${clamped}%`;
    els.compareDivider.setAttribute("aria-valuenow", String(Math.round(clamped)));
  }

  function bindComparisonSlider() {
    let dragging = false;

    const updateFromClientX = (clientX) => {
      const rect = els.compareFrame.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSplitPercent(pct);
    };

    els.compareFrame.addEventListener("pointerdown", (e) => {
      dragging = true;
      els.compareFrame.setPointerCapture?.(e.pointerId);
      updateFromClientX(e.clientX);
    });

    els.compareFrame.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });

    window.addEventListener("pointerup", () => {
      dragging = false;
    });

    els.compareDivider.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSplitPercent(state.splitPercent - (e.shiftKey ? 10 : 2));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSplitPercent(state.splitPercent + (e.shiftKey ? 10 : 2));
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Download & Iterative Editing
  // ---------------------------------------------------------------------------

  function downloadLosslessPng() {
    if (!state.restoredUrl) return;
    const a = document.createElement("a");
    a.href = state.restoredUrl;
    a.download = `${state.originalName}-restored.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  async function applyResultAndContinue() {
    if (!state.restoredBlob) return;
    await openImageBlob(state.restoredBlob, `${state.originalName}-restored.png`, "PNG");
    showToast("Loaded restored image for another cleanup pass.");
  }

  // ---------------------------------------------------------------------------
  // Wire UI Events & Shortcuts
  // ---------------------------------------------------------------------------

  function bindEvents() {
    // Upload triggers
    els.browseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      els.fileInput.click();
    });
    els.loadSampleBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      loadDemoPhoto();
    });
    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });
    els.newImageBtn.addEventListener("click", () => els.fileInput.click());
    els.fileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) handleFileSelected(file);
      els.fileInput.value = "";
    });

    // Drag & Drop
    let dragDepth = 0;
    els.viewport.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragDepth++;
      els.viewport.classList.add("drag-over");
    });
    els.viewport.addEventListener("dragover", (e) => {
      e.preventDefault();
    });
    els.viewport.addEventListener("dragleave", (e) => {
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) els.viewport.classList.remove("drag-over");
    });
    els.viewport.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      els.viewport.classList.remove("drag-over");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFileSelected(file);
    });

    // Clipboard Paste
    window.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            handleFileSelected(file);
            break;
          }
        }
      }
    });

    // Model status preload
    els.modelStatusBtn.addEventListener("click", triggerModelPreload);

    // View mode switching
    for (const btn of [els.viewEditBtn, els.viewSliderBtn, els.viewSideBtn]) {
      btn.addEventListener("click", () => setViewMode(btn.dataset.mode));
    }

    // Tools
    els.toolBrushBtn.addEventListener("click", () => {
      els.toolBrushBtn.classList.add("active");
      els.toolEraserBtn.classList.remove("active");
      canvasCtrl.setTool("brush");
    });
    els.toolEraserBtn.addEventListener("click", () => {
      els.toolEraserBtn.classList.add("active");
      els.toolBrushBtn.classList.remove("active");
      canvasCtrl.setTool("eraser");
    });

    // Sliders
    els.brushSizeInput.addEventListener("input", () => {
      const v = Number(els.brushSizeInput.value);
      els.brushSizeVal.textContent = `${v} px`;
      canvasCtrl.setBrushSize(v);
    });
    els.maskOpacityInput.addEventListener("input", () => {
      const v = Number(els.maskOpacityInput.value);
      els.maskOpacityVal.textContent = `${v}%`;
      canvasCtrl.setMaskOpacity(v / 100);
    });
    els.dilationInput.addEventListener("input", () => {
      els.dilationVal.textContent = `${els.dilationInput.value} px`;
      scheduleDilationPreview();
    });
    els.featherInput.addEventListener("input", () => {
      els.featherVal.textContent = `${els.featherInput.value} px`;
    });
    els.previewDilationToggle.addEventListener("change", () => {
      if (els.previewDilationToggle.checked) {
        scheduleDilationPreview();
      } else {
        canvasCtrl.clearDilationPreview();
      }
    });

    // Canvas navigation & history
    els.undoBtn.addEventListener("click", () => canvasCtrl.undo());
    els.redoBtn.addEventListener("click", () => canvasCtrl.redo());
    els.clearMaskBtn.addEventListener("click", () => canvasCtrl.clearMask());
    els.zoomInBtn.addEventListener("click", () => canvasCtrl.zoomBy(1.2));
    els.zoomOutBtn.addEventListener("click", () => canvasCtrl.zoomBy(1 / 1.2));
    els.zoomFitBtn.addEventListener("click", () => canvasCtrl.fitToViewport());
    els.zoomActualBtn.addEventListener("click", () => canvasCtrl.setActualSize());

    // Actions
    els.restoreBtn.addEventListener("click", runRestoration);
    els.downloadBtn.addEventListener("click", downloadLosslessPng);
    els.applyAndContinueBtn.addEventListener("click", applyResultAndContinue);

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" && e.target.type !== "range") return;

      if (e.code === "Space" && state.viewMode === "edit" && canvasCtrl.hasImage) {
        e.preventDefault();
        canvasCtrl.setSpaceHeld(true);
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        if (state.viewMode !== "edit") return;
        e.preventDefault();
        if (e.shiftKey) canvasCtrl.redo();
        else canvasCtrl.undo();
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "y") {
        if (state.viewMode !== "edit") return;
        e.preventDefault();
        canvasCtrl.redo();
      } else if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        runRestoration();
      } else if (!e.metaKey && !e.ctrlKey && !e.altKey) {
        const key = e.key.toLowerCase();
        if (key === "b") els.toolBrushBtn.click();
        else if (key === "e") els.toolEraserBtn.click();
        else if (key === "[") {
          const next = Math.max(4, Number(els.brushSizeInput.value) - 6);
          els.brushSizeInput.value = String(next);
          els.brushSizeVal.textContent = `${next} px`;
          canvasCtrl.setBrushSize(next);
        } else if (key === "]") {
          const next = Math.min(180, Number(els.brushSizeInput.value) + 6);
          els.brushSizeInput.value = String(next);
          els.brushSizeVal.textContent = `${next} px`;
          canvasCtrl.setBrushSize(next);
        } else if (key === "0" && state.viewMode === "edit") {
          canvasCtrl.fitToViewport();
        }
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        canvasCtrl.setSpaceHeld(false);
      }
    });

    bindComparisonSlider();
  }

  // Initialize
  bindEvents();
  loadBackendConfig();
  refreshModelStatus();
})();

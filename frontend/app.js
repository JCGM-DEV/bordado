(() => {
  const HOOPS = {
    "50x50": { id: "50x50", width_mm: 50, height_mm: 50 },
    "100x40": { id: "100x40", width_mm: 100, height_mm: 40 },
    "40x100": { id: "40x100", width_mm: 40, height_mm: 100 },
    "100x100": { id: "100x100", width_mm: 100, height_mm: 100 },
    "110x110": { id: "110x110", width_mm: 110, height_mm: 110 },
    "126x110": { id: "126x110", width_mm: 126, height_mm: 110 },
    "110x126": { id: "110x126", width_mm: 110, height_mm: 126 },
    "140x140": { id: "140x140", width_mm: 140, height_mm: 140 },
    "140x200": { id: "140x200", width_mm: 140, height_mm: 200 },
    "200x140": { id: "200x140", width_mm: 200, height_mm: 140 },
    "170x200": { id: "170x200", width_mm: 170, height_mm: 200 },
    "200x170": { id: "200x170", width_mm: 200, height_mm: 170 },
    "200x200": { id: "200x200", width_mm: 200, height_mm: 200 },
    "200x280": { id: "200x280", width_mm: 200, height_mm: 280 },
    "280x200": { id: "280x200", width_mm: 280, height_mm: 200 },
    "230x300": { id: "230x300", width_mm: 230, height_mm: 300 },
  };

  const state = {
    sessionId: null,
    filename: null,
    aspectRatio: 1.0,
    baseWidthMm: 80.0,
    baseHeightMm: 80.0,
    colors: [],
    palette: [],
    layerConfigs: [],
    layerOrderTouched: false,
    previewImg: null,
    stitchPlan: null,
    stitchSegments: [], // flattened STITCH / JUMP segments for fast drawing & simulation
    totalStitches: 0,
    view: {
      pxPerMm: 4.0,
      offsetX: 0,
      offsetY: 0,
      dragging: false,
      dragStartX: 0,
      dragStartY: 0,
      origOffsetX: 0,
      origOffsetY: 0,
    },
    resizeDrag: {
      active: false,
      corner: null,
      previewW: 0,
      previewH: 0,
    },
    sim: {
      playing: false,
      currentIdx: 0,
      rafId: null,
      lastFrameTs: 0,
    },
    trueView: false,
    fabricBg: "linen",
    textAlign: "center",
    editMode: "none", // "none" | "move" | "pick" | "box_erase"
    moveScope: "all", // "all" | "layer"
    designOffsetX: 0.0,
    designOffsetY: 0.0,
    moveDrag: { active: false, scope: "all", layerId: null, colorIdx: -1, startX: 0, startY: 0, dxMm: 0, dyMm: 0 },
    selectedObjectId: null,
    hoveredObjectId: null,
    objectOverrides: {},
    editHistory: [],
    boxDrag: { active: false, x0: 0, y0: 0, x1: 0, y1: 0 },
    showAdvisor: true,
    activeDiagIdx: 0,
  };

  // DOM Elements
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const fileBadge = document.getElementById("fileBadge");
  const btnSample = document.getElementById("btnSample");
  const inputWidthMm = document.getElementById("inputWidthMm");
  const inputHeightMm = document.getElementById("inputHeightMm");
  const chkLockAspect = document.getElementById("chkLockAspect");
  const sliderScalePct = document.getElementById("sliderScalePct");
  const valScalePct = document.getElementById("valScalePct");
  const btnScaleDown = document.getElementById("btnScaleDown");
  const btnScaleUp = document.getElementById("btnScaleUp");
  const selectHoop = document.getElementById("selectHoop");
  const selectStitchMode = document.getElementById("selectStitchMode");

  const chkAutoColors = document.getElementById("chkAutoColors");
  const sliderColors = document.getElementById("sliderColors");
  const valColors = document.getElementById("valColors");
  const sliderDensity = document.getElementById("sliderDensity");
  const valDensity = document.getElementById("valDensity");
  const sliderPullComp = document.getElementById("sliderPullComp");
  const valPullComp = document.getElementById("valPullComp");
  const sliderTrimDist = document.getElementById("sliderTrimDist");
  const sliderMinArea = document.getElementById("sliderMinArea");
  const valMinArea = document.getElementById("valMinArea");
  const valTrimDist = document.getElementById("valTrimDist");
  const sliderAngle = document.getElementById("sliderAngle");
  const valAngle = document.getElementById("valAngle");
  const sliderStitchLen = document.getElementById("sliderStitchLen");
  const valStitchLen = document.getElementById("valStitchLen");

  const chkUnderlay = document.getElementById("chkUnderlay");
  const chkRemoveWhiteBg = document.getElementById("chkRemoveWhiteBg");
  const chkContour = document.getElementById("chkContour");
  const contourOptions = document.getElementById("contourOptions");
  const selectContourType = document.getElementById("selectContourType");
  const satinWidthGroup = document.getElementById("satinWidthGroup");
  const sliderSatinWidth = document.getElementById("sliderSatinWidth");
  const valSatinWidth = document.getElementById("valSatinWidth");

  const colorList = document.getElementById("colorList");
  const colorCountHint = document.getElementById("colorCountHint");
  const btnDigitize = document.getElementById("btnDigitize");

  const inputText = document.getElementById("inputText");
  const selectFont = document.getElementById("selectFont");
  const fontUploadInput = document.getElementById("fontUploadInput");
  const btnUploadFont = document.getElementById("btnUploadFont");
  const alignButtons = Array.from(document.querySelectorAll(".align-btn[data-align]"));
  const selectTextLayout = document.getElementById("selectTextLayout");
  const selectTextFrame = document.getElementById("selectTextFrame");
  const inputTextHeightMm = document.getElementById("inputTextHeightMm");
  const inputTextSpacingMm = document.getElementById("inputTextSpacingMm");
  const inputTextScaleX = document.getElementById("inputTextScaleX");
  const inputTextScaleY = document.getElementById("inputTextScaleY");
  const sliderTextRotation = document.getElementById("sliderTextRotation");
  const valTextRotation = document.getElementById("valTextRotation");
  const btnRotMinus90 = document.getElementById("btnRotMinus90");
  const btnRotZero = document.getElementById("btnRotZero");
  const btnRotPlus90 = document.getElementById("btnRotPlus90");
  const selectTextThread = document.getElementById("selectTextThread");
  const selectTextStitchMode = document.getElementById("selectTextStitchMode");
  const inputTextOffsetX = document.getElementById("inputTextOffsetX");
  const inputTextOffsetY = document.getElementById("inputTextOffsetY");
  const btnCreateText = document.getElementById("btnCreateText");
  const btnAppendText = document.getElementById("btnAppendText");

  const canvasStage = document.getElementById("canvasStage");
  const canvas = document.getElementById("stitchCanvas");
  const ctx = canvas.getContext("2d");
  const canvasEmptyState = document.getElementById("canvasEmptyState");
  const btnZoomIn = document.getElementById("btnZoomIn");
  const btnZoomOut = document.getElementById("btnZoomOut");
  const btnResetView = document.getElementById("btnResetView");
  const zoomLabel = document.getElementById("zoomLabel");
  const btnTrueView = document.getElementById("btnTrueView");
  const selectFabricBg = document.getElementById("selectFabricBg");
  const chkShowGrid = document.getElementById("chkShowGrid");
  const chkShowResizeBox = document.getElementById("chkShowResizeBox");
  const chkShowJumps = document.getElementById("chkShowJumps");
  const chkShowSourceBg = document.getElementById("chkShowSourceBg");

  const btnMoveDesign = document.getElementById("btnMoveDesign");
  const moveModeBar = document.getElementById("moveModeBar");
  const btnMoveAll = document.getElementById("btnMoveAll");
  const btnMoveLayer = document.getElementById("btnMoveLayer");
  const inputMoveX = document.getElementById("inputMoveX");
  const inputMoveY = document.getElementById("inputMoveY");
  const btnMoveCenter = document.getElementById("btnMoveCenter");
  const btnMoveClose = document.getElementById("btnMoveClose");

  const btnEditObjects = document.getElementById("btnEditObjects");
  const btnBoxErase = document.getElementById("btnBoxErase");
  const btnAdvisor = document.getElementById("btnAdvisor");
  const advisorBadge = document.getElementById("advisorBadge");
  const btnManualGuide = document.getElementById("btnManualGuide");
  const manualGuidePanel = document.getElementById("manualGuidePanel");
  const btnMgClose = document.getElementById("btnMgClose");
  const btnUndoEdit = document.getElementById("btnUndoEdit");
  const btnResetEdits = document.getElementById("btnResetEdits");

  const pieceInspector = document.getElementById("pieceInspector");
  const piSwatch = document.getElementById("piSwatch");
  const piTitle = document.getElementById("piTitle");
  const piSub = document.getElementById("piSub");
  const btnPiClose = document.getElementById("btnPiClose");
  const piMode = document.getElementById("piMode");
  const piAnglePreset = document.getElementById("piAnglePreset");
  const piDensity = document.getElementById("piDensity");
  const piPull = document.getElementById("piPull");
  const piUnderlay = document.getElementById("piUnderlay");
  const btnPiDelete = document.getElementById("btnPiDelete");
  const btnPiReset = document.getElementById("btnPiReset");

  const advisorBubble = document.getElementById("advisorBubble");
  const abTail = document.getElementById("abTail");
  const abSeverity = document.getElementById("abSeverity");
  const abCounter = document.getElementById("abCounter");
  const abTitle = document.getElementById("abTitle");
  const abMessage = document.getElementById("abMessage");
  const btnAbFix = document.getElementById("btnAbFix");
  const btnAbEdit = document.getElementById("btnAbEdit");
  const btnAbPrev = document.getElementById("btnAbPrev");
  const btnAbNext = document.getElementById("btnAbNext");
  const btnAbClose = document.getElementById("btnAbClose");

  const btnSimPlay = document.getElementById("btnSimPlay");
  const btnSimReset = document.getElementById("btnSimReset");
  const selectSimSpeed = document.getElementById("selectSimSpeed");
  const simScrubber = document.getElementById("simScrubber");
  const simCounterText = document.getElementById("simCounterText");
  const simActiveSwatch = document.getElementById("simActiveSwatch");

  const hoopAlert = document.getElementById("hoopAlert");
  const statStitches = document.getElementById("statStitches");
  const statColorChanges = document.getElementById("statColorChanges");
  const statDimensions = document.getElementById("statDimensions");
  const statTime = document.getElementById("statTime");
  const statJumps = document.getElementById("statJumps");
  const statTrims = document.getElementById("statTrims");
  const statStitchTypes = document.getElementById("statStitchTypes");
  const btnExportJpx = document.getElementById("btnExportJpx");
  const btnExportJef = document.getElementById("btnExportJef");
  const threadSequence = document.getElementById("threadSequence");

  const refJpxInput = document.getElementById("refJpxInput");
  const btnUploadRefJpx = document.getElementById("btnUploadRefJpx");
  const btnClearRefJpx = document.getElementById("btnClearRefJpx");
  const refJpxStatus = document.getElementById("refJpxStatus");

  const globalStatus = document.getElementById("globalStatus");
  const statusText = document.getElementById("statusText");
  const toastEl = document.getElementById("toast");

  let toastTimer = null;
  function showToast(msg, isError = false) {
    toastEl.textContent = msg;
    toastEl.className = isError ? "toast error" : "toast";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.add("hidden");
    }, 3800);
  }

  function setBusy(busy, message) {
    globalStatus.classList.toggle("busy", busy);
    statusText.textContent = message;
  }

  function formatDuration(seconds) {
    if (!Number.isFinite(seconds) || seconds <= 0) return "0 s";
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    if (mins === 0) return `${secs} s`;
    return `${mins} min ${secs} s`;
  }

  let resizeDebounceTimer = null;
  function scheduleRedigitize() {
    if (!state.sessionId) return;
    if (resizeDebounceTimer) clearTimeout(resizeDebounceTimer);
    resizeDebounceTimer = setTimeout(() => {
      runDigitize(true);
    }, 300);
  }

  function syncScaleSliderFromWidth() {
    const w = parseFloat(inputWidthMm.value);
    if (Number.isFinite(w) && state.baseWidthMm > 0) {
      const pct = Math.max(25, Math.min(250, Math.round((w / state.baseWidthMm) * 100)));
      sliderScalePct.value = String(pct);
      valScalePct.textContent = `${pct}%`;
    }
  }

  function updateHeightFromWidth() {
    const w = parseFloat(inputWidthMm.value);
    if (Number.isFinite(w) && w > 0 && chkLockAspect.checked) {
      inputHeightMm.value = (w * state.aspectRatio).toFixed(1);
    }
    syncScaleSliderFromWidth();
  }

  function updateWidthFromHeight() {
    const h = parseFloat(inputHeightMm.value);
    if (Number.isFinite(h) && h > 0 && chkLockAspect.checked && state.aspectRatio > 0) {
      inputWidthMm.value = (h / state.aspectRatio).toFixed(1);
    }
    syncScaleSliderFromWidth();
  }

  function getActiveColorIds() {
    if (state.layerConfigs && state.layerConfigs.length) {
      return state.layerConfigs.filter((lc) => lc.active !== false).map((lc) => lc.id);
    }
    const checks = colorList.querySelectorAll("input[type='checkbox'][data-color-id]");
    const ids = [];
    checks.forEach((chk) => {
      if (chk.checked) ids.push(chk.dataset.colorId);
    });
    return ids;
  }

  function findPaletteEntry(code) {
    const cStr = String(code || "");
    return state.palette.find((p) => String(p.code) === cStr) || null;
  }

  function buildLayerOverridesPayload() {
    if (!state.layerConfigs || !state.layerConfigs.length) return null;
    return state.layerConfigs.map((lc, idx) => ({
      id: lc.id,
      active: lc.active !== false,
      order: state.layerOrderTouched ? idx : null,
      stitch_mode: lc.stitch_mode || "auto",
      angle_deg: lc.angle_deg === null || lc.angle_deg === undefined ? null : Number(lc.angle_deg),
      thread_code: lc.thread_code || (lc.thread && lc.thread.code) || null,
      offset_x_mm: Number(lc.offset_x_mm || 0),
      offset_y_mm: Number(lc.offset_y_mm || 0),
    }));
  }

  function renderColorList(colors, preserveExisting = false) {
    state.colors = colors;
    if (!preserveExisting) {
      state.layerOrderTouched = false;
      state.layerConfigs = colors.map((c) => ({
        id: c.id,
        active: c.active !== false,
        stitch_mode: "auto",
        angle_deg: null,
        offset_x_mm: 0,
        offset_y_mm: 0,
        thread_code: c.thread.code,
        thread: { ...c.thread },
        area_mm2: c.area_mm2,
        percentage: c.percentage,
        polygon_count: c.polygon_count,
      }));
    } else {
      const byId = new Map(colors.map((c) => [c.id, c]));
      state.layerConfigs = state.layerConfigs
        .filter((lc) => byId.has(lc.id))
        .map((lc) => {
          const fresh = byId.get(lc.id);
          return {
            ...lc,
            area_mm2: fresh.area_mm2,
            percentage: fresh.percentage,
            polygon_count: fresh.polygon_count,
          };
        });
      const existingIds = new Set(state.layerConfigs.map((lc) => lc.id));
      colors.forEach((c) => {
        if (!existingIds.has(c.id)) {
          state.layerConfigs.push({
            id: c.id,
            active: c.active !== false,
            stitch_mode: "auto",
            angle_deg: null,
            thread_code: c.thread.code,
            thread: { ...c.thread },
            area_mm2: c.area_mm2,
            percentage: c.percentage,
            polygon_count: c.polygon_count,
          });
        }
      });
    }

    const total = state.layerConfigs.length;
    colorCountHint.textContent = `${total} hilo${total === 1 ? "" : "s"}`;
    if (!total) {
      colorList.innerHTML = `<div class="empty-hint">No se detectaron regiones bordables.</div>`;
      return;
    }

    colorList.innerHTML = "";
    state.layerConfigs.forEach((lc, idx) => {
      const card = document.createElement("div");
      card.className = "color-card" + (lc.active === false ? " inactive" : "");

      const topRow = document.createElement("div");
      topRow.className = "color-card-top";

      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = lc.active !== false;
      chk.dataset.colorId = lc.id;
      chk.title = "Activar/desactivar esta capa";
      chk.addEventListener("change", () => {
        lc.active = chk.checked;
        card.classList.toggle("inactive", !chk.checked);
        scheduleRedigitize();
      });

      const swatch = document.createElement("span");
      swatch.className = "color-swatch";
      swatch.style.backgroundColor = lc.thread.hex;

      const selThread = document.createElement("select");
      selThread.className = "color-thread-select";
      selThread.title = "Cambiar color de hilo Janome/Elna";
      if (state.palette.length) {
        state.palette.forEach((th) => {
          const opt = document.createElement("option");
          opt.value = th.code;
          opt.textContent = `#${th.code} ${th.name}`;
          if (String(th.code) === String(lc.thread_code)) opt.selected = true;
          selThread.appendChild(opt);
        });
      } else {
        const opt = document.createElement("option");
        opt.value = lc.thread.code;
        opt.textContent = `#${lc.thread.code} ${lc.thread.name}`;
        selThread.appendChild(opt);
      }
      selThread.addEventListener("change", () => {
        lc.thread_code = selThread.value;
        const found = findPaletteEntry(selThread.value);
        if (found) {
          lc.thread = { ...found };
          swatch.style.backgroundColor = found.hex;
        }
        scheduleRedigitize();
      });

      const orderBtns = document.createElement("div");
      orderBtns.className = "color-order-btns";
      const btnUp = document.createElement("button");
      btnUp.type = "button";
      btnUp.className = "layer-order-btn";
      btnUp.textContent = "↑";
      btnUp.title = "Bordar antes";
      btnUp.disabled = idx === 0;
      btnUp.addEventListener("click", () => {
        if (idx <= 0) return;
        const tmp = state.layerConfigs[idx - 1];
        state.layerConfigs[idx - 1] = state.layerConfigs[idx];
        state.layerConfigs[idx] = tmp;
        state.layerOrderTouched = true;
        renderColorList(state.colors, true);
        scheduleRedigitize();
      });
      const btnDown = document.createElement("button");
      btnDown.type = "button";
      btnDown.className = "layer-order-btn";
      btnDown.textContent = "↓";
      btnDown.title = "Bordar después";
      btnDown.disabled = idx === total - 1;
      btnDown.addEventListener("click", () => {
        if (idx >= total - 1) return;
        const tmp = state.layerConfigs[idx + 1];
        state.layerConfigs[idx + 1] = state.layerConfigs[idx];
        state.layerConfigs[idx] = tmp;
        state.layerOrderTouched = true;
        renderColorList(state.colors, true);
        scheduleRedigitize();
      });
      orderBtns.appendChild(btnUp);
      orderBtns.appendChild(btnDown);

      topRow.appendChild(chk);
      topRow.appendChild(swatch);
      topRow.appendChild(selThread);
      topRow.appendChild(orderBtns);

      const ctrlRow = document.createElement("div");
      ctrlRow.className = "color-card-controls";

      const selMode = document.createElement("select");
      selMode.className = "layer-mini-select";
      selMode.title = "Tipo de puntada para este color";
      [
        ["auto", "Auto"],
        ["tatami", "Tatami"],
        ["plumetis", "Plumetís"],
        ["run", "Pespunte 1×"],
        ["triple_run", "Pespunte 3×"],
      ].forEach(([val, lbl]) => {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = lbl;
        if (lc.stitch_mode === val) opt.selected = true;
        selMode.appendChild(opt);
      });
      selMode.addEventListener("change", () => {
        lc.stitch_mode = selMode.value;
        scheduleRedigitize();
      });

      const selAngle = document.createElement("select");
      selAngle.className = "layer-mini-select";
      selAngle.title = "Ángulo de relleno para este color";
      [
        ["auto", "Áng. Auto"],
        ["0", "0°"],
        ["45", "45°"],
        ["90", "90°"],
        ["135", "135°"],
      ].forEach(([val, lbl]) => {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = lbl;
        const curVal = lc.angle_deg === null || lc.angle_deg === undefined ? "auto" : String(lc.angle_deg);
        if (curVal === val) opt.selected = true;
        selAngle.appendChild(opt);
      });
      selAngle.addEventListener("change", () => {
        lc.angle_deg = selAngle.value === "auto" ? null : parseFloat(selAngle.value);
        scheduleRedigitize();
      });

      ctrlRow.appendChild(selMode);
      ctrlRow.appendChild(selAngle);

      const sub = document.createElement("div");
      sub.className = "color-sub";
      sub.textContent = `${lc.area_mm2.toFixed(1)} mm² (${lc.percentage}%) · ${lc.polygon_count} área(s)`;

      card.appendChild(topRow);
      card.appendChild(ctrlRow);
      card.appendChild(sub);
      colorList.appendChild(card);
    });
  }

  async function uploadAndAnalyze(fileObj) {
    if (!fileObj) return;
    stopSimulation();
    selectStitchMode.value = "auto";
    setBusy(true, `Analizando ${fileObj.name}...`);

    const form = new FormData();
    form.append("file", fileObj);
    form.append("target_width_mm", inputWidthMm.value || "80");
    form.append("auto_colors", chkAutoColors.checked ? "true" : "false");
    form.append("num_colors", sliderColors.value);
    form.append("remove_white_bg", chkRemoveWhiteBg.checked ? "true" : "false");

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Error analizando imagen");

      state.sessionId = data.session_id;
      state.filename = data.filename;
      resetManualEditsState();
      state.aspectRatio = data.height_mm / Math.max(0.1, data.width_mm);
      state.baseWidthMm = data.width_mm;
      state.baseHeightMm = data.height_mm;
      inputWidthMm.value = data.width_mm.toFixed(1);
      inputHeightMm.value = data.height_mm.toFixed(1);
      sliderScalePct.value = "100";
      valScalePct.textContent = "100%";
      fileBadge.textContent = `${data.filename} (${data.source_type.toUpperCase()})`;
      fileBadge.classList.remove("hidden");

      syncColorControlFromAnalysis(data);
      renderColorList(data.colors);
      loadPreviewImage(data.preview_data_url);
      btnDigitize.disabled = false;
      btnAppendText.disabled = false;

      // Immediately generate initial embroidery stitch plan
      await runDigitize();
    } catch (err) {
      showToast(err.message, true);
      setBusy(false, "Error al analizar imagen");
    }
  }

  function loadPreviewImage(dataUrl) {
    if (!dataUrl) return;
    const img = new Image();
    img.onload = () => {
      state.previewImg = img;
      drawCanvas();
    };
    img.src = dataUrl;
  }

  function syncColorControlFromAnalysis(data) {
    const detected = (data && data.colors ? data.colors.length : parseInt(sliderColors.value, 10)) || 1;
    const clamped = Math.max(1, Math.min(12, detected));
    sliderColors.value = String(clamped);
    sliderColors.disabled = chkAutoColors.checked;
    valColors.textContent = chkAutoColors.checked ? `Auto (${clamped})` : String(clamped);
  }

  async function reanalyzeColorsOnly() {
    if (!state.sessionId) return;
    setBusy(true, chkAutoColors.checked ? "Detectando hilos automáticamente..." : "Recalculando paleta K-Means...");
    const form = new FormData();
    form.append("session_id", state.sessionId);
    form.append("target_width_mm", inputWidthMm.value || "80");
    form.append("auto_colors", chkAutoColors.checked ? "true" : "false");
    form.append("num_colors", sliderColors.value);
    form.append("remove_white_bg", chkRemoveWhiteBg.checked ? "true" : "false");

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Error recalculando colores");
      state.aspectRatio = data.height_mm / Math.max(0.1, data.width_mm);
      resetManualEditsState();
      updateHeightFromWidth();
      syncColorControlFromAnalysis(data);
      renderColorList(data.colors);
      loadPreviewImage(data.preview_data_url);
      setBusy(false, "Paleta actualizada — pulsa Generar Picaje");
    } catch (err) {
      showToast(err.message, true);
      setBusy(false, "Error recalculando colores");
    }
  }

  async function runDigitize(preserveZoom = false) {
    if (!state.sessionId) return;
    stopSimulation();

    const activeIds = getActiveColorIds();
    if (!activeIds.length) {
      showToast("Activa al menos un color antes de generar el picaje.", true);
      return;
    }

    setBusy(true, "Recalculando picaje Tatami / Plumetís...");
    btnDigitize.disabled = true;

    const payload = {
      session_id: state.sessionId,
      target_width_mm: parseFloat(inputWidthMm.value) || 80,
      target_height_mm: chkLockAspect.checked ? null : (parseFloat(inputHeightMm.value) || 80),
      lock_aspect: chkLockAspect.checked,
      hoop_id: selectHoop.value,
      auto_colors: chkAutoColors.checked,
      num_colors: parseInt(sliderColors.value, 10),
      density_mm: parseFloat(sliderDensity.value),
      stitch_length_mm: parseFloat(sliderStitchLen.value),
      pull_comp_mm: parseFloat(sliderPullComp.value),
      angle_deg: parseFloat(sliderAngle.value),
      underlay_enabled: chkUnderlay.checked,
      add_contour: chkContour.checked,
      contour_type: selectContourType.value,
      satin_width_mm: parseFloat(sliderSatinWidth.value),
      stitch_mode: selectStitchMode.value,
      trim_distance_mm: parseFloat(sliderTrimDist.value) || 3.0,
      min_area_mm2: parseFloat(sliderMinArea.value) || 0.6,
      remove_white_bg: chkRemoveWhiteBg.checked,
      active_color_ids: activeIds,
      layer_overrides: buildLayerOverridesPayload(),
      object_overrides: buildObjectOverridesPayload(),
      design_offset_x_mm: Number(state.designOffsetX || 0),
      design_offset_y_mm: Number(state.designOffsetY || 0),
    };

    try {
      const res = await fetch("/api/digitize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Error generando el picaje");

      if (data.reanalyzed && data.analysis) {
        syncColorControlFromAnalysis(data.analysis);
        renderColorList(data.analysis.colors);
        loadPreviewImage(data.analysis.preview_data_url);
      }

      applyStitchPlan(data.stitch_plan, preserveZoom);
      setBusy(false, `Picaje listo (${data.stitch_plan.stats.total_stitches.toLocaleString()} puntadas)`);
    } catch (err) {
      showToast(err.message, true);
      setBusy(false, "Error al generar picaje");
    } finally {
      btnDigitize.disabled = false;
    }
  }

  async function createOrAppendText(compositionMode) {
    const txt = (inputText.value || "").trim();
    if (!txt) {
      showToast("Escribe el texto o iniciales que deseas bordar.", true);
      inputText.focus();
      return;
    }
    stopSimulation();
    setBusy(true, compositionMode === "append" ? "Añadiendo texto al diseño..." : "Generando texto / monograma...");
    btnCreateText.disabled = true;
    btnAppendText.disabled = true;

    const payload = {
      session_id: state.sessionId,
      text: inputText.value,
      font_id: selectFont.value,
      letter_height_mm: parseFloat(inputTextHeightMm.value) || 22,
      letter_spacing_mm: parseFloat(inputTextSpacingMm.value) || 1.5,
      layout_mode: selectTextLayout.value,
      frame_type: selectTextFrame.value,
      thread_code: selectTextThread.value || "207",
      stitch_mode: selectTextStitchMode.value,
      composition_mode: compositionMode,
      offset_x_mm: parseFloat(inputTextOffsetX.value) || 0,
      offset_y_mm: parseFloat(inputTextOffsetY.value) || 0,
      text_align: state.textAlign || "center",
      rotation_deg: parseFloat(sliderTextRotation.value) || 0,
      scale_x_pct: parseFloat(inputTextScaleX.value) || 100,
      scale_y_pct: parseFloat(inputTextScaleY.value) || 100,
      hoop_id: selectHoop.value,
      density_mm: parseFloat(sliderDensity.value),
      stitch_length_mm: parseFloat(sliderStitchLen.value),
      pull_comp_mm: parseFloat(sliderPullComp.value),
      angle_deg: parseFloat(sliderAngle.value),
      underlay_enabled: chkUnderlay.checked,
      add_contour: chkContour.checked,
      contour_type: selectContourType.value,
      satin_width_mm: parseFloat(sliderSatinWidth.value),
      trim_distance_mm: parseFloat(sliderTrimDist.value) || 3.0,
      min_area_mm2: parseFloat(sliderMinArea.value) || 0.6,
    };

    try {
      const res = await fetch("/api/text-design", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Error generando el texto");

      state.sessionId = data.session_id;
      state.filename = data.filename;
      if (compositionMode === "replace") {
        resetManualEditsState();
        state.designOffsetX = parseFloat(inputTextOffsetX.value) || 0;
        state.designOffsetY = parseFloat(inputTextOffsetY.value) || 0;
      }
      const st = data.stitch_plan.stats;
      state.aspectRatio = st.height_mm / Math.max(0.1, st.width_mm);
      state.baseWidthMm = st.width_mm;
      state.baseHeightMm = st.height_mm;
      sliderScalePct.value = "100";
      valScalePct.textContent = "100%";

      fileBadge.textContent = `${data.filename} (TEXTO)`;
      fileBadge.classList.remove("hidden");

      renderColorList(data.analysis.colors);
      loadPreviewImage(data.analysis.preview_data_url);
      btnDigitize.disabled = false;
      applyStitchPlan(data.stitch_plan, false);
      setBusy(false, `Texto listo (${st.total_stitches.toLocaleString()} puntadas)`);
    } catch (err) {
      showToast(err.message, true);
      setBusy(false, "Error generando texto");
    } finally {
      btnCreateText.disabled = false;
      btnAppendText.disabled = !state.sessionId;
    }
  }

  function applyStitchPlan(plan, preserveZoom = false) {
    state.stitchPlan = plan;
    canvasEmptyState.classList.add("hidden");

    // Precompute stitch segments for ultra-fast Canvas rendering & simulation
    const segments = [];
    const threads = plan.threads || [];
    let prevPos = null;
    let stitchCounter = 0;

    for (const cmd of plan.commands) {
      const cIdx = cmd.color_idx || 0;
      const th = threads[cIdx] || { hex: "#111827", code: "002", name: "Negro" };

      if (cmd.cmd === "STITCH") {
        if (prevPos) {
          stitchCounter += 1;
          segments.push({
            type: "STITCH",
            x1: prevPos.x,
            y1: prevPos.y,
            x2: cmd.x,
            y2: cmd.y,
            color: th.hex,
            colorIdx: cIdx,
            stitchNum: stitchCounter,
          });
        }
        prevPos = { x: cmd.x, y: cmd.y };
      } else if (cmd.cmd === "JUMP") {
        if (prevPos) {
          segments.push({
            type: "JUMP",
            x1: prevPos.x,
            y1: prevPos.y,
            x2: cmd.x,
            y2: cmd.y,
            color: "#f97316",
            colorIdx: cIdx,
            stitchNum: stitchCounter,
          });
        }
        prevPos = { x: cmd.x, y: cmd.y };
      } else if (cmd.cmd === "COLOR_CHANGE" || cmd.cmd === "TRIM") {
        prevPos = null;
      }
    }

    state.stitchSegments = segments;
    state.totalStitches = segments.length;

    // Update simulation scrubber to show complete design initially
    state.sim.currentIdx = segments.length;
    simScrubber.max = String(segments.length);
    simScrubber.value = String(segments.length);
    simScrubber.disabled = segments.length === 0;
    btnSimPlay.disabled = segments.length === 0;
    btnSimReset.disabled = segments.length === 0;
    updateSimCounter();

    // Update right panel stats
    const st = plan.stats;
    statStitches.textContent = st.total_stitches.toLocaleString();
    statColorChanges.textContent = String(st.color_changes);
    statDimensions.textContent = `${st.width_mm.toFixed(1)} × ${st.height_mm.toFixed(1)}`;
    statTime.textContent = formatDuration(st.estimated_seconds);
    statJumps.textContent = String(st.jump_count);
    statTrims.textContent = String(st.trim_count);
    const tCnt = st.tatami_blocks_count || 0;
    const sCnt = st.satin_blocks_count || 0;
    const rCnt = st.run_blocks_count || 0;
    statStitchTypes.textContent = `${tCnt} Tatami · ${sCnt} Plumetís · ${rCnt} Pespunte`;

    updateHoopValidationBanner();
    renderThreadSequence(threads);

    btnExportJpx.disabled = false;
    btnExportJef.disabled = false;
    btnAppendText.disabled = false;
    btnMoveDesign.disabled = false;
    btnEditObjects.disabled = false;
    btnBoxErase.disabled = false;
    btnAdvisor.disabled = false;
    inputMoveX.value = Number(state.designOffsetX || 0).toFixed(1);
    inputMoveY.value = Number(state.designOffsetY || 0).toFixed(1);

    // Validate selected object and advisor index against fresh plan
    const objs = plan.objects || [];
    if (state.selectedObjectId && !objs.some((o) => o.id === state.selectedObjectId)) {
      state.selectedObjectId = null;
    }
    const diags = plan.diagnostics || [];
    if (diags.length === 0) {
      state.activeDiagIdx = null;
    } else if (state.activeDiagIdx === null && !preserveZoom) {
      state.activeDiagIdx = 0;
    } else if (state.activeDiagIdx !== null && state.activeDiagIdx >= diags.length) {
      state.activeDiagIdx = diags.length - 1;
    }
    updateAdvisorBadge();
    syncEditToolbarButtons();

    if (preserveZoom) {
      drawCanvas();
    } else {
      resetViewToFitHoop();
    }
    updatePieceInspector();
    updateAdvisorBubble();
  }

  function updateHoopValidationBanner() {
    const hoop = HOOPS[selectHoop.value] || HOOPS["140x200"];
    if (!state.stitchPlan) {
      hoopAlert.className = "hoop-badge hoop-neutral";
      hoopAlert.textContent = `Bastidor seleccionado: ${hoop.width_mm} × ${hoop.height_mm} mm`;
      return;
    }

    const st = state.stitchPlan.stats;
    const bb = st.bbox_mm || { min_x: -st.width_mm * 0.5, min_y: -st.height_mm * 0.5, max_x: st.width_mm * 0.5, max_y: st.height_mm * 0.5 };
    const halfW = hoop.width_mm * 0.5 + 1e-6;
    const halfH = hoop.height_mm * 0.5 + 1e-6;
    const fits = bb.min_x >= -halfW && bb.max_x <= halfW && bb.min_y >= -halfH && bb.max_y <= halfH;
    const cx = Number(st.center_x_mm || 0);
    const cy = Number(st.center_y_mm || 0);
    if (fits) {
      hoopAlert.className = "hoop-badge hoop-ok";
      const posTxt = Math.abs(cx) < 0.1 && Math.abs(cy) < 0.1 ? "centrado en 0, 0" : `pos: ${cx.toFixed(1)}, ${cy.toFixed(1)} mm`;
      hoopAlert.textContent = `✓ Dentro del bastidor ${hoop.width_mm} × ${hoop.height_mm} mm (${posTxt})`;
    } else {
      hoopAlert.className = "hoop-badge hoop-error";
      hoopAlert.textContent = `⚠ ALERTA: El diseño (${st.width_mm.toFixed(1)}×${st.height_mm.toFixed(1)} mm) se sale del bastidor ${hoop.width_mm}×${hoop.height_mm} mm.`;
    }
  }

  function renderThreadSequence(threads) {
    if (!threads.length) {
      threadSequence.innerHTML = `<div class="empty-hint">Sin hilos activos.</div>`;
      return;
    }
    threadSequence.innerHTML = "";
    threads.forEach((th, idx) => {
      const div = document.createElement("div");
      div.className = "thread-item";
      const types = [];
      if ((th.tatami_blocks || 0) > 0) types.push("Tatami");
      if ((th.satin_blocks || 0) > 0) types.push("Plumetís");
      if ((th.run_blocks || 0) > 0) types.push("Pespunte");
      const typeLabel = types.length ? ` · ${types.join(" + ")}` : "";
      div.innerHTML = `
        <span class="thread-order">${idx + 1}.</span>
        <span class="color-swatch" style="background:${th.hex}; width:16px; height:16px;"></span>
        <div class="color-info">
          <div class="color-title">#${th.code} ${th.name}</div>
          <div class="color-sub">${th.stitch_count.toLocaleString()} puntadas${typeLabel}</div>
        </div>
      `;
      threadSequence.appendChild(div);
    });
  }

  // Canvas & Coordinate Rendering
  function resizeCanvas() {
    const rect = canvasStage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawCanvas();
  }

  function resetViewToFitHoop() {
    const rect = canvasStage.getBoundingClientRect();
    const hoop = HOOPS[selectHoop.value] || HOOPS["140x200"];
    const pad = 48;
    const scaleX = (rect.width - pad * 2) / hoop.width_mm;
    const scaleY = (rect.height - pad * 2) / hoop.height_mm;
    state.view.pxPerMm = Math.max(1.5, Math.min(20, Math.min(scaleX, scaleY)));
    state.view.offsetX = rect.width * 0.5;
    state.view.offsetY = rect.height * 0.5;
    updateZoomLabel();
    drawCanvas();
  }

  function updateZoomLabel() {
    const pct = Math.round((state.view.pxPerMm / 4.0) * 100);
    zoomLabel.textContent = `${pct}%`;
  }

  const FABRIC_THEMES = {
    linen: { base: "#f3f0e8", warp: "#e5dfd2", weft: "#faf8f3", rib: "rgba(120,108,88,0.09)", dark: false },
    cream: { base: "#efe4cf", warp: "#dfd0b4", weft: "#f7efde", rib: "rgba(115,92,62,0.10)", dark: false },
    denim: { base: "#283d5b", warp: "#355178", weft: "#1d2d44", rib: "rgba(255,255,255,0.07)", dark: true },
    black: { base: "#1b1f26", warp: "#272d37", weft: "#12151a", rib: "rgba(255,255,255,0.06)", dark: true },
  };
  const fabricPatternCache = {};
  const threadSpriteCache = {};

  function getFabricPattern(key) {
    if (fabricPatternCache[key]) return fabricPatternCache[key];
    const theme = FABRIC_THEMES[key] || FABRIC_THEMES.linen;
    const size = 64;
    const tile = document.createElement("canvas");
    tile.width = size;
    tile.height = size;
    const tctx = tile.getContext("2d");
    tctx.fillStyle = theme.base;
    tctx.fillRect(0, 0, size, size);

    // Subtle woven yarn basket/twill interlacing (64x64 procedural cloth texture)
    if (key === "denim") {
      tctx.fillStyle = theme.weft;
      for (let y = 0; y < size; y += 4) {
        tctx.fillRect(0, y, size, 1.5);
      }
      tctx.strokeStyle = theme.warp;
      tctx.lineWidth = 1.4;
      tctx.beginPath();
      for (let i = -size; i < size * 2; i += 5) {
        tctx.moveTo(i, 0);
        tctx.lineTo(i + size, size);
      }
      tctx.stroke();
      tctx.strokeStyle = theme.rib;
      tctx.lineWidth = 0.8;
      tctx.beginPath();
      for (let i = -size + 2; i < size * 2; i += 5) {
        tctx.moveTo(i, 0);
        tctx.lineTo(i + size, size);
      }
      tctx.stroke();
    } else {
      const pitch = 4;
      for (let y = 0; y < size; y += pitch) {
        tctx.fillStyle = (y / pitch) % 2 === 0 ? theme.weft : theme.warp;
        tctx.globalAlpha = 0.55;
        tctx.fillRect(0, y, size, 2);
      }
      for (let x = 0; x < size; x += pitch) {
        for (let y = 0; y < size; y += pitch) {
          const over = ((x / pitch + y / pitch) & 1) === 0;
          tctx.fillStyle = over ? theme.weft : theme.warp;
          tctx.globalAlpha = over ? 0.65 : 0.48;
          tctx.fillRect(x, y, 2.2, 2.2);
          tctx.fillStyle = theme.rib;
          tctx.globalAlpha = 0.7;
          tctx.fillRect(x + 2.2, y + 2.2, 1, 1);
        }
      }
      tctx.globalAlpha = 1.0;
    }

    // Fine organic slub micro-speckles so flat fabric reads as physical cloth
    let seed = key.charCodeAt(0) * 131 + 17;
    for (let n = 0; n < 90; n++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const sx = seed % size;
      const sy = (seed >>> 8) % size;
      tctx.fillStyle = (n & 1) === 0 ? theme.rib : "rgba(255,255,255,0.08)";
      tctx.fillRect(sx, sy, 1.5, 1);
    }

    const pat = ctx.createPattern(tile, "repeat");
    fabricPatternCache[key] = pat;
    return pat;
  }

  function hexToRgb(hex) {
    const clean = (hex || "#111827").replace("#", "");
    const num = parseInt(clean.length === 3 ? clean.replace(/(.)/g, "$1$1") : clean, 16);
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }

  function shadeRgb(rgb, delta) {
    const r = Math.max(0, Math.min(255, Math.round(rgb[0] + delta)));
    const g = Math.max(0, Math.min(255, Math.round(rgb[1] + delta)));
    const b = Math.max(0, Math.min(255, Math.round(rgb[2] + delta)));
    return `rgb(${r},${g},${b})`;
  }

  function mixRgb(rgb1, rgb2, t) {
    const k = Math.max(0, Math.min(1, t));
    const r = Math.round(rgb1[0] + (rgb2[0] - rgb1[0]) * k);
    const g = Math.round(rgb1[1] + (rgb2[1] - rgb1[1]) * k);
    const b = Math.round(rgb1[2] + (rgb2[2] - rgb1[2]) * k);
    return `rgb(${r},${g},${b})`;
  }

  function getThreadSprite(hexColor, bin, isShort = false) {
    const key = `${hexColor}_${bin}_${isShort ? "s" : "l"}`;
    if (threadSpriteCache[key]) return threadSpriteCache[key];

    const W = isShort ? 40 : 128;
    const H = 32;
    const sp = document.createElement("canvas");
    sp.width = W;
    sp.height = H;
    const sctx = sp.getContext("2d");

    const base = hexToRgb(hexColor);
    const lum = 0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2];
    const darkAtten = lum < 80 ? 0.22 + 0.78 * (lum / 80) : 1.0;
    const tSheen = bin / 11; // 0 (shadowed) .. 1 (direct specular sheen)
    const brightFactor = (tSheen - 0.35) * 34 * darkAtten;

    // Helper: draw full-diameter parallel cylindrical capsule (hemispherical caps at x=1 and x=W-1)
    const traceCapsule = (padY) => {
      const top = padY;
      const bot = H - padY;
      const r = Math.max(2.0, (bot - top) * 0.5);
      const midY = H * 0.5;
      const xL = 1 + r;
      const xR = W - 1 - r;
      sctx.beginPath();
      sctx.arc(xL, midY, r, Math.PI * 0.5, Math.PI * 1.5);
      sctx.lineTo(xR, top);
      sctx.arc(xR, midY, r, -Math.PI * 0.5, Math.PI * 0.5);
      sctx.closePath();
    };

    // 1. Subtle contact-occlusion outline so adjacent satin threads visibly separate without gaps
    sctx.save();
    traceCapsule(isShort ? 1.6 : 0.8);
    sctx.fillStyle = shadeRgb(base, isShort ? -40 : -68);
    sctx.fill();
    sctx.clip();

    // 2. Full 3D cylindrical cross-section gradient (-Y lit side at top, +Y shadowed belly at bottom)
    const cylGrad = sctx.createLinearGradient(0, 2, 0, H - 2);
    cylGrad.addColorStop(0.00, shadeRgb(base, -50));
    cylGrad.addColorStop(0.14, shadeRgb(base, -10 + brightFactor * 0.5));
    cylGrad.addColorStop(0.32, mixRgb(base, [255, 255, 255], (0.16 + tSheen * 0.34) * darkAtten));
    cylGrad.addColorStop(0.54, shadeRgb(base, Math.round(brightFactor * 0.35)));
    cylGrad.addColorStop(0.82, shadeRgb(base, -28));
    cylGrad.addColorStop(1.00, shadeRgb(base, -62));

    traceCapsule(2.0);
    sctx.fillStyle = cylGrad;
    sctx.fill();

    // 3. Diagonal 2-ply helical filament twist striations (~28 deg across thread body)
    sctx.lineWidth = isShort ? 1.8 : 2.4;
    const twistStep = isShort ? 18 : 11;
    const twistShadow = isShort ? "rgba(0, 0, 0, 0.08)" : "rgba(0, 0, 0, 0.16)";
    const twistLightA = isShort
      ? ((0.05 + tSheen * 0.08) * darkAtten).toFixed(2)
      : ((0.10 + tSheen * 0.18) * darkAtten).toFixed(2);
    for (let x = -24; x < W + 24; x += twistStep) {
      sctx.strokeStyle = twistShadow;
      sctx.beginPath();
      sctx.moveTo(x, 2);
      sctx.lineTo(x + 15, H - 2);
      sctx.stroke();

      sctx.strokeStyle = `rgba(255, 255, 255, ${twistLightA})`;
      sctx.beginPath();
      sctx.moveTo(x + 4.5, 2);
      sctx.lineTo(x + 19.5, H - 2);
      sctx.stroke();
    }

    // 4. Crisp trilobal rayon specular ridge along upper lit flank, fading toward needle holes
    const specGrad = sctx.createLinearGradient(0, 0, W, 0);
    const peakA = ((0.14 + tSheen * 0.42) * darkAtten).toFixed(2);
    specGrad.addColorStop(0.00, "rgba(255, 255, 255, 0.0)");
    specGrad.addColorStop(0.14, `rgba(255, 255, 255, ${((0.08 + tSheen * 0.25) * darkAtten).toFixed(2)})`);
    specGrad.addColorStop(0.50, `rgba(255, 255, 255, ${peakA})`);
    specGrad.addColorStop(0.86, `rgba(255, 255, 255, ${((0.08 + tSheen * 0.25) * darkAtten).toFixed(2)})`);
    specGrad.addColorStop(1.00, "rgba(255, 255, 255, 0.0)");
    sctx.fillStyle = specGrad;
    sctx.fillRect(4, H * 0.24, W - 8, H * 0.19);

    sctx.restore();
    threadSpriteCache[key] = sp;
    return sp;
  }

  function drawCanvas() {
    const rect = canvasStage.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);

    const { pxPerMm, offsetX, offsetY } = state.view;
    const toScreenX = (xMm) => offsetX + xMm * pxPerMm;
    const toScreenY = (yMm) => offsetY + yMm * pxPerMm;
    const isTrueView = state.trueView;
    const fabricTheme = FABRIC_THEMES[state.fabricBg] || FABRIC_THEMES.linen;

    if (isTrueView) {
      ctx.save();
      ctx.fillStyle = getFabricPattern(state.fabricBg) || fabricTheme.base;
      ctx.fillRect(0, 0, W, H);
      // Soft ambient lighting vignette across the hooped fabric
      const vGrad = ctx.createRadialGradient(
        offsetX - W * 0.08,
        offsetY - H * 0.08,
        Math.min(W, H) * 0.12,
        offsetX,
        offsetY,
        Math.max(W, H) * 0.72
      );
      vGrad.addColorStop(0, "rgba(255, 255, 255, 0.08)");
      vGrad.addColorStop(0.65, "rgba(0, 0, 0, 0.0)");
      vGrad.addColorStop(1, fabricTheme.dark ? "rgba(0, 0, 0, 0.34)" : "rgba(15, 23, 42, 0.14)");
      ctx.fillStyle = vGrad;
      ctx.fillRect(0, 0, W, H);
      ctx.restore();
    }

    // 1. Millimeter Grid (hidden in TrueView unless user explicitly enables or in normal view)
    if (chkShowGrid.checked && !isTrueView) {
      const minXMm = -offsetX / pxPerMm;
      const maxXMm = (W - offsetX) / pxPerMm;
      const minYMm = -offsetY / pxPerMm;
      const maxYMm = (H - offsetY) / pxPerMm;

      if (pxPerMm >= 4.0) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let x = Math.floor(minXMm); x <= Math.ceil(maxXMm); x += 1) {
          if (x % 10 === 0) continue;
          const sx = toScreenX(x);
          ctx.moveTo(sx, 0);
          ctx.lineTo(sx, H);
        }
        for (let y = Math.floor(minYMm); y <= Math.ceil(maxYMm); y += 1) {
          if (y % 10 === 0) continue;
          const sy = toScreenY(y);
          ctx.moveTo(0, sy);
          ctx.lineTo(W, sy);
        }
        ctx.stroke();
      }

      // 10 mm major grid
      ctx.strokeStyle = "rgba(100, 116, 139, 0.32)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      const start10X = Math.floor(minXMm / 10) * 10;
      const start10Y = Math.floor(minYMm / 10) * 10;
      for (let x = start10X; x <= maxXMm; x += 10) {
        const sx = toScreenX(x);
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, H);
      }
      for (let y = start10Y; y <= maxYMm; y += 10) {
        const sy = toScreenY(y);
        ctx.moveTo(0, sy);
        ctx.lineTo(W, sy);
      }
      ctx.stroke();

      // Center (0, 0) axes
      ctx.strokeStyle = "rgba(37, 99, 235, 0.35)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(offsetX, 0);
      ctx.lineTo(offsetX, H);
      ctx.moveTo(0, offsetY);
      ctx.lineTo(W, offsetY);
      ctx.stroke();
    }

    // 2. Elna eXpressive 830 Hoop Boundary
    const hoop = HOOPS[selectHoop.value] || HOOPS["140x200"];
    const hx = toScreenX(-hoop.width_mm * 0.5);
    const hy = toScreenY(-hoop.height_mm * 0.5);
    const hw = hoop.width_mm * pxPerMm;
    const hh = hoop.height_mm * pxPerMm;

    let fits = true;
    if (state.stitchPlan) {
      const st = state.stitchPlan.stats;
      fits = st.width_mm <= hoop.width_mm + 1e-6 && st.height_mm <= hoop.height_mm + 1e-6;
    }

    ctx.save();
    if (isTrueView) {
      // Realistic 3D double-bevel Elna hoop rim & inner cast shadow on cloth
      ctx.strokeStyle = "rgba(15, 23, 42, 0.24)";
      ctx.lineWidth = 10;
      ctx.strokeRect(hx - 6, hy - 6, hw + 12, hh + 12);
      ctx.strokeStyle = fits ? "rgba(241, 245, 249, 0.94)" : "rgba(220, 38, 38, 0.9)";
      ctx.lineWidth = 4;
      ctx.strokeRect(hx - 6, hy - 6, hw + 12, hh + 12);
      ctx.strokeStyle = "rgba(15, 23, 42, 0.18)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(hx - 1.5, hy - 1.5, hw + 3, hh + 3);
    } else {
      ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
      ctx.fillRect(hx, hy, hw, hh);
      ctx.strokeStyle = fits ? "#0f766e" : "#dc2626";
      ctx.lineWidth = fits ? 2 : 2.8;
      ctx.setLineDash([7, 5]);
      ctx.strokeRect(hx, hy, hw, hh);
      ctx.setLineDash([]);

      ctx.fillStyle = fits ? "#0f766e" : "#dc2626";
      ctx.font = "600 11.5px Inter, system-ui, sans-serif";
      ctx.fillText(`Bastidor Elna eXpressive 830: ${hoop.width_mm} × ${hoop.height_mm} mm`, hx + 6, hy - 7);
    }
    ctx.restore();

    // 3. Optional Base Image Ghost Overlay
    if (chkShowSourceBg.checked && !isTrueView && state.previewImg && state.stitchPlan) {
      const st = state.stitchPlan.stats;
      const iw = st.width_mm * pxPerMm;
      const ih = st.height_mm * pxPerMm;
      ctx.save();
      ctx.globalAlpha = 0.32;
      ctx.drawImage(state.previewImg, offsetX - iw * 0.5, offsetY - ih * 0.5, iw, ih);
      ctx.restore();
    }

    // 4. Stitches up to sim.currentIdx
    const segs = state.stitchSegments;
    const limit = Math.min(segs.length, Math.floor(state.sim.currentIdx));
    if (limit <= 0) return;

    const showJumps = chkShowJumps.checked;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    const md = state.moveDrag;
    const segDx = (s) => (md.active && (md.scope === "all" || s.colorIdx === md.colorIdx) ? md.dxMm : 0);
    const segDy = (s) => (md.active && (md.scope === "all" || s.colorIdx === md.colorIdx) ? md.dyMm : 0);

    if (isTrueView) {
      // TRUEVIEW 3D CHRONOLOGICAL TWISTED-THREAD CAPSULE ENGINE
      const thickPx = Math.max(2.0, pxPerMm * 0.48);
      const shadowDx = Math.max(0.8, thickPx * 0.24);
      const shadowDy = Math.max(1.0, thickPx * 0.30);

      // Pass 1: Soft cast shadow where thread presses into the fabric weave
      ctx.save();
      ctx.strokeStyle = fabricTheme.dark ? "rgba(0, 0, 0, 0.58)" : "rgba(15, 23, 42, 0.28)";
      ctx.lineWidth = thickPx * 0.92;
      ctx.beginPath();
      for (let i = 0; i < limit; i++) {
        const s = segs[i];
        if (s.type !== "STITCH") continue;
        const ox = segDx(s);
        const oy = segDy(s);
        ctx.moveTo(toScreenX(s.x1 + ox) + shadowDx, toScreenY(s.y1 + oy) + shadowDy);
        ctx.lineTo(toScreenX(s.x2 + ox) + shadowDx, toScreenY(s.y2 + oy) + shadowDy);
      }
      ctx.stroke();
      ctx.restore();

      // Pass 2: Subtle needle penetration dimples anchored in the cloth
      if (pxPerMm >= 2.2) {
        ctx.fillStyle = fabricTheme.dark ? "rgba(0, 0, 0, 0.45)" : "rgba(15, 23, 42, 0.24)";
        const holeR = Math.max(0.55, thickPx * 0.14);
        ctx.beginPath();
        for (let i = 0; i < limit; i++) {
          const s = segs[i];
          if (s.type !== "STITCH") continue;
          const px = toScreenX(s.x2 + segDx(s));
          const py = toScreenY(s.y2 + segDy(s));
          ctx.moveTo(px + holeR, py);
          ctx.arc(px, py, holeR, 0, Math.PI * 2);
        }
        ctx.fill();
      }

      // Pass 3: Chronological stamping of 3D twisted-filament thread capsules
      const lightAngle = -0.65;
      for (let i = 0; i < limit; i++) {
        const s = segs[i];
        if (s.type !== "STITCH") continue;
        const ox = segDx(s);
        const oy = segDy(s);
        const sx1 = toScreenX(s.x1 + ox);
        const sy1 = toScreenY(s.y1 + oy);
        const sx2 = toScreenX(s.x2 + ox);
        const sy2 = toScreenY(s.y2 + oy);
        const dx = sx2 - sx1;
        const dy = sy2 - sy1;
        const lenPx = Math.hypot(dx, dy);
        if (lenPx < 0.35) continue;

        // Canonicalize orientation so the sprite's lit top side always faces top-left studio light
        let ax = sx1;
        let ay = sy1;
        let bx = sx2;
        let by = sy2;
        if (0.76 * dx - 0.65 * dy < 0) {
          ax = sx2;
          ay = sy2;
          bx = sx1;
          by = sy1;
        }
        const theta = Math.atan2(by - ay, bx - ax);
        const sheen = 0.5 + 0.5 * Math.cos(2.0 * (theta - lightAngle));
        const bin = Math.min(11, Math.floor(sheen * 12));
        const lenMm = lenPx / pxPerMm;
        const isShort = lenMm < 0.85;
        const effThick = isShort
          ? thickPx * (0.72 + 0.28 * Math.min(1.0, lenMm / 0.85))
          : thickPx;
        const sprite = getThreadSprite(s.color, bin, isShort);

        const padPx = Math.min(effThick * 0.20, lenPx * 0.12);
        ctx.save();
        ctx.translate(ax, ay);
        ctx.rotate(theta);
        ctx.drawImage(sprite, -padPx, -effThick * 0.5, lenPx + padPx * 2, effThick);
        ctx.restore();
      }
    } else {
      // TECHNICAL SCHEMATIC 3D STITCH VIEW
      const threadPx = Math.max(1.2, pxPerMm * 0.40);

      ctx.strokeStyle = "rgba(15, 23, 42, 0.20)";
      ctx.lineWidth = threadPx + 0.6;
      ctx.beginPath();
      for (let i = 0; i < limit; i++) {
        const s = segs[i];
        if (s.type !== "STITCH") continue;
        const ox = segDx(s);
        const oy = segDy(s);
        ctx.moveTo(toScreenX(s.x1 + ox) + 0.7, toScreenY(s.y1 + oy) + 0.9);
        ctx.lineTo(toScreenX(s.x2 + ox) + 0.7, toScreenY(s.y2 + oy) + 0.9);
      }
      ctx.stroke();

      let curColor = null;
      ctx.lineWidth = threadPx;
      ctx.beginPath();
      for (let i = 0; i < limit; i++) {
        const s = segs[i];
        if (s.type !== "STITCH") continue;
        if (s.color !== curColor) {
          if (curColor !== null) ctx.stroke();
          curColor = s.color;
          ctx.strokeStyle = curColor;
          ctx.beginPath();
        }
        const ox = segDx(s);
        const oy = segDy(s);
        ctx.moveTo(toScreenX(s.x1 + ox), toScreenY(s.y1 + oy));
        ctx.lineTo(toScreenX(s.x2 + ox), toScreenY(s.y2 + oy));
      }
      if (curColor !== null) ctx.stroke();

      if (pxPerMm >= 2.2) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.24)";
        ctx.lineWidth = Math.max(0.6, threadPx * 0.34);
        ctx.beginPath();
        for (let i = 0; i < limit; i++) {
          const s = segs[i];
          if (s.type !== "STITCH") continue;
          const ox = segDx(s);
          const oy = segDy(s);
          ctx.moveTo(toScreenX(s.x1 + ox) - 0.25, toScreenY(s.y1 + oy) - 0.25);
          ctx.lineTo(toScreenX(s.x2 + ox) - 0.25, toScreenY(s.y2 + oy) - 0.25);
        }
        ctx.stroke();
      }
    }

    // Pass 4: Optional Jump Lines
    if (showJumps) {
      ctx.save();
      ctx.strokeStyle = "rgba(249, 115, 22, 0.75)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i < limit; i++) {
        const s = segs[i];
        if (s.type !== "JUMP") continue;
        ctx.moveTo(toScreenX(s.x1), toScreenY(s.y1));
        ctx.lineTo(toScreenX(s.x2), toScreenY(s.y2));
      }
      ctx.stroke();
      ctx.restore();
    }

    // Pass 5: Needle Reticle during simulation
    if (limit < segs.length && limit > 0) {
      const last = segs[limit - 1];
      const nx = toScreenX(last.x2);
      const ny = toScreenY(last.y2);
      ctx.save();
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(nx, ny, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(nx, ny, 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Pass 6: Interactive Resize Bounding Box & Corner Handles
    if (chkShowResizeBox.checked && state.stitchPlan && (state.editMode === "none" || state.editMode === "move") && (!isTrueView || state.resizeDrag.active || state.moveDrag.active)) {
      const st = state.stitchPlan.stats;
      const dCx = (st.center_x_mm || 0) + (state.moveDrag.active && state.moveDrag.scope === "all" ? state.moveDrag.dxMm : 0);
      const dCy = (st.center_y_mm || 0) + (state.moveDrag.active && state.moveDrag.scope === "all" ? state.moveDrag.dyMm : 0);
      const bw = state.resizeDrag.active ? state.resizeDrag.previewW : st.width_mm;
      const bh = state.resizeDrag.active ? state.resizeDrag.previewH : st.height_mm;
      const bx = toScreenX(dCx - bw * 0.5);
      const by = toScreenY(dCy - bh * 0.5);
      const sw = bw * pxPerMm;
      const sh = bh * pxPerMm;

      ctx.save();
      const boxCol = state.moveDrag.active ? "#0f766e" : state.resizeDrag.active ? "#1d4ed8" : "rgba(37, 99, 235, 0.72)";
      ctx.strokeStyle = boxCol;
      ctx.lineWidth = (state.resizeDrag.active || state.moveDrag.active) ? 2 : 1.4;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(bx, by, sw, sh);
      ctx.setLineDash([]);

      if (state.editMode === "none") {
        const corners = [
          [bx, by],
          [bx + sw, by],
          [bx, by + sh],
          [bx + sw, by + sh],
        ];
        corners.forEach(([cx, cy]) => {
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = "#1d4ed8";
          ctx.lineWidth = 1.8;
          ctx.fillRect(cx - 4.5, cy - 4.5, 9, 9);
          ctx.strokeRect(cx - 4.5, cy - 4.5, 9, 9);
        });
      }

      if (state.resizeDrag.active) {
        const label = `${bw.toFixed(1)} × ${bh.toFixed(1)} mm`;
        ctx.font = "700 12px Inter, system-ui, sans-serif";
        const tw = ctx.measureText(label).width + 14;
        ctx.fillStyle = "#1d4ed8";
        ctx.fillRect(bx + sw * 0.5 - tw * 0.5, by - 26, tw, 20);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, bx + sw * 0.5 - tw * 0.5 + 7, by - 12);
      } else if (state.moveDrag.active) {
        const lbl = state.moveDrag.scope === "layer"
          ? `Capa ΔX: ${state.moveDrag.dxMm.toFixed(1)}  ΔY: ${state.moveDrag.dyMm.toFixed(1)} mm`
          : `Pos X: ${dCx.toFixed(1)}  Y: ${dCy.toFixed(1)} mm`;
        ctx.font = "700 12px Inter, system-ui, sans-serif";
        const tw = ctx.measureText(lbl).width + 14;
        ctx.fillStyle = "#0f766e";
        ctx.fillRect(bx + sw * 0.5 - tw * 0.5, by - 26, tw, 20);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(lbl, bx + sw * 0.5 - tw * 0.5 + 7, by - 12);
      }
      ctx.restore();
    }

    // Pass 7: Per-object highlights (diagnostic targets, hover, selected)
    const planObjs = (state.stitchPlan && state.stitchPlan.objects) || [];
    if (planObjs.length) {
      const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
      const activeDiag = state.showAdvisor && state.activeDiagIdx !== null ? diags[state.activeDiagIdx] : null;
      const diagIds = new Set(activeDiag && Array.isArray(activeDiag.object_ids) ? activeDiag.object_ids : []);

      const drawObjHighlight = (obj, strokeCol, fillCol, lineW, dash) => {
        if (!obj || !obj.outline || obj.outline.length < 3) return;
        ctx.save();
        ctx.beginPath();
        obj.outline.forEach(([ox, oy], idx) => {
          const sx = toScreenX(ox);
          const sy = toScreenY(oy);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        if (fillCol) {
          ctx.fillStyle = fillCol;
          ctx.fill();
        }
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = lineW;
        if (dash) ctx.setLineDash(dash);
        ctx.stroke();
        ctx.restore();
      };

      if (diagIds.size > 0) {
        const dCol = activeDiag.severity === "error" ? "#dc2626" : activeDiag.severity === "tip" ? "#2563eb" : "#f59e0b";
        const dFill = activeDiag.severity === "error" ? "rgba(220,38,38,0.16)" : activeDiag.severity === "tip" ? "rgba(37,99,235,0.14)" : "rgba(245,158,11,0.18)";
        for (const obj of planObjs) {
          if (diagIds.has(obj.id)) drawObjHighlight(obj, dCol, dFill, 2.0, [4, 3]);
        }
      }
      if (state.hoveredObjectId && state.editMode === "pick") {
        const hObj = planObjs.find((o) => o.id === state.hoveredObjectId);
        drawObjHighlight(hObj, "#0ea5e9", "rgba(14,165,233,0.18)", 2.2, null);
      }
      if (state.selectedObjectId) {
        const sObj = planObjs.find((o) => o.id === state.selectedObjectId);
        drawObjHighlight(sObj, "#0284c7", "rgba(2,132,199,0.22)", 2.6, null);
      }
    }

    // Pass 8: Active Box-Erase Selection Rectangle
    if (state.boxDrag.active) {
      const rx = Math.min(state.boxDrag.x0, state.boxDrag.x1);
      const ry = Math.min(state.boxDrag.y0, state.boxDrag.y1);
      const rw = Math.abs(state.boxDrag.x1 - state.boxDrag.x0);
      const rh = Math.abs(state.boxDrag.y1 - state.boxDrag.y0);
      ctx.save();
      ctx.fillStyle = "rgba(220, 38, 38, 0.14)";
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.restore();
    }

    // Pass 9: Interactive Advisor Pins (1, 2, 3...)
    if (state.showAdvisor && state.stitchPlan && Array.isArray(state.stitchPlan.diagnostics)) {
      const diags = state.stitchPlan.diagnostics;
      diags.forEach((d, idx) => {
        const px = toScreenX(d.x_mm);
        const py = toScreenY(d.y_mm);
        const isActive = idx === state.activeDiagIdx;
        const fill = d.severity === "error" ? "#dc2626" : d.severity === "tip" ? "#2563eb" : "#f59e0b";
        const r = isActive ? 13 : 11;
        ctx.save();
        ctx.shadowColor = "rgba(15, 23, 42, 0.30)";
        ctx.shadowBlur = isActive ? 10 : 6;
        ctx.shadowOffsetY = 2;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.lineWidth = isActive ? 3 : 2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
        ctx.shadowColor = "transparent";
        ctx.fillStyle = "#ffffff";
        ctx.font = "800 11.5px Inter, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(idx + 1), px, py + 0.5);
        ctx.restore();
      });
    }

    positionAdvisorBubble();
  }

  // --- Manual Per-Object Editing & Advisor Helpers ---
  function buildObjectOverridesPayload() {
    const vals = Object.values(state.objectOverrides || {});
    return vals.length ? vals : null;
  }

  function resetManualEditsState() {
    state.objectOverrides = {};
    state.editHistory = [];
    state.designOffsetX = 0.0;
    state.designOffsetY = 0.0;
    state.selectedObjectId = null;
    state.hoveredObjectId = null;
    state.activeDiagIdx = 0;
    inputMoveX.value = "0.0";
    inputMoveY.value = "0.0";
    syncEditToolbarButtons();
    updatePieceInspector();
    updateAdvisorBubble();
  }

  function pushEditHistory() {
    state.editHistory.push(JSON.parse(JSON.stringify(state.objectOverrides || {})));
    if (state.editHistory.length > 30) state.editHistory.shift();
    syncEditToolbarButtons();
  }

  function undoLastEdit() {
    if (!state.editHistory.length) return;
    state.objectOverrides = state.editHistory.pop();
    syncEditToolbarButtons();
    updatePieceInspector();
    showToast("Cambio manual deshecho.");
    runDigitize(true);
  }

  function syncEditToolbarButtons() {
    btnMoveDesign.classList.toggle("active", state.editMode === "move");
    moveModeBar.classList.toggle("hidden", state.editMode !== "move");
    btnMoveAll.classList.toggle("active", state.moveScope === "all");
    btnMoveLayer.classList.toggle("active", state.moveScope === "layer");
    btnEditObjects.classList.toggle("active", state.editMode === "pick");
    btnBoxErase.classList.toggle("active", state.editMode === "box_erase");
    btnAdvisor.classList.toggle("active", state.showAdvisor);
    btnUndoEdit.classList.toggle("hidden", state.editHistory.length === 0);
    btnResetEdits.classList.toggle("hidden", Object.keys(state.objectOverrides || {}).length === 0);
    if (state.editMode === "move") {
      canvasStage.style.cursor = state.moveDrag.active ? "grabbing" : "grab";
    } else if (state.editMode === "box_erase") {
      canvasStage.style.cursor = "crosshair";
    } else if (state.editMode === "pick") {
      canvasStage.style.cursor = "pointer";
    } else {
      canvasStage.style.cursor = "";
    }
  }

  function setEditMode(mode) {
    state.editMode = state.editMode === mode ? "none" : mode;
    if (state.editMode !== "pick") {
      state.hoveredObjectId = null;
    }
    if (state.editMode === "none") {
      state.boxDrag.active = false;
      state.moveDrag.active = false;
    }
    if (state.editMode === "move") {
      showToast(state.moveScope === "layer"
        ? "Arrastra cualquier pieza/texto para mover solo esa capa."
        : "Arrastra para mover todo el diseño por el aro.");
    } else if (state.editMode === "box_erase") {
      showToast("Arrastra un rectángulo sobre las piezas que quieras borrar.");
    } else if (state.editMode === "pick") {
      showToast("Haz clic en cualquier pieza del lienzo para editarla.");
    }
    syncEditToolbarButtons();
    drawCanvas();
  }

  function pointInOutline(xMm, yMm, outline) {
    let inside = false;
    for (let i = 0, j = outline.length - 1; i < outline.length; j = i++) {
      const xi = outline[i][0];
      const yi = outline[i][1];
      const xj = outline[j][0];
      const yj = outline[j][1];
      const intersect = (yi > yMm) !== (yj > yMm) && xMm < ((xj - xi) * (yMm - yi)) / ((yj - yi) || 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function hitObjectAt(mx, my) {
    const objs = (state.stitchPlan && state.stitchPlan.objects) || [];
    if (!objs.length) return null;
    const xMm = (mx - state.view.offsetX) / state.view.pxPerMm;
    const yMm = (my - state.view.offsetY) / state.view.pxPerMm;
    // Pick smallest matching piece first so motifs inside quadrants/backgrounds are clickable
    const hits = [];
    for (const obj of objs) {
      const b = obj.bbox;
      if (xMm < b[0] - 0.8 || xMm > b[2] + 0.8 || yMm < b[1] - 0.8 || yMm > b[3] + 0.8) continue;
      if (obj.outline && obj.outline.length >= 3 && pointInOutline(xMm, yMm, obj.outline)) {
        hits.push(obj);
      }
    }
    if (!hits.length) {
      for (const obj of objs) {
        const b = obj.bbox;
        if (xMm >= b[0] - 0.5 && xMm <= b[2] + 0.5 && yMm >= b[1] - 0.5 && yMm <= b[3] + 0.5) {
          hits.push(obj);
        }
      }
    }
    if (!hits.length) return null;
    hits.sort((a, b) => a.area_mm2 - b.area_mm2);
    return hits[0];
  }

  function hitAdvisorPin(mx, my) {
    if (!state.showAdvisor || !state.stitchPlan || !Array.isArray(state.stitchPlan.diagnostics)) return -1;
    const { pxPerMm, offsetX, offsetY } = state.view;
    for (let i = state.stitchPlan.diagnostics.length - 1; i >= 0; i--) {
      const d = state.stitchPlan.diagnostics[i];
      const px = offsetX + d.x_mm * pxPerMm;
      const py = offsetY + d.y_mm * pxPerMm;
      if (Math.hypot(mx - px, my - py) <= 15) return i;
    }
    return -1;
  }

  function updatePieceInspector() {
    const objs = (state.stitchPlan && state.stitchPlan.objects) || [];
    const obj = state.selectedObjectId ? objs.find((o) => o.id === state.selectedObjectId) : null;
    if (!obj) {
      pieceInspector.classList.add("hidden");
      return;
    }
    const ov = state.objectOverrides[obj.id] || {};
    piSwatch.style.backgroundColor = obj.hex || "#111827";
    piTitle.textContent = `#${obj.thread_code} ${obj.thread_name.split("(")[0].trim()}`;
    const typeMap = { tatami: "Tatami", plumetis: "Plumetís", run: "Pespunte 1×", triple_run: "Pespunte 3×" };
    piSub.textContent = `${obj.area_mm2.toFixed(1)} mm² · ${typeMap[obj.stitch_type] || obj.stitch_type}`;
    piMode.value = ov.stitch_mode || "auto";
    piAnglePreset.value = ov.angle_deg === null || ov.angle_deg === undefined ? "" : String(Math.round(ov.angle_deg));
    piDensity.value = ov.density_mm === null || ov.density_mm === undefined ? "" : String(ov.density_mm);
    piPull.value = ov.pull_comp_mm === null || ov.pull_comp_mm === undefined ? "" : Number(ov.pull_comp_mm).toFixed(2);
    piUnderlay.value = ov.underlay_enabled === null || ov.underlay_enabled === undefined ? "" : String(ov.underlay_enabled);
    if (manualGuidePanel && !manualGuidePanel.classList.contains("hidden")) {
      setManualGuideOpen(false);
    }
    pieceInspector.classList.remove("hidden");
  }

  function applySelectedObjectField(patch) {
    if (!state.selectedObjectId) return;
    pushEditHistory();
    const cur = state.objectOverrides[state.selectedObjectId] || { id: state.selectedObjectId };
    state.objectOverrides[state.selectedObjectId] = { ...cur, ...patch, id: state.selectedObjectId };
    syncEditToolbarButtons();
    runDigitize(true);
  }

  function updateAdvisorBadge() {
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    if (!diags.length) {
      advisorBadge.classList.add("hidden");
      return;
    }
    advisorBadge.textContent = String(diags.length);
    advisorBadge.classList.remove("hidden");
  }

  function positionAdvisorBubble() {
    if (advisorBubble.classList.contains("hidden")) return;
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    const d = state.activeDiagIdx !== null ? diags[state.activeDiagIdx] : null;
    if (!d) return;
    const rect = canvasStage.getBoundingClientRect();
    const px = state.view.offsetX + d.x_mm * state.view.pxPerMm;
    const py = state.view.offsetY + d.y_mm * state.view.pxPerMm;
    const bw = 282;
    const bh = advisorBubble.offsetHeight || 170;
    let left = px + 20;
    if (left + bw > rect.width - 12) {
      left = px - bw - 20;
    }
    left = Math.max(10, Math.min(rect.width - bw - 10, left));
    let top = py - 24;
    top = Math.max(10, Math.min(rect.height - bh - 10, top));
    advisorBubble.style.left = `${Math.round(left)}px`;
    advisorBubble.style.top = `${Math.round(top)}px`;
    abTail.style.display = "none";
  }

  function updateAdvisorBubble() {
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    if (!state.showAdvisor || state.activeDiagIdx === null || !diags[state.activeDiagIdx]) {
      advisorBubble.classList.add("hidden");
      return;
    }
    const d = diags[state.activeDiagIdx];
    advisorBubble.className = `advisor-bubble sev-${d.severity || "tip"}`;
    const sevLabel = d.severity === "error" ? "Alerta" : d.severity === "warning" ? "Aviso" : "Consejo";
    abSeverity.textContent = sevLabel;
    abCounter.textContent = `${state.activeDiagIdx + 1} / ${diags.length}`;
    abTitle.textContent = d.title || "Sugerencia";
    abMessage.textContent = d.message || "";
    if (d.action && d.action.label) {
      btnAbFix.textContent = d.action.label;
      btnAbFix.classList.remove("hidden");
    } else {
      btnAbFix.classList.add("hidden");
    }
    const hasObjs = Array.isArray(d.object_ids) && d.object_ids.length > 0;
    btnAbEdit.classList.toggle("hidden", !hasObjs);
    btnAbPrev.disabled = diags.length <= 1;
    btnAbNext.disabled = diags.length <= 1;
    advisorBubble.classList.remove("hidden");
    positionAdvisorBubble();
  }

  function applyAdvisorAction(diag) {
    if (!diag || !diag.action) return;
    const act = diag.action;
    const p = act.payload || {};
    if (act.type === "fit_hoop") {
      inputWidthMm.value = Number(p.width_mm).toFixed(1);
      if (chkLockAspect.checked && state.aspectRatio > 0) {
        const wByH = Number(p.height_mm) / state.aspectRatio;
        const chosenW = Math.min(Number(p.width_mm), wByH);
        inputWidthMm.value = chosenW.toFixed(1);
        inputHeightMm.value = (chosenW * state.aspectRatio).toFixed(1);
      } else {
        inputHeightMm.value = Number(p.height_mm).toFixed(1);
      }
      syncScaleSliderFromWidth();
      showToast("Diseño ajustado al bastidor.");
      runDigitize(false);
    } else if (act.type === "delete_objects" && Array.isArray(p.object_ids)) {
      pushEditHistory();
      p.object_ids.forEach((oid) => {
        state.objectOverrides[oid] = { ...(state.objectOverrides[oid] || {}), id: oid, deleted: true };
      });
      state.selectedObjectId = null;
      syncEditToolbarButtons();
      showToast(`${p.object_ids.length} micro-piezas eliminadas.`);
      runDigitize(true);
    } else if (act.type === "set_objects_override" && Array.isArray(p.object_ids)) {
      pushEditHistory();
      p.object_ids.forEach((oid) => {
        state.objectOverrides[oid] = {
          ...(state.objectOverrides[oid] || {}),
          id: oid,
          stitch_mode: p.stitch_mode || "auto",
          pull_comp_mm: p.pull_comp_mm !== undefined ? Number(p.pull_comp_mm) : null,
        };
      });
      syncEditToolbarButtons();
      showToast(`${p.object_ids.length} piezas actualizadas.`);
      runDigitize(true);
    } else if (act.type === "set_param") {
      if (p.min_area_mm2 !== undefined) {
        sliderMinArea.value = String(p.min_area_mm2);
        valMinArea.textContent = `${Number(p.min_area_mm2).toFixed(1)} mm²`;
      }
      if (p.trim_distance_mm !== undefined) {
        sliderTrimDist.value = String(p.trim_distance_mm);
        valTrimDist.textContent = `${Number(p.trim_distance_mm)} mm`;
      }
      if (p.density_mm !== undefined) {
        sliderDensity.value = String(p.density_mm);
        valDensity.textContent = `${Number(p.density_mm).toFixed(2)} mm`;
      }
      showToast("Parámetros optimizados.");
      runDigitize(true);
    } else if (act.type === "set_layer_mode" && p.layer_id) {
      const lc = state.layerConfigs.find((x) => x.id === p.layer_id);
      if (lc) {
        lc.stitch_mode = p.stitch_mode || "run";
        renderColorList(state.colors, true);
        showToast("Capa actualizada.");
        runDigitize(true);
      }
    }
  }

  function hitResizeCorner(mx, my) {
    if (!chkShowResizeBox.checked || !state.stitchPlan || state.editMode !== "none") return null;
    const st = state.stitchPlan.stats;
    const dCx = st.center_x_mm || 0;
    const dCy = st.center_y_mm || 0;
    const { pxPerMm, offsetX, offsetY } = state.view;
    const halfW = st.width_mm * 0.5;
    const halfH = st.height_mm * 0.5;
    const corners = [
      { id: "tl", x: offsetX + (dCx - halfW) * pxPerMm, y: offsetY + (dCy - halfH) * pxPerMm },
      { id: "tr", x: offsetX + (dCx + halfW) * pxPerMm, y: offsetY + (dCy - halfH) * pxPerMm },
      { id: "bl", x: offsetX + (dCx - halfW) * pxPerMm, y: offsetY + (dCy + halfH) * pxPerMm },
      { id: "br", x: offsetX + (dCx + halfW) * pxPerMm, y: offsetY + (dCy + halfH) * pxPerMm },
    ];
    for (const c of corners) {
      if (Math.abs(mx - c.x) <= 9 && Math.abs(my - c.y) <= 9) {
        return c.id;
      }
    }
    return null;
  }

  // Simulation loop
  function updateSimCounter() {
    const idx = Math.floor(state.sim.currentIdx);
    const segs = state.stitchSegments;
    const total = segs.length;
    simCounterText.textContent = `${idx.toLocaleString()} / ${total.toLocaleString()}`;
    simScrubber.value = String(idx);

    if (idx > 0 && idx <= total) {
      const seg = segs[idx - 1];
      simActiveSwatch.style.backgroundColor = seg.color;
      simActiveSwatch.classList.remove("hidden");
    } else {
      simActiveSwatch.classList.add("hidden");
    }
  }

  function simFrame(ts) {
    if (!state.sim.playing) return;
    if (!state.sim.lastFrameTs) state.sim.lastFrameTs = ts;
    const dt = Math.min(0.1, (ts - state.sim.lastFrameTs) / 1000);
    state.sim.lastFrameTs = ts;

    const speed = parseFloat(selectSimSpeed.value) || 10;
    // Base rate ~ 30 segs/sec * speed multiplier
    state.sim.currentIdx = Math.min(state.stitchSegments.length, state.sim.currentIdx + dt * 30 * speed);
    updateSimCounter();
    drawCanvas();

    if (state.sim.currentIdx >= state.stitchSegments.length) {
      stopSimulation();
      return;
    }
    state.sim.rafId = requestAnimationFrame(simFrame);
  }

  function startSimulation() {
    if (!state.stitchSegments.length) return;
    if (state.sim.currentIdx >= state.stitchSegments.length) {
      state.sim.currentIdx = 0;
    }
    state.sim.playing = true;
    state.sim.lastFrameTs = 0;
    btnSimPlay.textContent = "❚❚ Pausa";
    state.sim.rafId = requestAnimationFrame(simFrame);
  }

  function stopSimulation() {
    state.sim.playing = false;
    if (state.sim.rafId) {
      cancelAnimationFrame(state.sim.rafId);
      state.sim.rafId = null;
    }
    btnSimPlay.textContent = "▶ Simular";
  }

  // Event Listeners
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadAndAnalyze(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      uploadAndAnalyze(fileInput.files[0]);
    }
  });

  // Built-in test SVG emblem with wide Tatami areas + narrow Plumetís strokes/ring
  btnSample.addEventListener("click", () => {
    const sampleSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">
      <rect width="200" height="200" fill="#ffffff"/>
      <path d="M 100 18 L 172 48 L 160 132 L 100 182 L 40 132 L 28 48 Z" fill="#1856b2"/>
      <path d="M 100 34 L 154 57 L 145 123 L 100 163 L 55 123 L 46 57 Z" fill="#f8c618"/>
      <path d="M 100 58 A 34 34 0 1 0 100 126 A 34 34 0 1 0 100 58 Z M 100 66 A 26 26 0 1 1 100 118 A 26 26 0 1 1 100 66 Z" fill="#ce182c"/>
      <rect x="96" y="72" width="8" height="40" fill="#189454"/>
      <rect x="80" y="88" width="40" height="8" fill="#189454"/>
    </svg>`;
    const blob = new Blob([sampleSvg], { type: "image/svg+xml" });
    const sampleFile = new File([blob], "emblema_elna830.svg", { type: "image/svg+xml" });
    uploadAndAnalyze(sampleFile);
  });

  inputWidthMm.addEventListener("input", () => {
    updateHeightFromWidth();
    scheduleRedigitize();
  });
  inputHeightMm.addEventListener("input", () => {
    updateWidthFromHeight();
    scheduleRedigitize();
  });
  chkLockAspect.addEventListener("change", () => {
    if (chkLockAspect.checked) {
      updateHeightFromWidth();
    }
  });
  sliderScalePct.addEventListener("input", () => {
    const pct = parseInt(sliderScalePct.value, 10) || 100;
    valScalePct.textContent = `${pct}%`;
    if (state.baseWidthMm > 0) {
      const nextW = Math.max(5, Math.min(300, state.baseWidthMm * (pct / 100)));
      inputWidthMm.value = nextW.toFixed(1);
      if (chkLockAspect.checked) {
        inputHeightMm.value = (nextW * state.aspectRatio).toFixed(1);
      } else {
        inputHeightMm.value = Math.max(5, Math.min(300, state.baseHeightMm * (pct / 100))).toFixed(1);
      }
    }
  });
  sliderScalePct.addEventListener("change", () => {
    if (state.sessionId) runDigitize(true);
  });
  function stepScale(factor) {
    const curW = parseFloat(inputWidthMm.value) || state.baseWidthMm || 80;
    const curH = parseFloat(inputHeightMm.value) || curW * state.aspectRatio;
    const nextW = Math.max(5, Math.min(300, curW * factor));
    const nextH = Math.max(5, Math.min(300, curH * factor));
    inputWidthMm.value = nextW.toFixed(1);
    inputHeightMm.value = chkLockAspect.checked ? (nextW * state.aspectRatio).toFixed(1) : nextH.toFixed(1);
    syncScaleSliderFromWidth();
    if (state.sessionId) runDigitize(true);
  }
  btnScaleDown.addEventListener("click", () => stepScale(0.9));
  btnScaleUp.addEventListener("click", () => stepScale(1.1));

  selectHoop.addEventListener("change", () => {
    updateHoopValidationBanner();
    resetViewToFitHoop();
  });
  selectStitchMode.addEventListener("change", () => {
    if (state.sessionId) runDigitize(true);
  });

  function setTextRotation(deg) {
    const clamped = Math.max(-180, Math.min(180, Math.round(deg)));
    sliderTextRotation.value = String(clamped);
    valTextRotation.textContent = `${clamped}°`;
  }

  function populateFontSelect(fonts, selectedId) {
    if (!Array.isArray(fonts) || !fonts.length) {
      selectFont.innerHTML = `<option value="">No se encontraron fuentes del sistema</option>`;
      return;
    }
    selectFont.innerHTML = "";
    const ogCustom = document.createElement("optgroup");
    ogCustom.label = "Mis Fuentes Subidas";
    const ogCurated = document.createElement("optgroup");
    ogCurated.label = "Fuentes Recomendadas (Bordado / Monograma)";
    const ogSystem = document.createElement("optgroup");
    ogSystem.label = `Fuentes del Sistema (${fonts.length})`;

    const targetId = selectedId || "palladio_bold";
    fonts.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f.id;
      opt.textContent = f.name;
      if (f.id === targetId) opt.selected = true;
      if (f.is_custom) {
        ogCustom.appendChild(opt);
      } else if (f.is_curated) {
        ogCurated.appendChild(opt);
      } else {
        ogSystem.appendChild(opt);
      }
    });
    if (ogCustom.children.length) selectFont.appendChild(ogCustom);
    if (ogCurated.children.length) selectFont.appendChild(ogCurated);
    if (ogSystem.children.length) selectFont.appendChild(ogSystem);
  }

  alignButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.textAlign = btn.dataset.align || "center";
      alignButtons.forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  sliderTextRotation.addEventListener("input", () => {
    valTextRotation.textContent = `${sliderTextRotation.value}°`;
  });
  btnRotMinus90.addEventListener("click", () => {
    const next = (parseFloat(sliderTextRotation.value) || 0) - 90;
    setTextRotation(next < -180 ? next + 360 : next);
  });
  btnRotZero.addEventListener("click", () => setTextRotation(0));
  btnRotPlus90.addEventListener("click", () => {
    const next = (parseFloat(sliderTextRotation.value) || 0) + 90;
    setTextRotation(next > 180 ? next - 360 : next);
  });

  btnUploadFont.addEventListener("click", () => fontUploadInput.click());
  fontUploadInput.addEventListener("change", async () => {
    const fileObj = fontUploadInput.files && fontUploadInput.files[0];
    if (!fileObj) return;
    const form = new FormData();
    form.append("file", fileObj);
    setBusy(true, `Subiendo fuente ${fileObj.name}...`);
    try {
      const res = await fetch("/api/fonts/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "No se pudo subir la fuente");
      populateFontSelect(data.fonts, data.font && data.font.id);
      showToast(`Fuente añadida: ${(data.font && data.font.name) || fileObj.name}`);
      setBusy(false, "Fuente subida y seleccionada");
    } catch (err) {
      showToast(err.message, true);
      setBusy(false, "Error al subir la fuente");
    } finally {
      fontUploadInput.value = "";
    }
  });

  btnCreateText.addEventListener("click", () => createOrAppendText("replace"));
  btnAppendText.addEventListener("click", () => createOrAppendText("append"));

  chkAutoColors.addEventListener("change", () => {
    sliderColors.disabled = chkAutoColors.checked;
    valColors.textContent = chkAutoColors.checked ? "Auto" : sliderColors.value;
    if (state.sessionId) reanalyzeColorsOnly();
  });

  sliderColors.addEventListener("input", () => {
    valColors.textContent = sliderColors.value;
  });
  sliderColors.addEventListener("change", reanalyzeColorsOnly);

  chkRemoveWhiteBg.addEventListener("change", reanalyzeColorsOnly);

  sliderDensity.addEventListener("input", () => {
    valDensity.textContent = `${parseFloat(sliderDensity.value).toFixed(2)} mm`;
    if (state.sessionId) scheduleRedigitize();
  });
  sliderDensity.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });
  sliderPullComp.addEventListener("input", () => {
    valPullComp.textContent = `${parseFloat(sliderPullComp.value).toFixed(2)} mm`;
    if (state.sessionId) scheduleRedigitize();
  });
  sliderPullComp.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });
  sliderTrimDist.addEventListener("input", () => {
    const v = parseInt(sliderTrimDist.value, 10) || 5;
    valTrimDist.textContent = v >= 48 ? "Solo cambio hilo" : `${v} mm`;
    if (state.sessionId) scheduleRedigitize();
  });
  sliderTrimDist.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });
  sliderMinArea.addEventListener("input", () => {
    const v = parseFloat(sliderMinArea.value) || 0.6;
    valMinArea.textContent = `${v.toFixed(1)} mm²`;
    if (state.sessionId) scheduleRedigitize();
  });
  sliderMinArea.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });
  sliderAngle.addEventListener("input", () => {
    valAngle.textContent = `${sliderAngle.value}°`;
    if (state.sessionId) scheduleRedigitize();
  });
  sliderAngle.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });
  sliderStitchLen.addEventListener("input", () => {
    valStitchLen.textContent = `${parseFloat(sliderStitchLen.value).toFixed(1)} mm`;
    if (state.sessionId) scheduleRedigitize();
  });
  sliderStitchLen.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });
  sliderSatinWidth.addEventListener("input", () => {
    valSatinWidth.textContent = `${parseFloat(sliderSatinWidth.value).toFixed(1)} mm`;
    if (state.sessionId) scheduleRedigitize();
  });
  sliderSatinWidth.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });

  chkUnderlay.addEventListener("change", () => {
    if (state.sessionId) scheduleRedigitize();
  });
  chkContour.addEventListener("change", () => {
    contourOptions.classList.toggle("hidden", !chkContour.checked);
    if (state.sessionId) scheduleRedigitize();
  });
  selectContourType.addEventListener("change", () => {
    satinWidthGroup.classList.toggle("hidden", selectContourType.value !== "satin");
    if (state.sessionId) scheduleRedigitize();
  });

  btnDigitize.addEventListener("click", () => runDigitize(true));

  // Canvas zoom & pan interactions
  btnZoomIn.addEventListener("click", () => {
    state.view.pxPerMm = Math.min(40, state.view.pxPerMm * 1.25);
    updateZoomLabel();
    drawCanvas();
  });
  btnZoomOut.addEventListener("click", () => {
    state.view.pxPerMm = Math.max(0.8, state.view.pxPerMm / 1.25);
    updateZoomLabel();
    drawCanvas();
  });
  btnResetView.addEventListener("click", resetViewToFitHoop);

  btnTrueView.addEventListener("click", () => {
    state.trueView = !state.trueView;
    btnTrueView.classList.toggle("active", state.trueView);
    drawCanvas();
  });
  selectFabricBg.addEventListener("change", () => {
    state.fabricBg = selectFabricBg.value || "linen";
    if (!state.trueView) {
      state.trueView = true;
      btnTrueView.classList.add("active");
    }
    drawCanvas();
  });

  chkShowGrid.addEventListener("change", drawCanvas);
  chkShowResizeBox.addEventListener("change", drawCanvas);
  chkShowJumps.addEventListener("change", drawCanvas);
  chkShowSourceBg.addEventListener("change", drawCanvas);

  canvasStage.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = canvasStage.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const worldX = (mx - state.view.offsetX) / state.view.pxPerMm;
      const worldY = (my - state.view.offsetY) / state.view.pxPerMm;

      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      const nextScale = Math.max(0.8, Math.min(45, state.view.pxPerMm * factor));
      state.view.pxPerMm = nextScale;
      state.view.offsetX = mx - worldX * nextScale;
      state.view.offsetY = my - worldY * nextScale;
      updateZoomLabel();
      drawCanvas();
    },
    { passive: false }
  );

  canvasStage.addEventListener("mousedown", (e) => {
    if (
      e.target.closest("#pieceInspector") ||
      e.target.closest("#advisorBubble") ||
      e.target.closest("#moveModeBar")
    ) return;
    const rect = canvasStage.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // 1. Clicking an Advisor Pin always opens its speech bubble
    const pinIdx = hitAdvisorPin(mx, my);
    if (pinIdx !== -1) {
      state.activeDiagIdx = pinIdx;
      updateAdvisorBubble();
      drawCanvas();
      return;
    }

    // 1b. Move mode: drag whole design or single layer directly across the hoop
    if (state.editMode === "move" && state.stitchPlan) {
      let scope = state.moveScope;
      let targetLayerId = null;
      let targetColorIdx = -1;
      if (scope === "layer") {
        const hitObj = hitObjectAt(mx, my);
        if (hitObj) {
          targetLayerId = hitObj.layer_id;
          targetColorIdx = hitObj.color_idx;
        } else {
          scope = "all";
        }
      }
      state.moveDrag = {
        active: true,
        scope,
        layerId: targetLayerId,
        colorIdx: targetColorIdx,
        startX: mx,
        startY: my,
        dxMm: 0,
        dyMm: 0,
      };
      canvasStage.style.cursor = "grabbing";
      drawCanvas();
      return;
    }

    // 2. Box-Erase mode: start drawing selection rectangle
    if (state.editMode === "box_erase" && state.stitchPlan) {
      state.boxDrag = { active: true, x0: mx, y0: my, x1: mx, y1: my };
      drawCanvas();
      return;
    }

    // 3. Pick mode: click any individual piece to inspect/edit
    if (state.editMode === "pick" && state.stitchPlan) {
      const obj = hitObjectAt(mx, my);
      state.selectedObjectId = obj ? obj.id : null;
      updatePieceInspector();
      drawCanvas();
      return;
    }

    const corner = hitResizeCorner(mx, my);
    if (corner && state.stitchPlan) {
      state.resizeDrag.active = true;
      state.resizeDrag.corner = corner;
      state.resizeDrag.previewW = state.stitchPlan.stats.width_mm;
      state.resizeDrag.previewH = state.stitchPlan.stats.height_mm;
      drawCanvas();
      return;
    }

    state.view.dragging = true;
    state.view.dragStartX = e.clientX;
    state.view.dragStartY = e.clientY;
    state.view.origOffsetX = state.view.offsetX;
    state.view.origOffsetY = state.view.offsetY;
  });
  window.addEventListener("mousemove", (e) => {
    const rect = canvasStage.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (state.moveDrag.active) {
      state.moveDrag.dxMm = (mx - state.moveDrag.startX) / state.view.pxPerMm;
      state.moveDrag.dyMm = (my - state.moveDrag.startY) / state.view.pxPerMm;
      if (state.moveDrag.scope === "all") {
        inputMoveX.value = (state.designOffsetX + state.moveDrag.dxMm).toFixed(1);
        inputMoveY.value = (state.designOffsetY + state.moveDrag.dyMm).toFixed(1);
      }
      drawCanvas();
      return;
    }

    if (state.boxDrag.active) {
      state.boxDrag.x1 = mx;
      state.boxDrag.y1 = my;
      drawCanvas();
      return;
    }

    if (state.resizeDrag.active) {
      const worldX = Math.abs((mx - state.view.offsetX) / state.view.pxPerMm);
      const worldY = Math.abs((my - state.view.offsetY) / state.view.pxPerMm);
      let newW = Math.max(5, Math.min(300, worldX * 2));
      let newH = Math.max(5, Math.min(300, worldY * 2));
      if (chkLockAspect.checked && state.aspectRatio > 0) {
        const wFromH = newH / state.aspectRatio;
        if (Math.abs(newW - state.resizeDrag.previewW) >= Math.abs(wFromH - state.resizeDrag.previewW)) {
          newH = Math.max(5, Math.min(300, newW * state.aspectRatio));
        } else {
          newW = Math.max(5, Math.min(300, wFromH));
        }
      }
      state.resizeDrag.previewW = newW;
      state.resizeDrag.previewH = newH;
      inputWidthMm.value = newW.toFixed(1);
      inputHeightMm.value = newH.toFixed(1);
      syncScaleSliderFromWidth();
      drawCanvas();
      return;
    }

    if (!state.view.dragging) {
      if (state.editMode === "pick" && e.target === canvas) {
        const h = hitObjectAt(mx, my);
        const nextId = h ? h.id : null;
        if (nextId !== state.hoveredObjectId) {
          state.hoveredObjectId = nextId;
          drawCanvas();
        }
        return;
      }
      if (state.editMode === "box_erase") {
        canvasStage.style.cursor = "crosshair";
        return;
      }
      const hoverPin = e.target === canvas ? hitAdvisorPin(mx, my) : -1;
      if (hoverPin !== -1) {
        canvasStage.style.cursor = "pointer";
        return;
      }
      const hoverCorner = hitResizeCorner(mx, my);
      if (hoverCorner === "tl" || hoverCorner === "br") {
        canvasStage.style.cursor = "nwse-resize";
      } else if (hoverCorner === "tr" || hoverCorner === "bl") {
        canvasStage.style.cursor = "nesw-resize";
      } else {
        canvasStage.style.cursor = "";
      }
      return;
    }
    state.view.offsetX = state.view.origOffsetX + (e.clientX - state.view.dragStartX);
    state.view.offsetY = state.view.origOffsetY + (e.clientY - state.view.dragStartY);
    drawCanvas();
  });
  window.addEventListener("mouseup", () => {
    if (state.moveDrag.active) {
      const md = state.moveDrag;
      state.moveDrag = { active: false, scope: state.moveScope, layerId: null, colorIdx: -1, startX: 0, startY: 0, dxMm: 0, dyMm: 0 };
      syncEditToolbarButtons();
      if (Math.hypot(md.dxMm, md.dyMm) >= 0.3) {
        if (md.scope === "layer" && md.layerId) {
          const lc = state.layerConfigs.find((x) => x.id === md.layerId);
          if (lc) {
            lc.offset_x_mm = Math.max(-150, Math.min(150, Number(lc.offset_x_mm || 0) + md.dxMm));
            lc.offset_y_mm = Math.max(-150, Math.min(150, Number(lc.offset_y_mm || 0) + md.dyMm));
            showToast(`Capa movida (ΔX ${md.dxMm.toFixed(1)}, ΔY ${md.dyMm.toFixed(1)} mm).`);
            runDigitize(true);
            return;
          }
        }
        state.designOffsetX = Math.max(-150, Math.min(150, state.designOffsetX + md.dxMm));
        state.designOffsetY = Math.max(-150, Math.min(150, state.designOffsetY + md.dyMm));
        inputMoveX.value = state.designOffsetX.toFixed(1);
        inputMoveY.value = state.designOffsetY.toFixed(1);
        showToast(`Movido a (${state.designOffsetX.toFixed(1)}, ${state.designOffsetY.toFixed(1)} mm).`);
        runDigitize(true);
      } else {
        drawCanvas();
      }
      return;
    }

    if (state.boxDrag.active) {
      state.boxDrag.active = false;
      const xMinPx = Math.min(state.boxDrag.x0, state.boxDrag.x1);
      const xMaxPx = Math.max(state.boxDrag.x0, state.boxDrag.x1);
      const yMinPx = Math.min(state.boxDrag.y0, state.boxDrag.y1);
      const yMaxPx = Math.max(state.boxDrag.y0, state.boxDrag.y1);
      if (xMaxPx - xMinPx > 6 && yMaxPx - yMinPx > 6 && state.stitchPlan) {
        const x0 = (xMinPx - state.view.offsetX) / state.view.pxPerMm;
        const x1 = (xMaxPx - state.view.offsetX) / state.view.pxPerMm;
        const y0 = (yMinPx - state.view.offsetY) / state.view.pxPerMm;
        const y1 = (yMaxPx - state.view.offsetY) / state.view.pxPerMm;
        const objs = state.stitchPlan.objects || [];
        const hitIds = objs
          .filter((o) => {
            const insideCenter = o.cx >= x0 && o.cx <= x1 && o.cy >= y0 && o.cy <= y1;
            const fullyInBox = o.bbox[0] >= x0 && o.bbox[2] <= x1 && o.bbox[1] >= y0 && o.bbox[3] <= y1;
            return insideCenter || fullyInBox;
          })
          .map((o) => o.id);
        if (hitIds.length) {
          pushEditHistory();
          hitIds.forEach((oid) => {
            state.objectOverrides[oid] = { ...(state.objectOverrides[oid] || {}), id: oid, deleted: true };
          });
          state.selectedObjectId = null;
          syncEditToolbarButtons();
          showToast(`${hitIds.length} pieza(s) eliminada(s). Usa Ctrl+Z para deshacer.`);
          runDigitize(true);
        } else {
          showToast("No hay piezas dentro de esa zona.");
          drawCanvas();
        }
      } else {
        drawCanvas();
      }
      return;
    }

    if (state.resizeDrag.active) {
      state.resizeDrag.active = false;
      inputWidthMm.value = state.resizeDrag.previewW.toFixed(1);
      inputHeightMm.value = state.resizeDrag.previewH.toFixed(1);
      syncScaleSliderFromWidth();
      runDigitize(true);
    }
    state.view.dragging = false;
  });

  // Move Tool Event Listeners
  btnMoveDesign.addEventListener("click", () => setEditMode("move"));
  btnMoveClose.addEventListener("click", () => {
    state.editMode = "none";
    syncEditToolbarButtons();
    drawCanvas();
  });
  btnMoveAll.addEventListener("click", () => {
    state.moveScope = "all";
    syncEditToolbarButtons();
    showToast("Arrastra para mover todo el diseño.");
  });
  btnMoveLayer.addEventListener("click", () => {
    state.moveScope = "layer";
    syncEditToolbarButtons();
    showToast("Arrastra sobre una pieza/texto para mover solo esa capa.");
  });
  inputMoveX.addEventListener("change", () => {
    state.designOffsetX = Math.max(-150, Math.min(150, parseFloat(inputMoveX.value) || 0));
    inputMoveX.value = state.designOffsetX.toFixed(1);
    runDigitize(true);
  });
  inputMoveY.addEventListener("change", () => {
    state.designOffsetY = Math.max(-150, Math.min(150, parseFloat(inputMoveY.value) || 0));
    inputMoveY.value = state.designOffsetY.toFixed(1);
    runDigitize(true);
  });
  btnMoveCenter.addEventListener("click", () => {
    state.designOffsetX = 0.0;
    state.designOffsetY = 0.0;
    state.layerConfigs.forEach((lc) => {
      lc.offset_x_mm = 0;
      lc.offset_y_mm = 0;
    });
    inputMoveX.value = "0.0";
    inputMoveY.value = "0.0";
    showToast("Diseño centrado en (0, 0).");
    runDigitize(true);
  });

  // Manual Piece Editor & Advisor Event Listeners
  btnEditObjects.addEventListener("click", () => setEditMode("pick"));
  btnBoxErase.addEventListener("click", () => setEditMode("box_erase"));
  btnUndoEdit.addEventListener("click", undoLastEdit);
  btnResetEdits.addEventListener("click", () => {
    if (!Object.keys(state.objectOverrides || {}).length) return;
    pushEditHistory();
    state.objectOverrides = {};
    state.selectedObjectId = null;
    syncEditToolbarButtons();
    updatePieceInspector();
    showToast("Ediciones manuales restablecidas.");
    runDigitize(true);
  });
  btnAdvisor.addEventListener("click", () => {
    state.showAdvisor = !state.showAdvisor;
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    if (state.showAdvisor && state.activeDiagIdx === null && diags.length) {
      state.activeDiagIdx = 0;
    }
    syncEditToolbarButtons();
    updateAdvisorBubble();
    drawCanvas();
  });

  // Interactive Hybrid Manual Guide Panel
  function setManualGuideOpen(open) {
    if (!manualGuidePanel || !btnManualGuide) return;
    manualGuidePanel.classList.toggle("hidden", !open);
    btnManualGuide.classList.toggle("active", open);
  }
  if (btnManualGuide && manualGuidePanel) {
    btnManualGuide.addEventListener("click", () => {
      setManualGuideOpen(manualGuidePanel.classList.contains("hidden"));
    });
    if (btnMgClose) {
      btnMgClose.addEventListener("click", () => setManualGuideOpen(false));
    }
    manualGuidePanel.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-guide-action]");
      if (!btn) return;
      const action = btn.getAttribute("data-guide-action");
      if (action === "source_bg") {
        if (state.trueView) btnTrueView.click();
        chkShowSourceBg.checked = true;
        drawCanvas();
        showToast("Imagen base activada para comparar.");
      } else if (action === "box_erase") {
        if (!btnBoxErase.disabled) {
          setManualGuideOpen(false);
          setEditMode("box_erase");
          showToast("Arrastra un rectángulo sobre la zona que quieras borrar.");
        } else {
          showToast("Genera primero un picaje para borrar zonas.");
        }
      } else if (action === "scroll_text") {
        inputText.scrollIntoView({ behavior: "smooth", block: "center" });
        inputText.focus();
      } else if (action === "move_layer") {
        if (!btnMoveDesign.disabled) {
          setManualGuideOpen(false);
          setEditMode("move");
          btnMoveLayer.click();
          showToast("Modo Mover (Solo capa): arrastra el texto o capa al sitio exacto.");
        } else {
          showToast("Genera primero un picaje para mover capas.");
        }
      } else if (action === "edit_pieces") {
        if (!btnEditObjects.disabled) {
          setManualGuideOpen(false);
          setEditMode("pick");
          showToast("Haz clic en cualquier pieza del lienzo para editarla o borrarla.");
        } else {
          showToast("Genera primero un picaje para editar piezas.");
        }
      } else if (action === "simulate") {
        if (!btnSimPlay.disabled) {
          setManualGuideOpen(false);
          btnSimPlay.click();
        } else {
          showToast("Genera primero un picaje para simular.");
        }
      }
    });
  }

  btnPiClose.addEventListener("click", () => {
    state.selectedObjectId = null;
    updatePieceInspector();
    drawCanvas();
  });
  piMode.addEventListener("change", () => applySelectedObjectField({ stitch_mode: piMode.value }));
  piAnglePreset.addEventListener("change", () =>
    applySelectedObjectField({ angle_deg: piAnglePreset.value === "" ? null : Number(piAnglePreset.value) })
  );
  piDensity.addEventListener("change", () =>
    applySelectedObjectField({ density_mm: piDensity.value === "" ? null : Number(piDensity.value) })
  );
  piPull.addEventListener("change", () =>
    applySelectedObjectField({ pull_comp_mm: piPull.value === "" ? null : Number(piPull.value) })
  );
  piUnderlay.addEventListener("change", () =>
    applySelectedObjectField({
      underlay_enabled: piUnderlay.value === "" ? null : piUnderlay.value === "true",
    })
  );
  btnPiDelete.addEventListener("click", () => {
    if (!state.selectedObjectId) return;
    const delId = state.selectedObjectId;
    pushEditHistory();
    state.objectOverrides[delId] = { ...(state.objectOverrides[delId] || {}), id: delId, deleted: true };
    state.selectedObjectId = null;
    syncEditToolbarButtons();
    updatePieceInspector();
    showToast("Pieza eliminada (Ctrl+Z para deshacer).");
    runDigitize(true);
  });
  btnPiReset.addEventListener("click", () => {
    if (!state.selectedObjectId || !state.objectOverrides[state.selectedObjectId]) return;
    pushEditHistory();
    delete state.objectOverrides[state.selectedObjectId];
    syncEditToolbarButtons();
    showToast("Pieza restablecida a automático.");
    runDigitize(true);
  });

  btnAbClose.addEventListener("click", () => {
    state.activeDiagIdx = null;
    updateAdvisorBubble();
    drawCanvas();
  });
  btnAbPrev.addEventListener("click", () => {
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    if (!diags.length) return;
    state.activeDiagIdx = (state.activeDiagIdx - 1 + diags.length) % diags.length;
    updateAdvisorBubble();
    drawCanvas();
  });
  btnAbNext.addEventListener("click", () => {
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    if (!diags.length) return;
    state.activeDiagIdx = (state.activeDiagIdx + 1) % diags.length;
    updateAdvisorBubble();
    drawCanvas();
  });
  btnAbFix.addEventListener("click", () => {
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    if (state.activeDiagIdx === null || !diags[state.activeDiagIdx]) return;
    applyAdvisorAction(diags[state.activeDiagIdx]);
  });
  btnAbEdit.addEventListener("click", () => {
    const diags = (state.stitchPlan && state.stitchPlan.diagnostics) || [];
    const d = state.activeDiagIdx !== null ? diags[state.activeDiagIdx] : null;
    if (!d || !Array.isArray(d.object_ids) || !d.object_ids.length) return;
    state.editMode = "pick";
    state.selectedObjectId = d.object_ids[0];
    syncEditToolbarButtons();
    updatePieceInspector();
    drawCanvas();
  });

  window.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !inInput) {
      if (state.editHistory.length) {
        e.preventDefault();
        undoLastEdit();
      }
    } else if (e.key === "Escape") {
      if (manualGuidePanel && !manualGuidePanel.classList.contains("hidden")) {
        setManualGuideOpen(false);
      } else if (state.selectedObjectId) {
        state.selectedObjectId = null;
        updatePieceInspector();
      } else if (state.activeDiagIdx !== null) {
        state.activeDiagIdx = null;
        updateAdvisorBubble();
      } else if (state.editMode !== "none") {
        state.editMode = "none";
        syncEditToolbarButtons();
      }
      drawCanvas();
    } else if ((e.key === "Delete" || e.key === "Backspace") && !inInput && state.selectedObjectId) {
      e.preventDefault();
      btnPiDelete.click();
    }
  });

  // Simulation controls
  btnSimPlay.addEventListener("click", () => {
    if (state.sim.playing) {
      stopSimulation();
    } else {
      startSimulation();
    }
  });
  btnSimReset.addEventListener("click", () => {
    stopSimulation();
    state.sim.currentIdx = 0;
    updateSimCounter();
    drawCanvas();
  });
  simScrubber.addEventListener("input", () => {
    stopSimulation();
    state.sim.currentIdx = parseInt(simScrubber.value, 10) || 0;
    updateSimCounter();
    drawCanvas();
  });

  // Exports
  btnExportJpx.addEventListener("click", () => {
    if (!state.sessionId) return;
    window.location.href = `/api/export/jpx/${state.sessionId}`;
  });
  btnExportJef.addEventListener("click", () => {
    if (!state.sessionId) return;
    window.location.href = `/api/export/jef/${state.sessionId}`;
  });

  // Reference JPX header cloner
  btnUploadRefJpx.addEventListener("click", () => refJpxInput.click());
  refJpxInput.addEventListener("change", async () => {
    if (!refJpxInput.files || !refJpxInput.files[0]) return;
    const form = new FormData();
    form.append("file", refJpxInput.files[0]);
    try {
      const res = await fetch("/api/jpx-reference", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Archivo .JPX inválido");
      const info = data.reference_jpx;
      const fmtTxt = info.is_native_jpx
        ? `JPX nativo (${info.brand_signature || "JANOME"}, bastidor ${info.hoop_code})`
        : "formato no nativo";
      refJpxStatus.textContent = `Referencia cargada: offset 0x${info.stitch_start_offset.toString(16)}, ${info.color_count} color(es), ${fmtTxt}.`;
      btnClearRefJpx.classList.remove("hidden");
      showToast("Archivo .JPX de referencia inspeccionado.");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  btnClearRefJpx.addEventListener("click", async () => {
    await fetch("/api/jpx-reference", { method: "DELETE" });
    refJpxStatus.textContent = "Usando formato .JPX nativo Janome/Elna (Wilcom).";
    btnClearRefJpx.classList.add("hidden");
    showToast("Plantilla .JPX eliminada.");
  });

  // Initial config fetch & canvas mount
  async function init() {
    window.addEventListener("resize", resizeCanvas);
    resizeCanvas();
    resetViewToFitHoop();

    try {
      const res = await fetch("/api/config");
      if (res.ok) {
        const cfg = await res.json();
        if (Array.isArray(cfg.hoops) && cfg.hoops.length) {
          const prevVal = selectHoop.value || "140x200";
          const groups = new Map();
          cfg.hoops.forEach((h) => {
            HOOPS[h.id] = h;
            const grpName = h.group || "Bastidores";
            if (!groups.has(grpName)) groups.set(grpName, []);
            groups.get(grpName).push(h);
          });
          selectHoop.innerHTML = "";
          groups.forEach((items, grpName) => {
            const og = document.createElement("optgroup");
            og.label = grpName;
            items.forEach((h) => {
              const opt = document.createElement("option");
              opt.value = h.id;
              opt.textContent = h.name;
              if (h.id === prevVal) opt.selected = true;
              og.appendChild(opt);
            });
            selectHoop.appendChild(og);
          });
          updateHoopValidationBanner();
          resetViewToFitHoop();
        }
        if (Array.isArray(cfg.palette) && cfg.palette.length) {
          state.palette = cfg.palette;
          selectTextThread.innerHTML = "";
          cfg.palette.forEach((th) => {
            const opt = document.createElement("option");
            opt.value = th.code;
            opt.textContent = `#${th.code} ${th.name}`;
            if (th.code === "207") opt.selected = true;
            selectTextThread.appendChild(opt);
          });
        }
        if (cfg.has_reference_jpx && cfg.reference_jpx) {
          const info = cfg.reference_jpx;
          refJpxStatus.textContent = `Plantilla activa: offset 0x${info.stitch_start_offset.toString(16)}, ${info.color_count} colores.`;
          btnClearRefJpx.classList.remove("hidden");
        }
      }

      const fontRes = await fetch("/api/fonts");
      if (fontRes.ok) {
        const fData = await fontRes.json();
        populateFontSelect(fData.fonts, "palladio_bold");
      }
    } catch (_) {
      // Ignore if backend unavailable during static preview
    }
  }

  init();
})();


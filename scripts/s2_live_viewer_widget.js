function toU8(raw) {
  if (!raw) return new Uint8Array(0);
  if (raw instanceof Uint8Array) return raw;
  if (ArrayBuffer.isView(raw)) {
    return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  }
  if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
  return new Uint8Array(0);
}

function drawRgbInto(ctx, imgData, bytes, offset) {
  const dst = imgData.data;
  const n = imgData.width * imgData.height;
  let src = offset;
  let di = 0;
  for (let i = 0; i < n; i++) {
    dst[di++] = bytes[src++];
    dst[di++] = bytes[src++];
    dst[di++] = bytes[src++];
    dst[di++] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function createPanel(rootClass, titleText, subText, withBadge = false) {
  const panel = document.createElement("div");
  panel.className = "s2lv-panel";

  const head = document.createElement("div");
  head.className = "s2lv-title";
  const titleEl = document.createElement("span");
  titleEl.textContent = titleText;
  const subEl = document.createElement("span");
  subEl.className = "s2lv-sub";
  subEl.textContent = subText;
  head.append(titleEl, subEl);

  const stage = document.createElement("div");
  stage.className = "s2lv-stage";
  const canvas = document.createElement("canvas");
  canvas.className = "s2lv-canvas";
  const hx = document.createElement("div");
  hx.className = "s2lv-xhair-x";
  const hy = document.createElement("div");
  hy.className = "s2lv-xhair-y";
  stage.append(canvas, hx, hy);

  let badgeEl = null;
  if (withBadge) {
    badgeEl = document.createElement("div");
    badgeEl.className = "s2lv-badge";
    stage.appendChild(badgeEl);
  }

  panel.append(head, stage);
  return { panel, titleEl, subEl, stage, canvas, hx, hy, badgeEl };
}

function render({ model, el }) {
  el.innerHTML = "";
  const root = document.createElement("div");
  root.className = "s2lv-root";

  const toolbar = document.createElement("div");
  toolbar.className = "s2lv-toolbar";

  const playGroup = document.createElement("div");
  playGroup.className = "s2lv-group";
  const prevBtn = document.createElement("button");
  prevBtn.className = "s2lv-btn";
  prevBtn.textContent = "◀";
  prevBtn.title = "Previous date";
  const playBtn = document.createElement("button");
  playBtn.className = "s2lv-btn is-active";
  playBtn.textContent = "⏸ Pause";
  const nextBtn = document.createElement("button");
  nextBtn.className = "s2lv-btn";
  nextBtn.textContent = "▶";
  nextBtn.title = "Next date";
  playGroup.append(prevBtn, playBtn, nextBtn);

  const scrubWrap = document.createElement("div");
  scrubWrap.className = "s2lv-scrub-wrap";
  const scrub = document.createElement("input");
  scrub.type = "range";
  scrub.className = "s2lv-scrub";
  scrub.min = "0";
  scrub.step = "1";
  const datePill = document.createElement("span");
  datePill.className = "s2lv-date-pill";
  scrubWrap.append(scrub, datePill);

  const fpsGroup = document.createElement("label");
  fpsGroup.className = "s2lv-group";
  fpsGroup.textContent = "FPS ";
  const fpsSel = document.createElement("select");
  fpsSel.className = "s2lv-select";
  for (const val of [1, 2, 4, 6, 8, 12]) {
    const opt = document.createElement("option");
    opt.value = String(val);
    opt.textContent = `${val} fps`;
    if (val === 4) opt.selected = true;
    fpsSel.appendChild(opt);
  }
  fpsGroup.appendChild(fpsSel);

  const modeGroup = document.createElement("div");
  modeGroup.className = "s2lv-group";
  const modeBtns = {
    rgb: document.createElement("button"),
    fc: document.createElement("button"),
    median: document.createElement("button"),
  };
  modeBtns.rgb.className = "s2lv-btn is-active";
  modeBtns.rgb.textContent = "RGB";
  modeBtns.fc.className = "s2lv-btn";
  modeBtns.fc.textContent = "NIR-R-G";
  modeBtns.median.className = "s2lv-btn";
  modeBtns.median.textContent = "Median";
  modeGroup.append(modeBtns.rgb, modeBtns.fc, modeBtns.median);

  const cloudLabel = document.createElement("label");
  cloudLabel.className = "s2lv-check";
  const cloudCheck = document.createElement("input");
  cloudCheck.type = "checkbox";
  cloudCheck.checked = true;
  const cloudText = document.createElement("span");
  cloudLabel.append(cloudCheck, cloudText);

  toolbar.append(playGroup, scrubWrap, fpsGroup, modeGroup, cloudLabel);

  const grid = document.createElement("div");
  grid.className = "s2lv-grid";
  const pS2 = createPanel("s2", "S2 Time Series", "", true);
  pS2.canvas.classList.add("s2lv-canvas-pixelated");
  const pGt = createPanel("gt", "GT Crowns", "");
  const pPr = createPanel("pred", "Live Prediction", "");
  const pErr = createPanel("err", "Error Map", "");
  const panels = [pS2, pGt, pPr, pErr];
  grid.append(pS2.panel, pGt.panel, pPr.panel, pErr.panel);

  const legend = document.createElement("div");
  legend.className = "s2lv-legend";
  legend.innerHTML =
    '<span>S2 True Color: fixed L2A reflectance 0.015–0.35 (NIR-R-G: 0.015–0.45)</span>' +
    '<span><i class="s2lv-dot" style="background:#33df6b"></i>TP</span>' +
    '<span><i class="s2lv-dot" style="background:#f24740"></i>FP</span>' +
    '<span><i class="s2lv-dot" style="background:#389efa"></i>FN</span>' +
    '<span><i class="s2lv-dot" style="background:#3d424d"></i>Void</span>';

  root.append(toolbar, grid, legend);
  el.appendChild(root);

  // Cached binary buffers & animation state
  let s2Rgb = new Uint8Array(0);
  let s2RgbMed = new Uint8Array(0);
  let s2Fc = new Uint8Array(0);
  let s2FcMed = new Uint8Array(0);
  let dates = [];
  let cloudy = [];
  let nFrames = 0;
  let s2W = 0;
  let s2H = 0;
  let s2ImgData = null;
  let s2Ctx = pS2.canvas.getContext("2d");

  let bandMode = "rgb"; // "rgb" | "fc"
  let showMedian = false;
  let playing = true;
  let frameIdx = 0;
  let fps = 4;
  let lastTick = 0;
  let rafId = null;

  function activeIndices() {
    if (!cloudCheck.checked) {
      return Array.from({ length: nFrames }, (_, i) => i);
    }
    const clear = [];
    for (let i = 0; i < nFrames; i++) {
      if (!cloudy[i]) clear.push(i);
    }
    return clear.length > 0 ? clear : Array.from({ length: nFrames }, (_, i) => i);
  }

  function renderS2Frame() {
    if (!s2Ctx || !s2ImgData || !s2W || !s2H) return;
    const isFc = bandMode === "fc";
    const modeTag = isFc ? "NIR-R-G" : "RGB";
    const meta = model.get("meta") || {};

    if (showMedian) {
      const src = isFc ? s2FcMed : s2RgbMed;
      if (src.length >= s2W * s2H * 3) drawRgbInto(s2Ctx, s2ImgData, src, 0);
      pS2.titleEl.textContent = `S2 Median ${modeTag} (${meta.zoom_m ?? 600}m)`;
      pS2.subEl.textContent = `${nFrames} dates`;
      datePill.textContent = `Median (${nFrames} dates)`;
      if (pS2.badgeEl) pS2.badgeEl.textContent = `Median ${modeTag}`;
      return;
    }

    if (nFrames <= 0) return;
    const idx = Math.max(0, Math.min(frameIdx, nFrames - 1));
    const stride = s2W * s2H * 3;
    const src = isFc ? s2Fc : s2Rgb;
    if (src.length >= (idx + 1) * stride) {
      drawRgbInto(s2Ctx, s2ImgData, src, idx * stride);
    }
    const dStr = dates[idx] || `#${idx + 1}`;
    const cTag = cloudy[idx] ? " ☁" : "";
    scrub.value = String(idx);
    pS2.titleEl.textContent = `S2 ${modeTag} (${meta.zoom_m ?? 600}m)`;
    pS2.subEl.textContent = `${idx + 1}/${nFrames}${cTag}`;
    datePill.textContent = `${dStr} · ${idx + 1}/${nFrames}${cTag}`;
    if (pS2.badgeEl) pS2.badgeEl.textContent = `${dStr}${cTag}`;
  }

  function renderStaticPanel(panelObj, rawBytes, w, h) {
    if (!w || !h) return;
    const u8 = toU8(rawBytes);
    if (u8.length < w * h * 3) return;
    if (panelObj.canvas.width !== w || panelObj.canvas.height !== h) {
      panelObj.canvas.width = w;
      panelObj.canvas.height = h;
    }
    const ctx = panelObj.canvas.getContext("2d");
    if (!ctx) return;
    const imgData = ctx.createImageData(w, h);
    drawRgbInto(ctx, imgData, u8, 0);
  }

  function syncAll() {
    nFrames = Number(model.get("n_frames") || 0);
    s2W = Number(model.get("s2_w") || 0);
    s2H = Number(model.get("s2_h") || 0);
    const hrW = Number(model.get("hr_w") || 0);
    const hrH = Number(model.get("hr_h") || 0);
    dates = model.get("dates") || [];
    cloudy = model.get("cloudy_flags") || [];
    s2Rgb = toU8(model.get("s2_rgb_frames"));
    s2RgbMed = toU8(model.get("s2_rgb_median"));
    s2Fc = toU8(model.get("s2_fc_frames"));
    s2FcMed = toU8(model.get("s2_fc_median"));

    if (s2W > 0 && s2H > 0) {
      if (pS2.canvas.width !== s2W || pS2.canvas.height !== s2H) {
        pS2.canvas.width = s2W;
        pS2.canvas.height = s2H;
      }
      s2Ctx = pS2.canvas.getContext("2d");
      s2ImgData = s2Ctx ? s2Ctx.createImageData(s2W, s2H) : null;
    }

    scrub.max = String(Math.max(nFrames - 1, 0));
    const nCloudy = cloudy.filter(Boolean).length;
    cloudText.textContent = `Skip clouds (${nCloudy})`;
    cloudLabel.style.display = nCloudy > 0 ? "inline-flex" : "none";

    const idxs = activeIndices();
    if (idxs.length > 0 && !idxs.includes(frameIdx)) {
      frameIdx = idxs[0];
    }

    const meta = model.get("meta") || {};
    const classLegend =
      Number(meta.num_classes || 2) > 2
        ? '<span><i class="s2lv-dot" style="background:#facc15"></i>Outer</span>' +
          '<span><i class="s2lv-dot" style="background:#22c55e"></i>Inner</span>'
        : '<span><i class="s2lv-dot" style="background:#3ddc84"></i>Tree</span>';
    legend.innerHTML =
      "<span>S2 True Color: fixed L2A reflectance 0.015–0.35 (NIR-R-G: 0.015–0.45)</span>" +
      classLegend +
      '<span><i class="s2lv-dot" style="background:#33df6b"></i>TP</span>' +
      '<span><i class="s2lv-dot" style="background:#f24740"></i>FP</span>' +
      '<span><i class="s2lv-dot" style="background:#389efa"></i>FN</span>' +
      '<span><i class="s2lv-dot" style="background:#3d424d"></i>Void</span>';
    pGt.titleEl.textContent = `GT Crowns (${meta.bound_id ?? ""})`;
    pGt.subEl.textContent = `${meta.gt_pct ?? 0}%`;
    pPr.titleEl.textContent = `Live Pred (noise #${meta.draw_num ?? 1})`;
    pPr.subEl.textContent = `${meta.pred_pct ?? 0}%`;
    pErr.titleEl.textContent = `Error · F1=${Number(meta.f1 ?? 0).toFixed(3)}`;
    pErr.subEl.textContent = `P=${Number(meta.prec ?? 0).toFixed(2)} R=${Number(meta.rec ?? 0).toFixed(2)}`;

    // Use nearest-neighbor only when upscaling or ~1:1; smooth anti-alias when downscaling 0.5m 1200x1200
    const crispHr = hrW > 0 && hrW <= 420;
    for (const p of [pGt, pPr, pErr]) {
      p.canvas.classList.toggle("s2lv-canvas-pixelated", crispHr);
    }
    renderStaticPanel(pGt, model.get("gt_rgb"), hrW, hrH);
    renderStaticPanel(pPr, model.get("pred_rgb"), hrW, hrH);
    renderStaticPanel(pErr, model.get("err_rgb"), hrW, hrH);
    renderS2Frame();
  }

  function updateButtons() {
    playBtn.textContent = playing && !showMedian ? "⏸ Pause" : "▶ Play";
    playBtn.classList.toggle("is-active", playing && !showMedian);
    modeBtns.rgb.classList.toggle("is-active", bandMode === "rgb" && !showMedian);
    modeBtns.fc.classList.toggle("is-active", bandMode === "fc" && !showMedian);
    modeBtns.median.classList.toggle("is-active", showMedian);
  }

  function stepFrame(delta) {
    const idxs = activeIndices();
    if (!idxs.length) return;
    showMedian = false;
    const pos = idxs.indexOf(frameIdx);
    const nextPos = pos === -1 ? 0 : (pos + delta + idxs.length) % idxs.length;
    frameIdx = idxs[nextPos];
    updateButtons();
    renderS2Frame();
  }

  function loop(ts) {
    if (playing && !showMedian && nFrames > 1) {
      if (ts - lastTick >= 1000 / fps) {
        lastTick = ts;
        stepFrame(1);
      }
    }
    rafId = window.requestAnimationFrame(loop);
  }

  playBtn.addEventListener("click", () => {
    if (showMedian) {
      showMedian = false;
      playing = true;
    } else {
      playing = !playing;
    }
    lastTick = performance.now();
    updateButtons();
    renderS2Frame();
  });
  prevBtn.addEventListener("click", () => {
    playing = false;
    stepFrame(-1);
  });
  nextBtn.addEventListener("click", () => {
    playing = false;
    stepFrame(1);
  });
  scrub.addEventListener("input", () => {
    playing = false;
    showMedian = false;
    frameIdx = Number(scrub.value);
    updateButtons();
    renderS2Frame();
  });
  fpsSel.addEventListener("change", () => {
    fps = Math.max(1, Number(fpsSel.value) || 4);
  });
  modeBtns.rgb.addEventListener("click", () => {
    bandMode = "rgb";
    showMedian = false;
    updateButtons();
    renderS2Frame();
  });
  modeBtns.fc.addEventListener("click", () => {
    bandMode = "fc";
    showMedian = false;
    updateButtons();
    renderS2Frame();
  });
  modeBtns.median.addEventListener("click", () => {
    showMedian = !showMedian;
    updateButtons();
    renderS2Frame();
  });
  cloudCheck.addEventListener("change", () => {
    const idxs = activeIndices();
    if (idxs.length > 0 && !idxs.includes(frameIdx)) frameIdx = idxs[0];
    renderS2Frame();
  });

  // Synchronized hover crosshair across all 4 panels
  for (const p of panels) {
    p.stage.addEventListener("mousemove", (e) => {
      const rect = p.stage.getBoundingClientRect();
      const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      for (const q of panels) {
        q.hx.style.display = "block";
        q.hy.style.display = "block";
        q.hx.style.top = `${(fy * 100).toFixed(2)}%`;
        q.hy.style.left = `${(fx * 100).toFixed(2)}%`;
      }
    });
    p.stage.addEventListener("mouseleave", () => {
      for (const q of panels) {
        q.hx.style.display = "none";
        q.hy.style.display = "none";
      }
    });
  }

  model.on("change:pred_rgb", syncAll);
  model.on("change:s2_rgb_frames", syncAll);
  model.on("change:meta", syncAll);

  syncAll();
  updateButtons();
  rafId = window.requestAnimationFrame(loop);

  return () => {
    if (rafId !== null) window.cancelAnimationFrame(rafId);
  };
}

export default { render };

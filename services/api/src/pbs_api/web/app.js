const el = (id) => document.getElementById(id);

const state = {
  projectId: null,
  scanId: null,
  clusters: [],
  numbers: [],
  presets: [],
  regions: [],
  regionByRaster: new Map(),
  scan: null,
  selectedRasterId: null,
  selectedNumber: null,
  labelImageData: null,
  pollTimer: null,
  toastTimer: null,
};

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const text = await response.text();
  let payload = null;
  if (text) {
    try { payload = JSON.parse(text); } catch (_) { payload = text; }
  }
  if (!response.ok) {
    throw new Error(payload?.detail || `${response.status} ${response.statusText}`);
  }
  return payload;
}

function toast(message, kind = "") {
  const node = el("toast");
  node.textContent = message;
  node.className = `toast ${kind}`;
  node.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { node.hidden = true; }, 4500);
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

function setViewerVisible(visible) {
  el("scan-viewer").hidden = !visible;
}

function clearSelection(message = "No region selected.") {
  state.selectedRasterId = null;
  state.selectedNumber = null;
  const canvas = el("region-overlay");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  el("region-details").innerHTML = `<p class="hint">${escapeHtml(message)}</p>`;
  el("region-editor").hidden = true;
  el("region-number-input").value = "";
}

function regionsForSelection() {
  if (state.selectedNumber != null) {
    return state.regions.filter((region) => region.number === state.selectedNumber);
  }
  if (state.selectedRasterId != null) {
    const region = state.regionByRaster.get(state.selectedRasterId);
    return region ? [region] : [];
  }
  return [];
}

function drawPolygon(ctx, polygon, fillStyle, strokeStyle, lineWidth) {
  if (!polygon || polygon.length < 3) return;
  ctx.save();
  ctx.beginPath();
  polygon.forEach(([x, y], index) => {
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawSelection() {
  const canvas = el("region-overlay");
  const image = el("rectified-preview");
  const width = state.scan?.width || image.naturalWidth;
  const height = state.scan?.height || image.naturalHeight;
  if (!width || !height) return;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);

  const selected = state.regionByRaster.get(state.selectedRasterId);
  const sameNumber = regionsForSelection().filter((region) => region.raster_id !== state.selectedRasterId);
  const lineWidth = Math.max(2, width / 700);
  const strongLine = Math.max(2.5, width / 450);

  for (const region of sameNumber) {
    drawPolygon(ctx, region.polygon, "rgba(64, 156, 255, 0.18)", "rgba(51, 88, 212, 0.55)", lineWidth);
  }
  if (selected) {
    drawPolygon(ctx, selected.polygon, "rgba(255, 214, 0, 0.32)", "rgba(255, 140, 0, 0.95)", strongLine);
  }

  // Draw number labels for highlighted regions (small, readable).
  ctx.save();
  ctx.font = `bold ${Math.max(12, width / 95)}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 3;
  for (const region of [...sameNumber, ...(selected ? [selected] : [])]) {
    const [cx, cy] = region.centroid || [0, 0];
    const label = region.number == null ? "?" : String(region.number);
    ctx.strokeStyle = "rgba(255,255,255,0.9)";
    ctx.strokeText(label, cx, cy);
    ctx.fillStyle = "#1d2229";
    ctx.fillText(label, cx, cy);
  }
  ctx.restore();
}

function showRegionDetails(region) {
  state.selectedRasterId = region.raster_id;
  state.selectedNumber = region.number ?? null;
  drawSelection();
  const sameCount = state.selectedNumber == null
    ? 0
    : state.regions.filter((r) => r.number === state.selectedNumber).length;
  const status = region.needs_review
    ? '<span class="warn">Needs review</span>'
    : '<span class="value">Ready</span>';
  el("region-details").innerHTML = `
    <div><span class="label">Region</span> <span class="value">#${region.raster_id}</span></div>
    <div><span class="label">Number</span> <span class="value">${region.number ?? "—"}</span></div>
    <div><span class="label">Same number highlighted</span> <span class="value">${sameCount || "—"}</span></div>
    <div><span class="label">Status</span> ${status}</div>
    <div><span class="label">Area</span> <span class="value">${Math.round(region.area_px)} px²</span></div>
    <div><span class="label">Manual</span> <span class="value">${region.manual ? "yes" : "no"}</span></div>
  `;
  el("region-number-input").value = region.number ?? "";
  el("region-editor").hidden = false;
}

async function refreshRegions() {
  if (!state.scanId) return;
  const data = await api(`/v1/scans/${state.scanId}/regions`);
  state.regions = data.regions;
  state.regionByRaster = new Map(state.regions.map((r) => [r.raster_id, r]));
  state.numbers = data.numbers;
  renderRegionReview(data.regions);
  renderPalette();
  if (state.selectedRasterId != null) {
    const selected = state.regionByRaster.get(state.selectedRasterId);
    if (selected) showRegionDetails(selected);
    else clearSelection("Selected region is no longer available.");
  } else if (state.selectedNumber != null) {
    drawSelection();
  }
}

function imagePointFromEvent(event) {
  const image = el("rectified-preview");
  const rect = image.getBoundingClientRect();
  const width = state.scan?.width || image.naturalWidth;
  const height = state.scan?.height || image.naturalHeight;
  const scaleX = width / rect.width;
  const scaleY = height / rect.height;
  return {
    x: Math.min(width - 1, Math.max(0, Math.floor((event.clientX - rect.left) * scaleX))),
    y: Math.min(height - 1, Math.max(0, Math.floor((event.clientY - rect.top) * scaleY))),
  };
}

async function loadLabelImageData() {
  if (!state.scan?.urls?.label) return null;
  const image = new Image();
  image.crossOrigin = "anonymous";
  image.src = state.scan.urls.label;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  state.labelImageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return state.labelImageData;
}

function rasterIdAtPoint(x, y) {
  const data = state.labelImageData;
  if (!data) return null;
  if (x < 0 || y < 0 || x >= data.width || y >= data.height) return null;
  const offset = (y * data.width + x) * 4;
  // Contract: id = R | G << 8 | B << 16.
  return data.data[offset] | (data.data[offset + 1] << 8) | (data.data[offset + 2] << 16);
}

async function selectRegionAt(event) {
  if (!state.scan || state.scan.status !== "ready") return;
  const { x, y } = imagePointFromEvent(event);
  try {
    const localRasterId = rasterIdAtPoint(x, y);
    if (localRasterId === 0) {
      clearSelection(`No region at (${x}, ${y}).`);
      return;
    }
    if (localRasterId && state.regionByRaster.has(localRasterId)) {
      showRegionDetails(state.regionByRaster.get(localRasterId));
      return;
    }
    const result = await api(`/v1/scans/${state.scanId}/region-at?x=${x}&y=${y}`);
    if (!result.region) {
      clearSelection(`No region at (${x}, ${y}).`);
      return;
    }
    state.regionByRaster.set(result.region.raster_id, result.region);
    showRegionDetails(result.region);
  } catch (error) {
    toast(error.message, "error");
  }
}

function syncOverlaySize() {
  const image = el("rectified-preview");
  const canvas = el("region-overlay");
  if (!image.naturalWidth) return;
  canvas.width = state.scan?.width || image.naturalWidth;
  canvas.height = state.scan?.height || image.naturalHeight;
  if (state.selectedRasterId != null || state.selectedNumber != null) {
    drawSelection();
  }
}


async function loadPresets() {
  state.presets = await api("/v1/palettes");
  el("preset-select").innerHTML = state.presets
    .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`)
    .join("");
}

el("upload-btn").addEventListener("click", async () => {
  const file = el("photo").files[0];
  if (!file) return toast("Choose a canvas photo first", "error");
  el("upload-btn").disabled = true;
  try {
    const project = await api("/v1/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: el("project-title").value }),
    });
    const form = new FormData();
    form.append("file", file);
    const scan = await api(`/v1/projects/${project.id}/scans`, { method: "POST", body: form });
    state.projectId = project.id;
    state.scanId = scan.id;
    state.clusters = [];
    state.numbers = [];
    state.regions = [];
    state.regionByRaster = new Map();
    state.scan = null;
    state.labelImageData = null;
    el("review-panel").hidden = true;
    el("palette-panel").hidden = true;
    el("template-panel").hidden = true;
    el("finalize-btn").disabled = true;
    setViewerVisible(false);
    clearSelection();
    el("scan-panel").hidden = false;
    toast(`Scan #${scan.id} queued`, "ok");
    pollScan();
  } catch (error) {
    toast(error.message, "error");
  } finally {
    el("upload-btn").disabled = false;
  }
});

function pollScan() {
  clearTimeout(state.pollTimer);
  api(`/v1/scans/${state.scanId}`).then((scan) => {
    state.scan = scan;
    const labels = {
      queued: "Queued — waiting for the worker…",
      running: "Rectifying, segmenting and recognizing…",
      ready: `Ready — ${scan.regions_total} regions, ${scan.regions_needs_review} need review`,
      failed: `Failed: ${scan.error || "unknown error"}`,
    };
    el("scan-status").textContent = labels[scan.status] || scan.status;
    el("scan-bar").style.width = scan.status === "ready" || scan.status === "failed"
      ? "100%" : scan.status === "running" ? "55%" : "15%";
    if (scan.quality) {
      el("scan-quality").textContent =
        `Quad ${scan.quality.quad_detected ? "detected" : "estimated"} · ` +
        `coverage ${Math.round(scan.quality.coverage * 100)}% · ` +
        `blur variance ${scan.quality.blur_variance.toFixed(1)}`;
    }
    if (scan.status === "queued" || scan.status === "running") {
      state.pollTimer = setTimeout(pollScan, 1000);
    } else if (scan.status === "ready") {
      const image = el("rectified-preview");
      image.onload = () => {
        syncOverlaySize();
        drawSelection();
      };
      image.src = scan.urls.rectified;
      setViewerVisible(true);
      loadReview()
        .then(refreshRegions)
        .then(loadLabelImageData)
        .catch((error) => toast(error.message, "error"));
    } else {
      toast(labels[scan.status], "error");
    }
  }).catch((error) => toast(error.message, "error"));
}

async function loadReview() {
  const data = await api(`/v1/scans/${state.scanId}/clusters`);
  state.clusters = data.clusters;
  renderClusters();
  el("review-panel").hidden = false;
}

function renderClusters() {
  el("clusters").innerHTML = state.clusters.map((cluster) => {
    const tokens = cluster.id === 0
      ? `<div class="token-grid">${cluster.tokens.map((token) => `
          <div class="token-tile">
            <img src="${token.crop_url}" alt="digit crop">
            <input type="number" min="1" max="24" placeholder="#" data-token-input="${token.id}">
            <button data-save-token="${token.id}">Set</button>
          </div>`).join("")}</div>`
      : "";
    return `
      <div class="cluster ${cluster.needs_review ? "needs-review" : ""}">
        <img src="${cluster.medoid_url}" alt="representative digit crop">
        <div>
          <strong>${cluster.needs_review ? "Needs review" : `Number ${cluster.label}`}</strong>
          <div class="meta">${cluster.size} token${cluster.size === 1 ? "" : "s"} · confidence ${(cluster.confidence * 100).toFixed(0)}%</div>
        </div>
        <label>Number <input type="number" min="1" max="24" data-cluster="${cluster.id}" value="${cluster.needs_review ? "" : cluster.label}"></label>
        <button data-save-cluster="${cluster.id}">Apply to all ${cluster.size}</button>
        ${tokens}
      </div>`;
  }).join("");
}

el("clusters").addEventListener("click", async (event) => {
  const clusterButton = event.target.closest("button[data-save-cluster]");
  const tokenButton = event.target.closest("button[data-save-token]");
  try {
    if (clusterButton) {
      const id = Number(clusterButton.dataset.saveCluster);
      const input = document.querySelector(`input[data-cluster="${id}"]`);
      const label = Number(input.value);
      if (!label) return toast("Enter a number first", "error");
      await api(`/v1/scans/${state.scanId}/clusters/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label }),
      });
      toast(`Applied number ${label} to cluster ${id}`, "ok");
      await loadReview();
      await loadRegions();
    } else if (tokenButton) {
      const id = Number(tokenButton.dataset.saveToken);
      const input = document.querySelector(`input[data-token-input="${id}"]`);
      const label = Number(input.value);
      if (!label) return toast("Enter a number first", "error");
      await api(`/v1/scans/${state.scanId}/tokens/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label }),
      });
      toast(`Token ${id} set to ${label}`, "ok");
      await loadReview();
      await loadRegions();
    }
  } catch (error) {
    toast(error.message, "error");
  }
});

el("review-next").addEventListener("click", () => {
  loadRegions().then(() => { el("palette-panel").hidden = false; }).catch((e) => toast(e.message, "error"));
});

async function loadRegions() {
  await refreshRegions();
}

function renderRegionReview(regions) {
  const flagged = regions.filter((region) => region.needs_review);
  el("region-review").hidden = flagged.length === 0;
  el("region-list").innerHTML = flagged.map((region) => `
    <div class="palette-row ${state.selectedRasterId === region.raster_id ? "selected" : ""}" data-select-raster="${region.raster_id}">
      <strong>Region ${region.raster_id}</strong>
      <span>${Math.round(region.area_px)} px²</span>
      <label>Number <input type="number" min="1" max="24" data-region="${region.id}" value="${region.number ?? ""}"></label>
      <button type="button" data-focus-raster="${region.raster_id}">Show</button>
    </div>`).join("");
}

el("region-save").addEventListener("click", async () => {
  const inputs = [...document.querySelectorAll("input[data-region]")]
    .filter((input) => Number(input.value));
  if (!inputs.length) return toast("Enter at least one region number", "error");
  try {
    for (const input of inputs) {
      await api(`/v1/scans/${state.scanId}/regions/${input.dataset.region}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: Number(input.value) }),
      });
    }
    toast(`Numbered ${inputs.length} region${inputs.length === 1 ? "" : "s"}`, "ok");
    await refreshRegions();
    await refreshScanStatus();
  } catch (error) {
    toast(error.message, "error");
  }
});

el("region-overlay").addEventListener("click", selectRegionAt);
el("clear-selection").addEventListener("click", () => clearSelection());
el("rectified-preview").addEventListener("load", syncOverlaySize);

el("show-outline").addEventListener("change", (event) => {
  if (!state.scan) return;
  el("rectified-preview").src = event.target.checked ? state.scan.urls.outline : state.scan.urls.rectified;
});

el("region-number-save").addEventListener("click", async () => {
  if (state.selectedRasterId == null) return toast("Select a region first", "error");
  const region = state.regionByRaster.get(state.selectedRasterId);
  if (!region) return toast("Selected region not found", "error");
  const label = Number(el("region-number-input").value);
  if (!label) return toast("Enter a number first", "error");
  try {
    const updated = await api(`/v1/scans/${state.scanId}/regions/${region.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label }),
    });
    state.regionByRaster.set(updated.raster_id, updated);
    showRegionDetails(updated);
    toast(`Region ${updated.raster_id} set to ${label}`, "ok");
    await refreshRegions();
    await refreshScanStatus();
  } catch (error) {
    toast(error.message, "error");
  }
});

el("region-list").addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-focus-raster]");
  if (!button) return;
  const rasterId = Number(button.dataset.focusRaster);
  const region = state.regionByRaster.get(rasterId);
  if (region) showRegionDetails(region);
});

async function refreshScanStatus() {
  if (!state.scanId) return;
  try {
    const scan = await api(`/v1/scans/${state.scanId}`);
    state.scan = scan;
    if (scan.status === "ready") {
      el("scan-status").textContent = `Ready — ${scan.regions_total} regions, ${scan.regions_needs_review} need review`;
    }
  } catch (_) {
    // non-fatal
  }
}


function renderPalette() {
  const preset = state.presets.find((p) => p.id === el("preset-select").value);
  const entries = preset?.entries || {};
  el("palette-rows").innerHTML = state.numbers.map(({ number, count }) => {
    const fallback = entries[String(number)] || entries[String(((number - 1) % 24) + 1)] || {
      hex: "#CCCCCC", name: `Color ${number}`,
    };
    return `
      <div class="palette-row">
        <strong>Number ${number}</strong>
        <span>${count} region${count === 1 ? "" : "s"}</span>
        <input type="color" value="${fallback.hex}" data-number="${number}">
        <input type="text" value="${escapeHtml(fallback.name)}" data-name="${number}">
      </div>`;
  }).join("") || "<p class='hint'>No numbered regions yet — finish the review step first.</p>";
}

el("preset-select").addEventListener("change", renderPalette);

el("palette-save").addEventListener("click", async () => {
  const entries = {};
  document.querySelectorAll("input[type='color'][data-number]").forEach((input) => {
    const number = input.dataset.number;
    const name = document.querySelector(`input[data-name="${number}"]`)?.value || `Color ${number}`;
    entries[number] = { hex: input.value, name };
  });
  try {
    await api(`/v1/scans/${state.scanId}/palette`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ entries }),
    });
    el("finalize-btn").disabled = false;
    toast("Palette saved", "ok");
  } catch (error) {
    toast(error.message, "error");
  }
});

el("finalize-btn").addEventListener("click", async () => {
  el("finalize-btn").disabled = true;
  try {
    const template = await api(`/v1/scans/${state.scanId}/finalize`, { method: "POST" });
    el("template-summary").textContent =
      `Template #${template.id} · ${template.regions.length} regions · ` +
      `${Object.keys(template.number_to_color).length} colors`;
    el("template-preview").src = template.urls.export;
    el("label-link").href = template.urls.label;
    el("template-panel").hidden = false;
    toast("Template finalized", "ok");
  } catch (error) {
    toast(error.message, "error");
    el("finalize-btn").disabled = false;
  }
});

loadPresets().catch((error) => toast(error.message, "error"));

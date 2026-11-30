const el = (id) => document.getElementById(id);

const state = {
  projectId: null,
  scanId: null,
  clusters: [],
  numbers: [],
  presets: [],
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
    el("review-panel").hidden = true;
    el("palette-panel").hidden = true;
    el("template-panel").hidden = true;
    el("finalize-btn").disabled = true;
    el("rectified-preview").hidden = true;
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
      el("rectified-preview").src = scan.urls.rectified;
      el("rectified-preview").hidden = false;
      loadReview().then(loadRegions).catch((error) => toast(error.message, "error"));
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
  const data = await api(`/v1/scans/${state.scanId}/regions`);
  state.numbers = data.numbers;
  renderRegionReview(data.regions);
  renderPalette();
}

function renderRegionReview(regions) {
  const flagged = regions.filter((region) => region.needs_review);
  el("region-review").hidden = flagged.length === 0;
  el("region-list").innerHTML = flagged.map((region) => `
    <div class="palette-row">
      <strong>Region ${region.raster_id}</strong>
      <span>${Math.round(region.area_px)} px²</span>
      <label>Number <input type="number" min="1" max="24" data-region="${region.id}"></label>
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
    await loadRegions();
  } catch (error) {
    toast(error.message, "error");
  }
});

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

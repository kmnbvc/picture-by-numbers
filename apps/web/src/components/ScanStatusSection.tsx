 "use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { RefObject } from "react";
import { API, client, errorMessage } from "../lib/api";
import { MAX_NUMBERS } from "../lib/types";
import type { FillDelta, Region, Scan, TemplateRegion } from "../lib/types";

type Props = {
  scan: Scan;
  template: any | null;
  onTemplateChange: (template: any) => void;
  mode: "review" | "color";
  outline: boolean;
  setOutline: (v: boolean) => void;
  highlightNeedsReview: boolean;
  setHighlightNeedsReview: (v: boolean) => void;
  imgRef: RefObject<HTMLImageElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  onImageClick: (e: React.MouseEvent<HTMLCanvasElement>) => void;
  onImageLoad: () => void;
  selected: Region | null;
  selectedNumber: number | null;
  regions: Region[];
  clearSelection: () => void;
  saveRegionNumber: () => void;
  finalize: () => void;
};

type FillMap = Record<number, string>;
type ProgressEntry = { number: number; color_hex: string | null; total: number; filled: number; remaining: number; done: boolean };
type Progress = { total_regions: number; filled_regions: number; remaining_regions: number; percent: number; by_number: ProgressEntry[] };

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 4;
const ZOOM_STEP = 0.25;

function hexToRgba(hex: string, alpha: number): string {
  const match = /^#?([0-9a-f]{6})$/i.exec(hex || "");
  if (!match) return `rgba(204,204,204,${alpha})`;
  const value = parseInt(match[1], 16);
  return `rgba(${(value >> 16) & 255},${(value >> 8) & 255},${value & 255},${alpha})`;
}

export function ScanStatusSection({
  scan, template, onTemplateChange, mode,
  outline, setOutline, highlightNeedsReview, setHighlightNeedsReview, imgRef, canvasRef, onImageClick, onImageLoad,
  selected, selectedNumber, regions, clearSelection, saveRegionNumber,
  finalize,
}: Props) {
  const [colorSelected, setColorSelected] = useState<TemplateRegion | null>(null);
  const [colorNumber, setColorNumber] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [draftColor, setDraftColor] = useState<string | null>(null);
  const colorLabelRef = useRef<ImageData | null>(null);
  const regionByRasterRef = useRef<Map<number, TemplateRegion>>(new Map());
  const regionNumberRef = useRef<HTMLInputElement>(null);
  const stageWrapRef = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);

  function applyZoom(next: number) {
    const clamped = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Math.round(next * 100) / 100));
    const wrap = stageWrapRef.current;
    if (!wrap) { setZoom(clamped); return; }
    const cx = (wrap.scrollLeft + wrap.clientWidth / 2) / Math.max(wrap.scrollWidth, 1);
    const cy = (wrap.scrollTop + wrap.clientHeight / 2) / Math.max(wrap.scrollHeight, 1);
    setZoom(clamped);
    requestAnimationFrame(() => {
      const el = stageWrapRef.current;
      if (!el) return;
      el.scrollLeft = Math.max(0, cx * el.scrollWidth - el.clientWidth / 2);
      el.scrollTop = Math.max(0, cy * el.scrollHeight - el.clientHeight / 2);
    });
  }

  const templateRegions = useMemo(() => (template?.regions || []) as TemplateRegion[], [template?.regions]);
  const serverFills = useMemo<FillMap>(() => {
    const out: FillMap = {};
    for (const fill of template?.fills || []) out[Number(fill.region_id)] = fill.color_hex;
    return out;
  }, [template?.fills]);
  const [fills, setFills] = useState<FillMap>(serverFills);
  useEffect(() => { colorLabelRef.current = null; setColorSelected(null); setColorNumber(null); }, [template?.id]);
  useEffect(() => { setFills(serverFills); }, [serverFills]);
  useEffect(() => { if (selected) regionNumberRef.current?.focus(); }, [selected?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const numbers = useMemo<number[]>(() => {
    const fromProgress = (template?.progress?.by_number || []).map((e: any) => Number(e.number));
    if (fromProgress.length) return fromProgress;
    return Array.from(new Set<number>(templateRegions.map((r) => r.number).filter((n): n is number => n != null))).sort((a, b) => a - b);
  }, [template?.progress, templateRegions]);

  const selectedRegions = useMemo(() => (colorNumber == null ? [] : templateRegions.filter((r) => r.number === colorNumber)), [templateRegions, colorNumber]);
  const selectedColor = colorNumber == null ? null : (template?.number_to_color?.[String(colorNumber)] ?? null);
  useEffect(() => { setDraftColor(selectedColor); }, [selectedColor, colorNumber, template?.id]);
  const selectedAllFilled = selectedRegions.length > 0 && selectedRegions.every((r) => Boolean(fills[Number(r.id)]));

  const progress = useMemo<Progress>(() => {
    let filled = 0;
    const byNumber = numbers.map((number) => {
      const group = templateRegions.filter((r) => r.number === number);
      const count = group.filter((r) => fills[Number(r.id)]).length;
      filled += count;
      return { number, color_hex: template?.number_to_color?.[String(number)] ?? null, total: group.length, filled: count, remaining: group.length - count, done: group.length > 0 && count === group.length };
    });
    const total = templateRegions.length;
    return { total_regions: total, filled_regions: filled, remaining_regions: total - filled, percent: total ? Math.round((filled / total) * 1000) / 10 : 100, by_number: byNumber };
  }, [templateRegions, numbers, fills, template?.number_to_color]);

  function drawPoly(ctx: CanvasRenderingContext2D, polygon: number[][], fill: string, stroke: string, lineWidth: number) {
    if (!polygon || polygon.length < 3) return;
    ctx.save(); ctx.beginPath(); polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.fillStyle = fill; ctx.fill();
    if (lineWidth > 0) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
    ctx.restore();
  }

  function drawColorOverlay() {
    const img = imgRef.current; const canvas = canvasRef.current; if (!img || !canvas || !template) return;
    const width = template.width || img.naturalWidth; const height = template.height || img.naturalHeight; if (!width || !height) return;
    canvas.width = width; canvas.height = height;
    const ctx = canvas.getContext("2d")!; ctx.clearRect(0, 0, width, height);
    for (const region of templateRegions) { const color = fills[Number(region.id)]; if (color) drawPoly(ctx, region.polygon, hexToRgba(color, 0.9), "", 0); }
    for (const region of selectedRegions) {
      const isClicked = colorSelected?.id === region.id;
      drawPoly(ctx, region.polygon, isClicked ? "rgba(255,214,0,0.22)" : "rgba(255,214,0,0.07)", isClicked ? "#f08c00" : "#3358d4", Math.max(2, width / (isClicked ? 450 : 1000)));
    }
    const minArea = Math.max(150, (width * height) / 25000);
    ctx.save(); ctx.font = `bold ${Math.max(10, Math.round(width / 140))}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.lineWidth = Math.max(2, width / 900);
    for (const region of templateRegions) {
      if (region.number == null || (region.area_px || 0) < minArea) continue;
      const [x, y] = region.centroid || [0, 0]; const label = String(region.number);
      ctx.strokeStyle = "rgba(255,255,255,0.95)"; ctx.fillStyle = "#1d2229"; ctx.strokeText(label, x, y); ctx.fillText(label, x, y);
    }
    ctx.restore();
  }

  useEffect(() => { regionByRasterRef.current = new Map(templateRegions.map((r) => [Number(r.raster_id), r] as const)); }, [templateRegions]);
  useEffect(() => { if (mode === "color" && template) drawColorOverlay(); }, [mode, template, fills, colorSelected, colorNumber, templateRegions]);

  async function ensureLabelData() {
    if (colorLabelRef.current) return colorLabelRef.current;
    const img = new Image(); img.crossOrigin = "anonymous"; img.src = `${API}${template.urls.label}`; await img.decode();
    const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
    const ctx = c.getContext("2d", { willReadFrequently: true })!; ctx.drawImage(img, 0, 0);
    colorLabelRef.current = ctx.getImageData(0, 0, c.width, c.height); return colorLabelRef.current;
  }

  async function selectColorRegion(event: React.MouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current; if (!canvas || !template) return;
    const rect = canvas.getBoundingClientRect();
    const width = template.width || canvas.width; const height = template.height || canvas.height;
    const x = Math.min(width - 1, Math.max(0, Math.floor(((event.clientX - rect.left) * width) / rect.width)));
    const y = Math.min(height - 1, Math.max(0, Math.floor(((event.clientY - rect.top) * height) / rect.height)));
    const data = await ensureLabelData();
    const off = (y * data.width + x) * 4;
    const rasterId = data.data[off] | (data.data[off + 1] << 8) | (data.data[off + 2] << 16);
    const region = regionByRasterRef.current.get(rasterId);
    if (!region) { setMessage("No region at that point."); return; }
    setColorSelected(region); setColorNumber(region.number ?? null);
    const groupSize = templateRegions.filter((r) => r.number === region.number).length;
    setMessage(region.number == null ? `Region #${region.raster_id} has no number.` : `Number ${region.number} selected — ${groupSize} region(s) share it.`);
  }

  async function toggleColor() {
    if (colorNumber == null || selectedRegions.length === 0) { setMessage("Select a numbered region first."); return; }
    const clear = selectedRegions.every((r) => Boolean(fills[Number(r.id)]));
    if (!clear && !selectedColor) { setMessage(`No generated color for number ${colorNumber}.`); return; }
    const deltas: FillDelta[] = selectedRegions.map((r) => ({ region_id: Number(r.id), color_hex: clear ? null : selectedColor }));
    setBusy(true); setMessage(clear ? `Clearing ${deltas.length} region(s)...` : `Applying ${selectedColor} to ${deltas.length} region(s)...`);
    setFills((prev) => { const next = { ...prev }; for (const d of deltas) { if (d.color_hex === null) delete next[d.region_id]; else next[d.region_id] = d.color_hex; } return next; });
    try { await client.putFills(template.id, deltas); onTemplateChange(await client.getTemplateById(template.id)); setMessage(clear ? `Cleared ${deltas.length} region(s).` : `Applied ${selectedColor} to ${deltas.length} region(s).`); }
    catch (error) { setFills(serverFills); setMessage(`${clear ? "Clear" : "Apply"} failed: ${errorMessage(error)}`); }
    finally { setBusy(false); }
  }

  async function fillEntireCanvas() {
    const deltas: { region_id: number; color_hex: string }[] = [];
    for (const region of templateRegions) { if (region.number == null) continue; const color = template.number_to_color?.[String(region.number)]; if (color) deltas.push({ region_id: Number(region.id), color_hex: color }); }
    if (!deltas.length) { setMessage("No regions have a generated color."); return; }
    setBusy(true); setMessage(`Filling ${deltas.length} region(s)...`);
    setFills((prev) => { const next = { ...prev }; for (const d of deltas) next[d.region_id] = d.color_hex; return next; });
    try {
      await client.putFills(template.id, deltas);
      onTemplateChange(await client.getTemplateById(template.id));
      setMessage(deltas.length === templateRegions.length ? `Filled all ${deltas.length} region(s).` : `Filled ${deltas.length} of ${templateRegions.length} region(s); the rest have no mapped color.`);
    }
    catch (error) { setFills(serverFills); setMessage(`Fill failed: ${errorMessage(error)}`); }
    finally { setBusy(false); }
  }

  async function clearCanvas() {
    if (Object.keys(fills).length === 0) { setMessage("Canvas is already clear."); return; }
    setBusy(true); setMessage("Clearing..."); setFills({});
    try { await client.clearFills(template.id); onTemplateChange(await client.getTemplateById(template.id)); setMessage("Canvas cleared."); }
    catch (error) { setFills(serverFills); setMessage(`Clear failed: ${errorMessage(error)}`); }
    finally { setBusy(false); }
  }

  async function shuffleColors() {
    if (!template) return;
    setBusy(true); setMessage("Shuffling colors...");
    try {
      const refreshed = await client.shuffleTemplateColors(template.id);
      onTemplateChange(refreshed);
      setMessage("Colors shuffled.");
    } catch (error) {
      setMessage(`Shuffle failed: ${errorMessage(error)}`);
    } finally { setBusy(false); }
  }

  async function changeColor(number: number, colorHex: string) {
    if (!template) return;
    setBusy(true);
    try {
      const refreshed = await client.setTemplateColor(template.id, number, colorHex);
      onTemplateChange(refreshed);
      setMessage(`Color for number ${number} updated.`);
    } catch (error) {
      setMessage(`Color update failed: ${errorMessage(error)}`);
    } finally { setBusy(false); }
  }

  const selectedProgress = progress.by_number.find((e) => e.number === colorNumber);
  const ready = scan.status === "ready";
  const needsReview = regions.filter((r) => r.needs_review).length;
  const reviewReady = ready && needsReview === 0;

  return (
    <section className="card">
      <h2 style={{ margin: 0 }}><span className="step">{mode === "color" ? "3" : "2"}</span>{mode === "color" ? "Coloring template" : "Scan status"}</h2>
      {mode === "color" && <p></p>}
      {mode === "color" && <p className="hint">Click a region or a number to paint every region with that number.
        You can also pick custom colors or shuffle the palette.</p>}
      {mode !== "color" && (
        <>
          <p>{ready ? `Ready — ${scan.regions_total} regions, ${scan.regions_needs_review} need review` : scan.status}{scan.error ? `: ${scan.error}` : ""}</p>
          <div className="progress"><div style={{ width: ready || scan.status === "failed" ? "100%" : scan.status === "running" ? "55%" : "15%" }} /></div>
          {scan.quality && <p className="hint">Quad {scan.quality.quad_detected ? "detected" : "estimated"} · coverage {Math.round((scan.quality.coverage || 0) * 100)}% · blur {Number(scan.quality.blur_variance || 0).toFixed(1)}</p>}
        </>
      )}

      {ready && scan.urls && (
        <div className="viewer">
          <div className="viewer-canvas">
            {mode !== "color" && (
              <div className="viewer-zoom" role="group" aria-label="Canvas zoom controls">
                <button type="button" onClick={() => applyZoom(zoom - ZOOM_STEP)} disabled={zoom <= MIN_ZOOM} aria-label="Zoom out" title="Zoom out">−</button>
                <button type="button" className="zoom-value" onClick={() => applyZoom(1)} aria-label="Reset zoom to 100%" title="Reset zoom">{Math.round(zoom * 100)}%</button>
                <button type="button" onClick={() => applyZoom(zoom + ZOOM_STEP)} disabled={zoom >= MAX_ZOOM} aria-label="Zoom in" title="Zoom in">+</button>
              </div>
            )}
            <div className="viewer-stage-wrap" ref={stageWrapRef}>
              <div className="viewer-stage" style={{ width: `${zoom * 100}%` }}>
                <img
                  ref={imgRef}
                  className="viewer-image"
                  src={`${API}${mode === "color" && template ? template.urls.outline : (outline ? scan.urls.outline : scan.urls.rectified)}`}
                  alt={mode === "color" ? "Template outline" : "Rectified canvas"}
                  onLoad={() => { if (mode === "color") { void ensureLabelData().then(() => drawColorOverlay()); } else { onImageLoad(); } }}
                />
                <canvas ref={canvasRef} className="viewer-overlay" onClick={(e) => { if (mode === "color") void selectColorRegion(e); else onImageClick(e); }} />
              </div>
            </div>
          </div>

          {mode !== "color" ? (
            <aside className="viewer-info">
              <h3>Region inspector</h3>
              <p className="hint">Red-highlighted regions need a number — click one and enter it below. Click any region to highlight all regions with the same number.</p>
              <div className="row" style={{ marginBottom: 10, alignItems: "center" }}>
                <label style={{ display: "flex", gap: 8, alignItems: "center" }}><input type="checkbox" checked={outline} onChange={e => setOutline(e.target.checked)} /> Show outlines</label>
                <label style={{ display: "flex", gap: 8, alignItems: "center" }}><input type="checkbox" checked={highlightNeedsReview} onChange={e => setHighlightNeedsReview(e.target.checked)} /> Highlight needs-review</label>
                <button onClick={clearSelection}>Clear</button>
              </div>
              {!template && <div className="row" style={{ marginBottom: 12 }}>
                <button className="primary" onClick={finalize} disabled={!reviewReady}>Create coloring page</button>
                <span className="hint" style={{ margin: 0 }}>{reviewReady ? "Random colors will be generated automatically." : `${needsReview} region(s) need a number first.`}</span>
              </div>}
              {selected ? <div style={{ display: "grid", gap: 6 }}>
                <div><span className="hint">Region</span> <b>#{selected.raster_id}</b></div>
                <div><span className="hint">Number</span> <b>{selected.number ?? "—"}</b></div>
                <div><span className="hint">State</span> {selected.manual ? <span className="badge manual">manual correction</span> : <span className="badge auto">auto from tokens</span>}</div>
                <div><span className="hint">Same number highlighted</span> <b>{selectedNumber == null ? "—" : regions.filter(r => r.number === selectedNumber).length}</b></div>
                <div className="row"><label>Number<input ref={regionNumberRef} key={selected.id} id="region-number" type="number" min={1} max={MAX_NUMBERS} defaultValue={selected.number ?? ""} /></label><button className="primary" onClick={saveRegionNumber}>Save</button></div>
              </div> : <p className="hint">No region selected.</p>}
            </aside>
          ) : (
            <aside className="viewer-info">
              <h3>Selection</h3>
              <div style={{ display: "grid", gap: 6, marginBottom: 12 }}>
                <div><span className="hint">Number</span> <b>{colorNumber ?? "—"}</b></div>
                <div><span className="hint">Region</span> <b>{colorSelected ? `#${colorSelected.raster_id}` : "—"}</b></div>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span className="hint">Color</span>
                  <input
                    type="color"
                    aria-label="Pick color for selected number"
                    value={draftColor || selectedColor || "#cccccc"}
                    disabled={busy || colorNumber == null || !selectedColor}
                    onChange={(e) => { const v = e.target.value.toUpperCase(); setDraftColor(v); if (colorNumber != null && v !== selectedColor) void changeColor(colorNumber, v); }}
                    style={{ width: 34, height: 30, padding: 0, border: "1px solid var(--line)", borderRadius: 8, background: "transparent", cursor: colorNumber == null ? "not-allowed" : "pointer" }}
                  />
                  <code>{selectedColor || "—"}</code>
                </div>
                <p className="hint" style={{ margin: 0 }}>Pick a custom color for this number, or use Shuffle colors.</p>
                {selectedProgress && <div className="hint">{selectedProgress.filled}/{selectedProgress.total} already filled</div>}
              </div>
              <div className="row" style={{ marginBottom: 12 }}>
                <button className="primary" onClick={() => void toggleColor()} disabled={busy || colorNumber == null || selectedRegions.length === 0 || (!selectedAllFilled && !selectedColor)}>{selectedAllFilled ? "Clear color" : "Apply color"}</button>
                <button onClick={() => void fillEntireCanvas()} disabled={busy || templateRegions.length === 0}>Fill canvas</button>
                <button onClick={() => void shuffleColors()} disabled={busy || numbers.length === 0}>Shuffle colors</button>
                <button onClick={() => void clearCanvas()} disabled={busy}>Clear</button>
              </div>
              <div style={{ marginBottom: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}><b>Progress</b><span className="hint">{progress.filled_regions}/{progress.total_regions} ({progress.percent}%)</span></div>
                <div className="progress" style={{ marginTop: 6 }}><div style={{ width: `${progress.percent}%` }} /></div>
              </div>
              <div className="color-list">
                {progress.by_number.map((entry) => (
                  <div key={entry.number} className={`color-list-item ${colorNumber === entry.number ? "active" : ""}`} role="button" tabIndex={0} onClick={() => { setColorSelected(null); setColorNumber(entry.number); setMessage(`Number ${entry.number} selected — ${entry.total} region(s).`); }} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setColorSelected(null); setColorNumber(entry.number); setMessage(`Number ${entry.number} selected — ${entry.total} region(s).`); } }}>
                    <label className="color-swatch" style={{ background: entry.color_hex || "#f3f3f3", cursor: busy ? "not-allowed" : "pointer", position: "relative", display: "inline-block" }} title={`Change color for number ${entry.number}`} onClick={(e) => e.stopPropagation()}>
                      <input
                        type="color"
                        aria-label={`Pick color for number ${entry.number}`}
                        value={entry.color_hex || "#cccccc"}
                        disabled={busy}
                        onChange={(e) => { const v = e.target.value.toUpperCase(); setColorNumber(entry.number); void changeColor(entry.number, v); }}
                        style={{ position: "absolute", inset: 0, opacity: 0, cursor: busy ? "not-allowed" : "pointer", width: "100%", height: "100%" }}
                      />
                    </label>
                    <span className="color-list-main"><b>Number {entry.number}</b><span className="hint">{entry.filled}/{entry.total}</span></span>
                    <span className="color-list-bar"><span style={{ width: `${entry.total ? (entry.filled / entry.total) * 100 : 0}%` }} /></span>
                  </div>
                ))}
              </div>
              {message && <p className="hint" style={{ marginTop: 12 }}>{message}</p>}
              {template?.urls && <p style={{ marginTop: 12 }}><a href={`${API}${template.urls.export}`} target="_blank" rel="noreferrer">Open export PNG</a>{" · "}<a href={`${API}${template.urls.label}`} download="label.png">Label raster</a></p>}
            </aside>
          )}
        </div>
      )}
    </section>
  );
}

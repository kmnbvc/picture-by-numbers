"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { API, client, errorMessage } from "../lib/api";
import type { FillDelta, TemplateRegion } from "../lib/types";

type Props = {
  template: any;
  onTemplateChange: (template: any) => void;
};

type FillMap = Record<number, string>;

type ProgressEntry = {
  number: number;
  color_hex: string | null;
  total: number;
  filled: number;
  remaining: number;
  done: boolean;
};

type Progress = {
  total_regions: number;
  filled_regions: number;
  remaining_regions: number;
  percent: number;
  by_number: ProgressEntry[];
};

function hexToRgba(hex: string, alpha: number): string {
  const match = /^#?([0-9a-f]{6})$/i.exec(hex || "");
  if (!match) return `rgba(204,204,204,${alpha})`;
  const value = parseInt(match[1], 16);
  const r = (value >> 16) & 255;
  const g = (value >> 8) & 255;
  const b = value & 255;
  return `rgba(${r},${g},${b},${alpha})`;
}

export function TemplateSection({ template, onTemplateChange }: Props) {
  const [selected, setSelected] = useState<TemplateRegion | null>(null);
  const [selectedNumber, setSelectedNumber] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRef = useRef<ImageData | null>(null);
  const regionByRasterRef = useRef<Map<number, TemplateRegion>>(new Map());

  const regions = useMemo(
    () => (template.regions || []) as TemplateRegion[],
    [template.regions],
  );

  const serverFills = useMemo<FillMap>(() => {
    const out: FillMap = {};
    for (const fill of template.fills || []) {
      out[Number(fill.region_id)] = fill.color_hex;
    }
    return out;
  }, [template.fills]);

  const [fills, setFills] = useState<FillMap>(serverFills);

  useEffect(() => {
    labelRef.current = null;
    setSelected(null);
    setSelectedNumber(null);
  }, [template.id]);

  useEffect(() => {
    setFills(serverFills);
  }, [serverFills]);

  const numbers = useMemo<number[]>(() => {
    const fromProgress = (template.progress?.by_number || []).map(
      (entry: any) => Number(entry.number),
    );
    if (fromProgress.length) return fromProgress;
    const values = Array.from(
      new Set<number>(
        regions
          .map((region) => region.number)
          .filter((number): number is number => number != null),
      ),
    );
    return values.sort((a, b) => a - b);
  }, [template.progress, regions]);

  const selectedRegions = useMemo(
    () =>
      selectedNumber == null
        ? []
        : regions.filter((region) => region.number === selectedNumber),
    [regions, selectedNumber],
  );

  const selectedColor =
    selectedNumber == null
      ? null
      : (template.number_to_color?.[String(selectedNumber)] ?? null);

  const selectedAllFilled =
    selectedRegions.length > 0 &&
    selectedRegions.every((region) => Boolean(fills[Number(region.id)]));

  const progress = useMemo<Progress>(() => {
    let filled = 0;
    const byNumber = numbers.map((number) => {
      const group = regions.filter((region) => region.number === number);
      const count = group.filter((region) => fills[Number(region.id)]).length;
      filled += count;
      return {
        number,
        color_hex: template.number_to_color?.[String(number)] ?? null,
        total: group.length,
        filled: count,
        remaining: group.length - count,
        done: group.length > 0 && count === group.length,
      };
    });
    const total = regions.length;
    return {
      total_regions: total,
      filled_regions: filled,
      remaining_regions: total - filled,
      percent: total ? Math.round((filled / total) * 1000) / 10 : 100,
      by_number: byNumber,
    };
  }, [regions, numbers, fills, template.number_to_color]);

  function drawPoly(
    ctx: CanvasRenderingContext2D,
    polygon: number[][],
    fill: string,
    stroke: string,
    lineWidth: number,
  ) {
    if (!polygon || polygon.length < 3) return;
    ctx.save();
    ctx.beginPath();
    polygon.forEach(([x, y], index) =>
      index ? ctx.lineTo(x, y) : ctx.moveTo(x, y),
    );
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (lineWidth > 0) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
    ctx.restore();
  }

  function draw() {
    const img = imgRef.current;
    const canvas = canvasRef.current;
    if (!img || !canvas) return;

    const width = template.width || img.naturalWidth;
    const height = template.height || img.naturalHeight;
    if (!width || !height) return;

    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d")!;
    ctx.clearRect(0, 0, width, height);

    for (const region of regions) {
      const color = fills[Number(region.id)];
      if (!color) continue;
      drawPoly(ctx, region.polygon, hexToRgba(color, 0.9), "", 0);
    }

    for (const region of selectedRegions) {
      const isClicked = selected?.id === region.id;
      drawPoly(
        ctx,
        region.polygon,
        isClicked ? "rgba(255,214,0,0.22)" : "rgba(255,214,0,0.07)",
        isClicked ? "#f08c00" : "#3358d4",
        Math.max(2, width / (isClicked ? 450 : 1000)),
      );
    }

    const minArea = Math.max(150, (width * height) / 25000);
    ctx.save();
    ctx.font = `bold ${Math.max(10, Math.round(width / 140))}px system-ui`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = Math.max(2, width / 900);
    for (const region of regions) {
      if (region.number == null || (region.area_px || 0) < minArea) continue;
      const [x, y] = region.centroid || [0, 0];
      const label = String(region.number);
      ctx.strokeStyle = "rgba(255,255,255,0.95)";
      ctx.fillStyle = "#1d2229";
      ctx.strokeText(label, x, y);
      ctx.fillText(label, x, y);
    }
    ctx.restore();
  }

  useEffect(() => {
    regionByRasterRef.current = new Map(
      regions.map((region) => [Number(region.raster_id), region] as const),
    );
  }, [regions]);

  useEffect(() => {
    draw();
  }, [fills, selected, selectedNumber, regions, template.width, template.height]);

  async function ensureLabelData() {
    if (labelRef.current) return labelRef.current;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = `${API}${template.urls.label}`;
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    ctx.drawImage(img, 0, 0);
    labelRef.current = ctx.getImageData(0, 0, canvas.width, canvas.height);
    return labelRef.current;
  }

  async function selectRegionAt(event: React.MouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const width = template.width || canvas.width;
    const height = template.height || canvas.height;
    const x = Math.min(
      width - 1,
      Math.max(0, Math.floor(((event.clientX - rect.left) * width) / rect.width)),
    );
    const y = Math.min(
      height - 1,
      Math.max(0, Math.floor(((event.clientY - rect.top) * height) / rect.height)),
    );

    const data = await ensureLabelData();
    const offset = (y * data.width + x) * 4;
    const rasterId =
      data.data[offset] |
      (data.data[offset + 1] << 8) |
      (data.data[offset + 2] << 16);
    const region = regionByRasterRef.current.get(rasterId);

    if (!region) {
      setMessage("No region at that point.");
      return;
    }
    setSelected(region);
    setSelectedNumber(region.number ?? null);
    const groupSize = regions.filter((item) => item.number === region.number).length;
    setMessage(
      region.number == null
        ? `Region #${region.raster_id} has no number.`
        : `Number ${region.number} selected — ${groupSize} region(s) share it.`,
    );
  }

  async function toggleColor() {
    if (selectedNumber == null || selectedRegions.length === 0) {
      setMessage("Select a numbered region first.");
      return;
    }
    const clear = selectedRegions.every((region) => Boolean(fills[Number(region.id)]));
    if (!clear && !selectedColor) {
      setMessage(`No palette color for number ${selectedNumber}.`);
      return;
    }
    const deltas: FillDelta[] = selectedRegions.map((region) => ({
      region_id: Number(region.id),
      color_hex: clear ? null : selectedColor,
    }));

    setBusy(true);
    setMessage(
      clear
        ? `Clearing ${deltas.length} region(s)...`
        : `Applying ${selectedColor} to ${deltas.length} region(s)...`,
    );
    setFills((previous) => {
      const next = { ...previous };
      for (const delta of deltas) {
        if (delta.color_hex === null) delete next[delta.region_id];
        else next[delta.region_id] = delta.color_hex;
      }
      return next;
    });
    try {
      await client.putFills(template.id, deltas);
      const refreshed = await client.getTemplateById(template.id);
      onTemplateChange(refreshed);
      setMessage(
        clear
          ? `Cleared ${deltas.length} region(s).`
          : `Applied ${selectedColor} to ${deltas.length} region(s).`,
      );
    } catch (error) {
      setFills(serverFills);
      setMessage(`${clear ? "Clear" : "Apply"} failed: ${errorMessage(error)}`);
    } finally {
      setBusy(false);
    }
  }

  async function fillEntireCanvas() {
    const deltas: { region_id: number; color_hex: string }[] = [];
    for (const region of regions) {
      if (region.number == null) continue;
      const color = template.number_to_color?.[String(region.number)];
      if (!color) continue;
      deltas.push({ region_id: Number(region.id), color_hex: color });
    }

    if (!deltas.length) {
      setMessage("No regions have a mapped palette color.");
      return;
    }

    setBusy(true);
    setMessage(`Filling ${deltas.length} region(s)...`);
    setFills((previous) => {
      const next = { ...previous };
      for (const delta of deltas) next[delta.region_id] = delta.color_hex;
      return next;
    });
    try {
      await client.putFills(template.id, deltas);
      const refreshed = await client.getTemplateById(template.id);
      onTemplateChange(refreshed);
      setMessage(
        deltas.length === regions.length
          ? `Filled all ${deltas.length} region(s).`
          : `Filled ${deltas.length} of ${regions.length} region(s); the rest have no mapped color.`,
      );
    } catch (error) {
      setFills(serverFills);
      setMessage(`Fill failed: ${errorMessage(error)}`);
    } finally {
      setBusy(false);
    }
  }

  async function clearCanvas() {
    if (Object.keys(fills).length === 0) {
      setMessage("Canvas is already clear.");
      return;
    }

    setBusy(true);
    setMessage("Clearing...");
    setFills({});
    try {
      await client.clearFills(template.id);
      const refreshed = await client.getTemplateById(template.id);
      onTemplateChange(refreshed);
      setMessage("Canvas cleared.");
    } catch (error) {
      setFills(serverFills);
      setMessage(`Clear failed: ${errorMessage(error)}`);
    } finally {
      setBusy(false);
    }
  }

  const selectedProgress = progress.by_number.find(
    (entry) => entry.number === selectedNumber,
  );

  return (
    <section className="card">
      <h2><span className="step">5</span>Coloring canvas</h2>
      <p className="hint">
        Click a region to select its number. Every region with that number is highlighted;
        press <b>Apply color</b> to toggle them between the palette color and clear, or
        <b> Fill canvas</b> to color every numbered region.
      </p>

      <div className="coloring-layout">
        <div className="viewer-stage-wrap">
          <div className="viewer-stage">
            <img
              ref={imgRef}
              className="viewer-image"
              src={`${API}${template.urls.outline}`}
              alt="Template outline"
              onLoad={() => {
                void ensureLabelData().then(() => draw());
              }}
            />
            <canvas
              ref={canvasRef}
              className="viewer-overlay"
              onClick={(event) => void selectRegionAt(event)}
            />
          </div>
        </div>

        <aside className="viewer-info">
          <h3>Selection</h3>
          <div style={{ display: "grid", gap: 6, marginBottom: 12 }}>
            <div>
              <span className="hint">Number</span> <b>{selectedNumber ?? "—"}</b>
            </div>
            <div>
              <span className="hint">Region</span>{" "}
              <b>{selected ? `#${selected.raster_id}` : "—"}</b>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="hint">Palette color</span>
              <span
                className="color-swatch"
                style={{ background: selectedColor || "#f3f3f3" }}
              />
              <code>{selectedColor || "—"}</code>
            </div>
            {selectedProgress && (
              <div className="hint">
                {selectedProgress.filled}/{selectedProgress.total} already filled
              </div>
            )}
          </div>

          <div className="row" style={{ marginBottom: 12 }}>
            <button
              className="primary"
              onClick={() => void toggleColor()}
              disabled={
                busy ||
                selectedNumber == null ||
                selectedRegions.length === 0 ||
                (!selectedAllFilled && !selectedColor)
              }
            >
              {selectedAllFilled ? "Clear color" : "Apply color"}
            </button>
            <button
              onClick={() => void fillEntireCanvas()}
              disabled={busy || regions.length === 0}
            >
              Fill canvas
            </button>
            <button onClick={() => void clearCanvas()} disabled={busy}>
              Clear
            </button>
          </div>

          <div style={{ marginBottom: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
              <b>Progress</b>
              <span className="hint">
                {progress.filled_regions}/{progress.total_regions} ({progress.percent}%)
              </span>
            </div>
            <div className="progress" style={{ marginTop: 6 }}>
              <div style={{ width: `${progress.percent}%` }} />
            </div>
          </div>

          <div className="color-list">
            {progress.by_number.map((entry) => (
              <button
                key={entry.number}
                className={`color-list-item ${selectedNumber === entry.number ? "active" : ""}`}
                onClick={() => {
                  setSelected(null);
                  setSelectedNumber(entry.number);
                  setMessage(
                    `Number ${entry.number} selected — ${entry.total} region(s).`,
                  );
                }}
              >
                <span
                  className="color-swatch"
                  style={{ background: entry.color_hex || "#f3f3f3" }}
                />
                <span className="color-list-main">
                  <b>Number {entry.number}</b>
                  <span className="hint">{entry.filled}/{entry.total}</span>
                </span>
                <span className="color-list-bar">
                  <span
                    style={{
                      width: `${entry.total ? (entry.filled / entry.total) * 100 : 0}%`,
                    }}
                  />
                </span>
              </button>
            ))}
          </div>

          {message && <p className="hint" style={{ marginTop: 12 }}>{message}</p>}

          <p style={{ marginTop: 12 }}>
            <a href={`${API}${template.urls.export}`} target="_blank" rel="noreferrer">
              Open export PNG
            </a>
            {" · "}
            <a href={`${API}${template.urls.label}`} download="label.png">
              Label raster
            </a>
          </p>
        </aside>
      </div>
    </section>
  );
}

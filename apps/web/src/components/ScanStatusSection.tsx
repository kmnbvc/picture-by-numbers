import type { RefObject } from "react";
import { API } from "../lib/api";
import { MAX_NUMBERS } from "../lib/types";
import type { Region, Scan } from "../lib/types";

type Props = {
  scan: Scan;
  outline: boolean;
  setOutline: (v: boolean) => void;
  imgRef: RefObject<HTMLImageElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  onImageClick: (e: React.MouseEvent<HTMLCanvasElement>) => void;
  onImageLoad: () => void;
  selected: Region | null;
  selectedNumber: number | null;
  regions: Region[];
  clearSelection: () => void;
  saveRegionNumber: () => void;
};

export function ScanStatusSection({ scan, outline, setOutline, imgRef, canvasRef, onImageClick, onImageLoad, selected, selectedNumber, regions, clearSelection, saveRegionNumber }: Props) {
  return (
    <section className="card">
      <h2><span className="step">2</span>Scan status</h2>
      <p>{scan.status === "ready" ? `Ready — ${scan.regions_total} regions, ${scan.regions_needs_review} need review` : scan.status}{scan.error ? `: ${scan.error}` : ""}</p>
      <div className="progress"><div style={{ width: scan.status === "ready" || scan.status === "failed" ? "100%" : scan.status === "running" ? "55%" : "15%" }} /></div>
      {scan.quality && <p className="hint">Quad {scan.quality.quad_detected ? "detected" : "estimated"} · coverage {Math.round((scan.quality.coverage || 0) * 100)}% · blur {Number(scan.quality.blur_variance || 0).toFixed(1)}</p>}

      {scan.status === "ready" && scan.urls && <div className="viewer">
        <div className="viewer-stage-wrap">
          <div className="viewer-stage">
            <img ref={imgRef} className="viewer-image" src={`${API}${outline ? scan.urls.outline : scan.urls.rectified}`} alt="Rectified canvas" onLoad={onImageLoad} />
            <canvas ref={canvasRef} className="viewer-overlay" onClick={onImageClick} />
          </div>
        </div>
        <aside className="viewer-info">
          <h3>Region inspector</h3>
          <p className="hint">Click a region. All regions with the same number are highlighted.</p>
          <div className="row" style={{ marginBottom: 10 }}>
            <label style={{ display: "flex", gap: 8, alignItems: "center" }}><input type="checkbox" checked={outline} onChange={e => setOutline(e.target.checked)} /> Show outlines</label>
            <button onClick={clearSelection}>Clear</button>
          </div>
          {selected ? <div style={{ display: "grid", gap: 6 }}>
            <div><span className="hint">Region</span> <b>#{selected.raster_id}</b></div>
            <div><span className="hint">Number</span> <b>{selected.number ?? "—"}</b></div>
            <div><span className="hint">State</span> {selected.manual ? <span className="badge manual">manual correction</span> : <span className="badge auto">auto from tokens</span>}</div>
            <div><span className="hint">Same number highlighted</span> <b>{selectedNumber == null ? "—" : regions.filter(r => r.number === selectedNumber).length}</b></div>
            <div className="row"><label>Number<input key={selected.id} id="region-number" type="number" min={1} max={MAX_NUMBERS} defaultValue={selected.number ?? ""} /></label><button className="primary" onClick={saveRegionNumber}>Save</button></div>
          </div> : <p className="hint">No region selected.</p>}
        </aside>
      </div>}
    </section>
  );
}

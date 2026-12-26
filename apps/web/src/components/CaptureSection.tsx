import type { RefObject } from "react";
import { GateStatus } from "./GateStatus";
import type { Gate, Point } from "../lib/types";

type Props = {
  title: string;
  setTitle: (v: string) => void;
  titleDisabled?: boolean;
  onUpload: () => void;
  file: File | null;
  gate: Gate | null;
  liveGate: Gate | null;
  cameraOn: boolean;
  cameraError: string | null;
  startCamera: () => void;
  stopCamera: () => void;
  capturePhoto: () => void;
  onFileChange: (f: File | null) => void;
  videoRef: RefObject<HTMLVideoElement | null>;
  fileUrl: string | null;
  quadPoints: Point[] | null;
  quadImageSize: { w: number; h: number } | null;
  showQuadEditor: boolean;
  setShowQuadEditor: (v: boolean) => void;
  resetQuad: () => void;
  activeQuadCorner: number;
  setActiveQuadCorner: (i: number) => void;
  nudgeActiveQuadCorner: (dx: number, dy: number) => void;
  quadImgRef: RefObject<HTMLImageElement | null>;
  onQuadPointerDown: (e: React.PointerEvent) => void;
  onQuadPointerMove: (e: React.PointerEvent) => void;
  onQuadPointerUp: (e: React.PointerEvent) => void;
};

export function CaptureSection(props: Props) {
  const { title, setTitle, titleDisabled, onUpload, file, gate, liveGate, cameraOn, cameraError, startCamera, stopCamera, capturePhoto, onFileChange, videoRef, fileUrl, quadPoints, quadImageSize, showQuadEditor, setShowQuadEditor, resetQuad, activeQuadCorner, setActiveQuadCorner, nudgeActiveQuadCorner, quadImgRef, onQuadPointerDown, onQuadPointerMove, onQuadPointerUp } = props;
  return (
    <section className="card">
      <h2><span className="step">1</span>Upload a canvas</h2>
      <p className="hint">Use your camera for live quality feedback, or pick an existing photo. Quality checks run on the client before upload.</p>
      <div className="row">
        <label>Project title<input value={title} onChange={e => setTitle(e.target.value)} maxLength={120} disabled={titleDisabled} /></label>
        <label>Canvas photo<input type="file" accept=".jpg,.jpeg,.png,.webp" onChange={async e => { onFileChange(e.target.files?.[0] || null); }} /></label>
        <button className="primary" onClick={onUpload}>Upload &amp; scan</button>
      </div>

      <div className="camera-block">
        <div className="row" style={{ marginTop: 12 }}>
          {!cameraOn ? <button onClick={startCamera}>Use camera</button> : <button onClick={stopCamera}>Stop camera</button>}
          <button onClick={capturePhoto} disabled={!cameraOn}>Capture photo</button>
          {file && <span className="hint">Selected: <b>{file.name}</b> ({Math.round(file.size / 1024)} KB)</span>}
        </div>
        {cameraError && <p className="hint" style={{ color: "var(--warn)" }}>{cameraError}</p>}
        <div className="camera-grid">
          <div>
            <video ref={videoRef} className="camera-video" playsInline muted autoPlay />
            <p className="hint" style={{ marginTop: 6 }}>Live camera preview. Capture when the metrics look good.</p>
          </div>
          <div><GateStatus g={liveGate} label="Live camera quality" /></div>
        </div>
      </div>

      <GateStatus g={gate} label="Selected/captured photo" />

      {fileUrl && quadPoints && quadImageSize && (
        <div className="quad-block">
          <div className="row" style={{ marginBottom: 10 }}>
            <label style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <input type="checkbox" checked={showQuadEditor} onChange={e => setShowQuadEditor(e.target.checked)} />
              Use manual 4-corner quad (fallback / adjustment)
            </label>
            <button onClick={resetQuad}>Reset corners</button>
            <span className="hint">{showQuadEditor ? "Drag a corner handle, or select a corner and nudge it (easier on phones)." : "Auto-detect will be used on upload. Enable this if detection fails or is inaccurate."}</span>
          </div>

          {showQuadEditor && (
            <div className="quad-toolbar">
              <div>
                <div className="hint" style={{ marginBottom: 6 }}>Active corner</div>
                <div className="quad-corner-btns">
                  {[0,1,2,3].map((i) => (
                    <button key={i} className={activeQuadCorner === i ? "active" : ""} onClick={() => setActiveQuadCorner(i)} aria-label={`Select corner ${i + 1}`}>{i + 1}</button>
                  ))}
                </div>
              </div>
              <div>
                <div className="hint" style={{ marginBottom: 6 }}>Nudge corner {activeQuadCorner + 1}</div>
                <div className="nudge-grid" aria-label="Nudge selected corner">
                  <span />
                  <button onClick={() => nudgeActiveQuadCorner(0, -10)} aria-label="Nudge up">↑</button>
                  <span />
                  <button onClick={() => nudgeActiveQuadCorner(-10, 0)} aria-label="Nudge left">←</button>
                  <button onClick={() => nudgeActiveQuadCorner(0, 10)} aria-label="Nudge down">↓</button>
                  <button onClick={() => nudgeActiveQuadCorner(10, 0)} aria-label="Nudge right">→</button>
                  <button className="small-btn" onClick={() => nudgeActiveQuadCorner(-1, 0)} aria-label="Nudge left 1px">-1x</button>
                  <button className="small-btn" onClick={() => nudgeActiveQuadCorner(0, 1)} aria-label="Nudge down 1px">+1y</button>
                  <button className="small-btn" onClick={() => nudgeActiveQuadCorner(1, 0)} aria-label="Nudge right 1px">+1x</button>
                </div>
              </div>
              <span className="hint">Tip: pinch-zoom the page if needed; the selected corner is highlighted.</span>
            </div>
          )}

          <div className="quad-editor">
            <div className="quad-stage"
              onPointerDown={showQuadEditor ? onQuadPointerDown : undefined}
              onPointerMove={showQuadEditor ? onQuadPointerMove : undefined}
              onPointerUp={showQuadEditor ? onQuadPointerUp : undefined}
              onPointerLeave={showQuadEditor ? onQuadPointerUp : undefined}
              onPointerCancel={showQuadEditor ? onQuadPointerUp : undefined}
            >
              <img ref={quadImgRef} src={fileUrl} alt="Selected canvas" className="quad-image" draggable={false} />
              <svg className="quad-svg" viewBox={`0 0 ${quadImageSize.w} ${quadImageSize.h}`} preserveAspectRatio="none">
                <polygon
                  points={quadPoints.map(p => `${p.x},${p.y}`).join(" ")}
                  fill={showQuadEditor ? "rgba(51,88,212,0.10)" : "rgba(120,120,120,0.05)"}
                  stroke={showQuadEditor ? "#3358d4" : "#999"}
                  strokeWidth={Math.max(2, quadImageSize.w / 400)}
                />
                {quadPoints.map((p, i) => {
                  const active = showQuadEditor && activeQuadCorner === i;
                  const r = Math.max(12, quadImageSize.w / (active ? 95 : 120));
                  return (
                    <g key={i} style={{ cursor: showQuadEditor ? "grab" : "default" }}>
                      <circle cx={p.x} cy={p.y} r={r + Math.max(8, quadImageSize.w / 180)} fill="transparent" />
                      <circle cx={p.x} cy={p.y} r={r} fill={active ? "#3358d4" : (showQuadEditor ? "#fff" : "#eee")} stroke={active ? "#1f3ea8" : (showQuadEditor ? "#3358d4" : "#999")} strokeWidth={Math.max(2, quadImageSize.w / 450)} />
                      <text x={p.x} y={p.y} textAnchor="middle" dominantBaseline="central" fontSize={Math.max(11, quadImageSize.w / 130)} fill={active ? "#fff" : (showQuadEditor ? "#3358d4" : "#777")} style={{ userSelect: "none", pointerEvents: "none" }}>{i + 1}</text>
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>
          <p className="hint" style={{ marginTop: 8 }}>Corner order: 1 top-left, 2 top-right, 3 bottom-right, 4 bottom-left. {showQuadEditor ? `Selected corner: ${activeQuadCorner + 1}.` : ""}</p>
        </div>
      )}
    </section>
  );
}

import type { Dispatch, RefObject, SetStateAction } from "react";
import { GateStatus } from "./GateStatus";
import type { Gate, Point } from "../lib/types";

type Props = {
  title: string;
  setTitle: (v: string) => void;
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
  quadImgRef: RefObject<HTMLImageElement | null>;
  onQuadPointerDown: (e: React.PointerEvent) => void;
  onQuadPointerMove: (e: React.PointerEvent) => void;
  onQuadPointerUp: (e: React.PointerEvent) => void;
};

export function CaptureSection(props: Props) {
  const { title, setTitle, onUpload, file, gate, liveGate, cameraOn, cameraError, startCamera, stopCamera, capturePhoto, onFileChange, videoRef, fileUrl, quadPoints, quadImageSize, showQuadEditor, setShowQuadEditor, resetQuad, quadImgRef, onQuadPointerDown, onQuadPointerMove, onQuadPointerUp } = props;
  return (
    <section className="card">
      <h2><span className="step">1</span>Upload a canvas</h2>
      <p className="hint">Use your camera for live quality feedback, or pick an existing photo. Quality checks run on the client before upload.</p>
      <div className="row">
        <label>Project title<input value={title} onChange={e => setTitle(e.target.value)} maxLength={120} /></label>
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
            <span className="hint">{showQuadEditor ? "Drag the 4 corner handles to match the canvas. This quad will be sent with upload." : "Auto-detect will be used on upload. Enable this if detection fails or is inaccurate."}</span>
          </div>
          <div className="quad-editor">
            <div className="quad-stage"
              onPointerDown={showQuadEditor ? onQuadPointerDown : undefined}
              onPointerMove={showQuadEditor ? onQuadPointerMove : undefined}
              onPointerUp={showQuadEditor ? onQuadPointerUp : undefined}
              onPointerLeave={showQuadEditor ? onQuadPointerUp : undefined}
            >
              <img ref={quadImgRef} src={fileUrl} alt="Selected canvas" className="quad-image" draggable={false} />
              <svg className="quad-svg" viewBox={`0 0 ${quadImageSize.w} ${quadImageSize.h}`} preserveAspectRatio="none">
                <polygon
                  points={quadPoints.map(p => `${p.x},${p.y}`).join(" ")}
                  fill={showQuadEditor ? "rgba(51,88,212,0.10)" : "rgba(120,120,120,0.05)"}
                  stroke={showQuadEditor ? "#3358d4" : "#999"}
                  strokeWidth={Math.max(2, quadImageSize.w / 400)}
                />
                {quadPoints.map((p, i) => (
                  <g key={i}>
                    <circle cx={p.x} cy={p.y} r={Math.max(10, quadImageSize.w / 120)} fill={showQuadEditor ? "#fff" : "#eee"} stroke={showQuadEditor ? "#3358d4" : "#999"} strokeWidth={Math.max(2, quadImageSize.w / 500)} />
                    <text x={p.x} y={p.y} textAnchor="middle" dominantBaseline="central" fontSize={Math.max(10, quadImageSize.w / 140)} fill={showQuadEditor ? "#3358d4" : "#777"} style={{ userSelect: "none" }}>{i + 1}</text>
                  </g>
                ))}
              </svg>
            </div>
          </div>
          <p className="hint" style={{ marginTop: 8 }}>Corner order: 1 top-left, 2 top-right, 3 bottom-right, 4 bottom-left.</p>
        </div>
      )}
    </section>
  );
}

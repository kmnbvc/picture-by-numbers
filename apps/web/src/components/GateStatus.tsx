import type { Gate } from "../lib/types";

export function GateStatus({ g, label }: { g: Gate | null; label: string }) {
  if (!g) return <div className="hint">{label}: waiting for image/camera...</div>;
  return (
    <div className="gate">
      <div><b>{label}</b> {g.ok ? <span className="good">(looks good)</span> : <span className="bad">(needs attention)</span>}</div>
      <div>Resolution: <b>{g.width}×{g.height}</b> {g.width>=1600 && g.height>=1600 ? <span className="good">(ok)</span> : <span className="bad">(low; aim for 1600px+)</span>}</div>
      <div>Blur variance: <b>{g.blurVariance}</b> {g.blurVariance>=120 ? <span className="good">(sharp enough)</span> : <span className="bad">(blurry / low detail)</span>}</div>
      <div>Glare ratio: <b>{g.glareRatio}</b> {g.glareRatio<0.08 ? <span className="good">(ok)</span> : <span className="bad">(possible glare)</span>}</div>
    </div>
  );
}

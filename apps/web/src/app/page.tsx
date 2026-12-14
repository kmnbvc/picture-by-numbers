"use client";

import { useEffect, useMemo, useRef, useState } from "react";

type Scan = any;
type Region = any;
type Cluster = any;
type Gate = { width: number; height: number; blurVariance: number; glareRatio: number; ok: boolean };
type Point = { x: number; y: number };

const API = process.env.NEXT_PUBLIC_API_BASE || "";

function defaultQuad(w: number, h: number): Point[] {
  const m = Math.round(Math.min(w, h) * 0.06);
  return [
    { x: m, y: m },
    { x: w - m, y: m },
    { x: w - m, y: h - m },
    { x: m, y: h - m },
  ];
}

function clampPoint(p: Point, w: number, h: number): Point {
  return { x: Math.min(w - 1, Math.max(0, p.x)), y: Math.min(h - 1, Math.max(0, p.y)) };
}

// Try preferred camera settings first, then progressively simpler constraints.
// Some browsers report NotFoundError for high-resolution/environment requests
// even when a basic camera stream would work.
const CAMERA_CONSTRAINTS: MediaStreamConstraints[] = [
  { video: { facingMode: { ideal: "environment" }, width: { ideal: 2560 }, height: { ideal: 1920 } }, audio: false },
  { video: { facingMode: { ideal: "environment" } }, audio: false },
  { video: true, audio: false },
];

async function openCameraStream(): Promise<MediaStream> {
  let lastError: any = null;
  for (const constraints of CAMERA_CONSTRAINTS) {
    try {
      return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err: any) {
      lastError = err;
      // Permission/secure-context errors will not be fixed by changing constraints.
      if (err?.name === "NotAllowedError" || err?.name === "SecurityError") throw err;
      // NotFoundError / OverconstrainedError: retry with simpler constraints.
    }
  }
  throw lastError || new Error("Could not start camera.");
}

async function cameraErrorMessage(err: any): Promise<string> {
  let videoInputs = 0;
  try {
    videoInputs = (await navigator.mediaDevices.enumerateDevices())
      .filter((device) => device.kind === "videoinput").length;
  } catch {
    // Device enumeration can be blocked; keep a generic message below.
  }

  if (err?.name === "NotAllowedError") {
    return "Camera permission was denied. Allow camera access in your browser settings, or choose a photo file instead.";
  }
  if (err?.name === "NotFoundError") {
    return videoInputs
      ? "No usable camera was found. Connect/enable a camera, or choose a photo file instead."
      : "No camera is available on this device/browser. Choose a photo file instead.";
  }
  if (err?.name === "NotReadableError") {
    return "The camera is already in use or unavailable. Close other apps using it, or choose a photo file instead.";
  }
  if (err?.name === "OverconstrainedError") {
    return "This camera cannot provide the requested video settings. Try again, or choose a photo file instead.";
  }
  if (err?.name === "SecurityError") {
    return "Camera access requires HTTPS or localhost. Open the app over HTTPS/localhost, or choose a photo file instead.";
  }
  return `${err?.message || "Could not start the camera."} Choose a photo file instead.`;
}

async function api(path: string, options: RequestInit = {}) {
  const res = await fetch(`${API}${path}`, { credentials: "include", ...options });
  const text = await res.text();
  let payload: any = null;
  if (text) { try { payload = JSON.parse(text); } catch { payload = text; } }
  if (!res.ok) throw new Error(payload?.detail || `${res.status} ${res.statusText}`);
  return payload;
}

function analyzeImageData(data: Uint8ClampedArray, width: number, height: number, sourceWidth = width, sourceHeight = height): Gate {
  // blur proxy: variance of a simple gradient magnitude; glare: ratio of near-white pixels.
  let sum = 0, sum2 = 0, count = 0, bright = 0;
  for (let y = 1; y < height - 1; y += 2) {
    for (let x = 1; x < width - 1; x += 2) {
      const i = (y * width + x) * 4;
      const g = (data[i] + data[i + 1] + data[i + 2]) / 3;
      const gx = ((data[i + 4] + data[i + 5] + data[i + 6]) / 3) - ((data[i - 4] + data[i - 3] + data[i - 2]) / 3);
      const gy = ((data[i + width * 4] + data[i + width * 4 + 1] + data[i + width * 4 + 2]) / 3) - ((data[i - width * 4] + data[i - width * 4 + 1] + data[i - width * 4 + 2]) / 3);
      const v = Math.abs(gx) + Math.abs(gy);
      sum += v; sum2 += v * v; count++;
      if (g > 245) bright++;
    }
  }
  const mean = count ? sum / count : 0;
  const variance = count ? (sum2 / count) - mean * mean : 0;
  const glare = count ? bright / count : 0;
  return {
    width: sourceWidth,
    height: sourceHeight,
    blurVariance: Number(variance.toFixed(1)),
    glareRatio: Number(glare.toFixed(4)),
    ok: sourceWidth >= 1600 && sourceHeight >= 1600 && variance >= 120 && glare < 0.08,
  };
}

function drawBitmapToCanvas(
  ctx: CanvasRenderingContext2D,
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  max = 800,
) {
  const scale = Math.min(1, max / Math.max(sourceWidth, sourceHeight));
  const w = Math.max(2, Math.round(sourceWidth * scale));
  const h = Math.max(2, Math.round(sourceHeight * scale));
  ctx.canvas.width = w;
  ctx.canvas.height = h;
  ctx.drawImage(source, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}

export default function Home() {
  const [title, setTitle] = useState("My kit");
  const [file, setFile] = useState<File | null>(null);
  const [scan, setScan] = useState<Scan | null>(null);
  const [clusters, setClusters] = useState<Cluster[]>([]);
  const [tokens, setTokens] = useState<any[]>([]);
  const [tokenFilter, setTokenFilter] = useState<"all" | "low" | "needs-review">("needs-review");
  const [expandedClusters, setExpandedClusters] = useState<Set<number>>(new Set());
  const [regions, setRegions] = useState<Region[]>([]);
  const [numbers, setNumbers] = useState<any[]>([]);
  const [presets, setPresets] = useState<any[]>([]);
  const [presetId, setPresetId] = useState("");
  const [selected, setSelected] = useState<Region | null>(null);
  const [selectedNumber, setSelectedNumber] = useState<number | null>(null);
  const [toast, setToast] = useState<{msg:string;kind?:string}|null>(null);
  const [outline, setOutline] = useState(false);
  const [template, setTemplate] = useState<any>(null);
  const [gate, setGate] = useState<Gate | null>(null);
  const [liveGate, setLiveGate] = useState<Gate | null>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [fileUrl, setFileUrl] = useState<string | null>(null);
  const [quadPoints, setQuadPoints] = useState<Point[] | null>(null);
  const [quadImageSize, setQuadImageSize] = useState<{w:number;h:number} | null>(null);
  const [showQuadEditor, setShowQuadEditor] = useState(false);
  const [quadDragIdx, setQuadDragIdx] = useState<number | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRef = useRef<ImageData | null>(null);
  const pollRef = useRef<any>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const liveTimerRef = useRef<any>(null);
  const quadImgRef = useRef<HTMLImageElement>(null);
  const fileUrlRef = useRef<string | null>(null);

  const showToast = (msg: string, kind?: string) => { setToast({msg,kind}); setTimeout(()=>setToast(null), 4000); };
  const selectedRegions = useMemo(() => selectedNumber == null ? (selected ? [selected] : []) : regions.filter(r => r.number === selectedNumber), [regions, selected, selectedNumber]);

  useEffect(() => { api("/v1/palettes").then((p)=>{setPresets(p); setPresetId(p[0]?.id||"");}).catch(e=>showToast(e.message,"error")); }, []);

  useEffect(() => () => {
    if (pollRef.current) clearTimeout(pollRef.current);
    if (liveTimerRef.current) clearInterval(liveTimerRef.current);
    if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    if (fileUrlRef.current) URL.revokeObjectURL(fileUrlRef.current);
  }, []);

  function setSelectedFile(f: File | null) {
    setFile(f);
    if (fileUrlRef.current) { URL.revokeObjectURL(fileUrlRef.current); fileUrlRef.current = null; }
    if (f) {
      const url = URL.createObjectURL(f);
      fileUrlRef.current = url;
      setFileUrl(url);
    } else {
      setFileUrl(null);
      setQuadPoints(null);
      setQuadImageSize(null);
    }
  }

  async function runCaptureGate(f: File) {
    const url = URL.createObjectURL(f);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const c = document.createElement("canvas");
      const ctx = c.getContext("2d", { willReadFrequently: true })!;
      const d = drawBitmapToCanvas(ctx, img, img.naturalWidth, img.naturalHeight);
      const result = analyzeImageData(d.data, d.width, d.height, img.naturalWidth, img.naturalHeight);
      setGate(result);
      // Initialize manual quad editor to image corners (user can adjust before upload).
      setQuadPoints((prev) => {
        // Keep existing points if they belong to same image dimensions and user already adjusted.
        if (prev && quadImageSize && quadImageSize.w === img.naturalWidth && quadImageSize.h === img.naturalHeight) return prev;
        return defaultQuad(img.naturalWidth, img.naturalHeight);
      });
      setQuadImageSize({ w: img.naturalWidth, h: img.naturalHeight });
      return result;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function stopCamera() {
    if (liveTimerRef.current) { clearInterval(liveTimerRef.current); liveTimerRef.current = null; }
    if (streamRef.current) { streamRef.current.getTracks().forEach(t => t.stop()); streamRef.current = null; }
    if (videoRef.current) { videoRef.current.srcObject = null; }
    setCameraOn(false);
  }

  function sampleLiveQuality() {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
    const canvas = liveCanvasRef.current || document.createElement("canvas");
    liveCanvasRef.current = canvas;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const d = drawBitmapToCanvas(ctx, video, video.videoWidth, video.videoHeight);
    setLiveGate(analyzeImageData(d.data, d.width, d.height, video.videoWidth, video.videoHeight));
  }

  async function startCamera() {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      const msg = "Camera access requires HTTPS/localhost and a browser with getUserMedia support. Choose a photo file instead.";
      setCameraError(msg);
      showToast(msg, "error");
      return;
    }
    try {
      stopCamera();
      const stream = await openCameraStream();
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error("Video element not ready");
      video.srcObject = stream;
      await video.play();
      setCameraOn(true);
      sampleLiveQuality();
      liveTimerRef.current = setInterval(sampleLiveQuality, 700);
    } catch (err: any) {
      stopCamera();
      const msg = await cameraErrorMessage(err);
      setCameraError(msg);
      showToast(msg, "error");
    }
  }

  async function capturePhoto() {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      showToast("Camera is not ready yet.", "error"); return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob: Blob | null = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.95));
    if (!blob) { showToast("Could not capture photo.", "error"); return; }
    const captured = new File([blob], `capture-${Date.now()}.jpg`, { type: "image/jpeg" });
    setSelectedFile(captured);
    await runCaptureGate(captured);
    showToast("Photo captured. Review quality / adjust corners if needed, then upload & scan.", "ok");
  }

  async function refreshScan(scanId: number) {
    const s = await api(`/v1/scans/${scanId}`);
    setScan(s);
    if (s.status === "queued" || s.status === "running") {
      pollRef.current = setTimeout(() => refreshScan(scanId), 1000);
    } else if (s.status === "ready") {
      const [c, t, r] = await Promise.all([
        api(`/v1/scans/${scanId}/clusters`),
        api(`/v1/scans/${scanId}/tokens`),
        api(`/v1/scans/${scanId}/regions`),
      ]);
      setClusters(c.clusters || []); setTokens(t.tokens || []); setRegions(r.regions || []); setNumbers(r.numbers || []);
      // load label raster for fast hit testing
      const labelImg = new Image();
      labelImg.crossOrigin = "anonymous";
      labelImg.src = `${API}${s.urls.label}`;
      await labelImg.decode();
      const lc = document.createElement("canvas"); lc.width=labelImg.naturalWidth; lc.height=labelImg.naturalHeight;
      const lctx = lc.getContext("2d", {willReadFrequently:true})!;
      lctx.drawImage(labelImg,0,0);
      labelRef.current = lctx.getImageData(0,0,lc.width,lc.height);
      drawOverlay(s, r.regions || [], selected?.raster_id ?? null, selectedNumber);
    } else if (s.status === "failed") {
      showToast(s.error || "Scan failed", "error");
    }
  }

  function drawOverlay(s: Scan, regs: Region[], selectedRasterId: number | null, selNumber: number | null) {
    const img = imgRef.current; const canvas = canvasRef.current; if (!img || !canvas || !s) return;
    const w = s.width || img.naturalWidth; const h = s.height || img.naturalHeight;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d")!; ctx.clearRect(0,0,w,h);
    const same = selNumber == null ? [] : regs.filter((r:Region)=>r.number===selNumber);
    for (const r of same) drawPoly(ctx, r.polygon, "rgba(64,156,255,0.18)", "rgba(51,88,212,0.55)", Math.max(2,w/700));
    const sel = selectedRasterId == null ? null : regs.find((r:Region)=>r.raster_id===selectedRasterId);
    if (sel) drawPoly(ctx, sel.polygon, "rgba(255,214,0,0.32)", "rgba(255,140,0,0.95)", Math.max(2.5,w/450));
    ctx.font = `bold ${Math.max(12,w/95)}px system-ui`; ctx.textAlign="center"; ctx.textBaseline="middle"; ctx.lineWidth=3;
    for (const r of [...same, ...(sel && !same.find((x:Region)=>x.raster_id===sel.raster_id) ? [sel] : [])]) {
      const [cx,cy]=r.centroid||[0,0]; const label=r.number==null?"?":String(r.number);
      ctx.strokeStyle="rgba(255,255,255,0.9)"; ctx.strokeText(label,cx,cy); ctx.fillStyle="#1d2229"; ctx.fillText(label,cx,cy);
    }
  }
  function drawPoly(ctx: CanvasRenderingContext2D, poly: number[][], fill:string, stroke:string, lw:number) {
    if (!poly || poly.length < 3) return;
    ctx.save(); ctx.beginPath(); poly.forEach(([x,y],i)=> i?ctx.lineTo(x,y):ctx.moveTo(x,y)); ctx.closePath();
    ctx.fillStyle=fill; ctx.strokeStyle=stroke; ctx.lineWidth=lw; ctx.fill(); ctx.stroke(); ctx.restore();
  }

  useEffect(() => { if (scan?.status==="ready") drawOverlay(scan, regions, selected?.raster_id ?? null, selectedNumber); }, [scan, regions, selected, selectedNumber]);

  function localPointFromQuadEvent(e: React.PointerEvent) {
    const img = quadImgRef.current!;
    const rect = img.getBoundingClientRect();
    const w = quadImageSize?.w || img.naturalWidth;
    const h = quadImageSize?.h || img.naturalHeight;
    return clampPoint({
      x: (e.clientX - rect.left) * (w / rect.width),
      y: (e.clientY - rect.top) * (h / rect.height),
    }, w, h);
  }

  function onQuadPointerDown(e: React.PointerEvent) {
    if (!quadPoints || !quadImageSize) return;
    const p = localPointFromQuadEvent(e);
    let best = -1;
    let bestDist = Infinity;
    for (let i = 0; i < quadPoints.length; i++) {
      const dx = quadPoints[i].x - p.x;
      const dy = quadPoints[i].y - p.y;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < bestDist) { bestDist = d; best = i; }
    }
    // Only grab if reasonably close (in image pixels) to avoid accidental moves.
    const threshold = Math.max(30, Math.min(quadImageSize.w, quadImageSize.h) * 0.05);
    if (best >= 0 && bestDist <= threshold) {
      setQuadDragIdx(best);
      (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    }
  }

  function onQuadPointerMove(e: React.PointerEvent) {
    if (quadDragIdx == null || !quadPoints || !quadImageSize) return;
    const p = localPointFromQuadEvent(e);
    setQuadPoints(quadPoints.map((pt, i) => i === quadDragIdx ? p : pt));
  }

  function onQuadPointerUp(e: React.PointerEvent) {
    if (quadDragIdx != null) {
      setQuadDragIdx(null);
      (e.currentTarget as HTMLElement).releasePointerCapture?.(e.pointerId);
    }
  }

  async function onUpload() {
    if (!file) return showToast("Choose or capture a photo first", "error");
    const g = gate || await runCaptureGate(file);
    if (!g.ok) showToast("Capture quality looks low; upload will still work, but results may need review.", "error");
    try {
      const project = await api("/v1/projects", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({title})});
      const form = new FormData(); form.append("file", file);
      const quadParam = (showQuadEditor && quadPoints && quadPoints.length === 4)
        ? `?quad=${encodeURIComponent(JSON.stringify(quadPoints.map(p => [Math.round(p.x), Math.round(p.y)])))}`
        : "";
      const s = await api(`/v1/projects/${project.id}/scans${quadParam}`, {method:"POST", body: form});
      setScan(s); setClusters([]); setRegions([]); setNumbers([]); setTemplate(null); setSelected(null); setSelectedNumber(null);
      refreshScan(s.id);
    } catch (e:any) { showToast(e.message, "error"); }
  }

  function pointFromEvent(e: React.MouseEvent) {
    const img = imgRef.current!; const rect = img.getBoundingClientRect();
    const w = scan.width || img.naturalWidth; const h = scan.height || img.naturalHeight;
    const x = Math.min(w-1, Math.max(0, Math.floor((e.clientX-rect.left) * w/rect.width)));
    const y = Math.min(h-1, Math.max(0, Math.floor((e.clientY-rect.top) * h/rect.height)));
    return {x,y};
  }

  async function onImageClick(e: React.MouseEvent) {
    if (!scan || scan.status !== "ready") return;
    const {x,y} = pointFromEvent(e);
    const d = labelRef.current;
    if (d) {
      const off = (y*d.width+x)*4;
      const rasterId = d.data[off] | (d.data[off+1]<<8) | (d.data[off+2]<<16);
      const region = regions.find(r=>r.raster_id===rasterId);
      if (region) { setSelected(region); setSelectedNumber(region.number ?? null); return; }
    }
    try {
      const hit = await api(`/v1/scans/${scan.id}/region-at?x=${x}&y=${y}`);
      if (hit.region) { setSelected(hit.region); setSelectedNumber(hit.region.number ?? null); }
      else { setSelected(null); setSelectedNumber(null); }
    } catch (err:any) { showToast(err.message, "error"); }
  }

  async function saveRegionNumber() {
    if (!selected) return;
    const input = (document.getElementById("region-number") as HTMLInputElement).value;
    const label = Number(input); if (!label) return;
    await saveSpecificRegion(selected.id, label);
  }

  async function saveSpecificRegion(regionId: number, label: number) {
    if (!label || !scan) return;
    const updated = await api(`/v1/scans/${scan.id}/regions/${regionId}`, {method:"PATCH", headers:{"Content-Type":"application/json"}, body: JSON.stringify({label})});
    setSelected(updated); setSelectedNumber(updated.number ?? null);
    const r = await api(`/v1/scans/${scan.id}/regions`); setRegions(r.regions||[]); setNumbers(r.numbers||[]);
    const s = await api(`/v1/scans/${scan.id}`); setScan(s);
    showToast(`Region ${updated.raster_id} set to ${label}`, "ok");
  }

  async function refreshReview() {
    if (!scan) return;
    const [c, t, r, s] = await Promise.all([
      api(`/v1/scans/${scan.id}/clusters`),
      api(`/v1/scans/${scan.id}/tokens`),
      api(`/v1/scans/${scan.id}/regions`),
      api(`/v1/scans/${scan.id}`),
    ]);
    setClusters(c.clusters||[]); setTokens(t.tokens||[]); setRegions(r.regions||[]); setNumbers(r.numbers||[]); setScan(s);
  }

  async function applyCluster(clusterId:number, value:string) {
    const label = Number(value); if (!label) return;
    try {
      await api(`/v1/scans/${scan.id}/clusters/${clusterId}`, {method:"PATCH", headers:{"Content-Type":"application/json"}, body: JSON.stringify({label})});
      await refreshReview();
      showToast(`Cluster ${clusterId} set to ${label} (manual)`, "ok");
    } catch (e:any) { showToast(e.message, "error"); }
  }

  async function applyToken(tokenId:number, value:string) {
    const label = Number(value); if (!label) return;
    try {
      await api(`/v1/scans/${scan.id}/tokens/${tokenId}`, {method:"PATCH", headers:{"Content-Type":"application/json"}, body: JSON.stringify({label})});
      await refreshReview();
      showToast(`Token ${tokenId} set to ${label} (manual)`, "ok");
    } catch (e:any) { showToast(e.message, "error"); }
  }

  function confidenceLabel(confidence: number) {
    const pct = Math.round((confidence||0)*100);
    return pct >= 85 ? "high" : pct >= 60 ? "medium" : "low";
  }

  function sourceBadge(token: any) {
    if (token.label_state === "manual" || token.label_manual) return <span className="badge manual">manual</span>;
    if (token.label_state === "needs-review" || token.label == null) return <span className="badge needs">needs review</span>;
    return <span className="badge auto">auto · {token.label_source || "ocr"}</span>;
  }

  async function savePalette() {
    const entries:any = {};
    for (const n of numbers) {
      const hex = (document.getElementById(`color-${n.number}`) as HTMLInputElement)?.value;
      const name = (document.getElementById(`name-${n.number}`) as HTMLInputElement)?.value || `Color ${n.number}`;
      if (hex) entries[String(n.number)] = {hex, name};
    }
    await api(`/v1/scans/${scan.id}/palette`, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({entries})});
    showToast("Palette saved", "ok");
  }

  async function finalize() {
    try {
      const t = await api(`/v1/scans/${scan.id}/finalize`, {method:"POST"});
      setTemplate(t); showToast("Template finalized", "ok");
    } catch (e:any) { showToast(e.message, "error"); }
  }

  const preset = presets.find(p=>p.id===presetId);

  function GateStatus({ g, label }: { g: Gate | null; label: string }) {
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

  return (
    <>
      <header>
        <h1>Picture by Numbers</h1>
        <p>Production port (M1): Next.js UI + FastAPI + worker + Docker/Postgres-ready stack.</p>
      </header>
      <main>
        <section className="card">
          <h2><span className="step">1</span>Upload a canvas</h2>
          <p className="hint">Use your camera for live quality feedback, or pick an existing photo. Quality checks run on the client before upload.</p>
          <div className="row">
            <label>Project title<input value={title} onChange={e=>setTitle(e.target.value)} maxLength={120}/></label>
            <label>Canvas photo<input type="file" accept=".jpg,.jpeg,.png,.webp" onChange={async e=>{const f=e.target.files?.[0]||null; setSelectedFile(f); if(f) { await runCaptureGate(f); }}}/></label>
            <button className="primary" onClick={onUpload}>Upload &amp; scan</button>
          </div>

          <div className="camera-block">
            <div className="row" style={{marginTop:12}}>
              {!cameraOn ? <button onClick={startCamera}>Use camera</button> : <button onClick={stopCamera}>Stop camera</button>}
              <button onClick={capturePhoto} disabled={!cameraOn}>Capture photo</button>
              {file && <span className="hint">Selected: <b>{file.name}</b> ({Math.round(file.size/1024)} KB)</span>}
            </div>
            {cameraError && <p className="hint" style={{color:"var(--warn)"}}>{cameraError}</p>}
            <div className="camera-grid">
              <div>
                <video ref={videoRef} className="camera-video" playsInline muted autoPlay />
                <p className="hint" style={{marginTop:6}}>Live camera preview. Capture when the metrics look good.</p>
              </div>
              <div>
                <GateStatus g={liveGate} label="Live camera quality" />
              </div>
            </div>
          </div>

          <GateStatus g={gate} label="Selected/captured photo" />

          {fileUrl && quadPoints && quadImageSize && (
            <div className="quad-block">
              <div className="row" style={{marginBottom:10}}>
                <label style={{display:"flex",gap:8,alignItems:"center"}}>
                  <input type="checkbox" checked={showQuadEditor} onChange={e=>setShowQuadEditor(e.target.checked)} />
                  Use manual 4-corner quad (fallback / adjustment)
                </label>
                <button onClick={()=>setQuadPoints(defaultQuad(quadImageSize.w, quadImageSize.h))}>Reset corners</button>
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
                      points={quadPoints.map(p=>`${p.x},${p.y}`).join(" ")}
                      fill={showQuadEditor ? "rgba(51,88,212,0.10)" : "rgba(120,120,120,0.05)"}
                      stroke={showQuadEditor ? "#3358d4" : "#999"}
                      strokeWidth={Math.max(2, quadImageSize.w / 400)}
                    />
                    {quadPoints.map((p, i) => (
                      <g key={i}>
                        <circle cx={p.x} cy={p.y} r={Math.max(10, quadImageSize.w / 120)} fill={showQuadEditor ? "#fff" : "#eee"} stroke={showQuadEditor ? "#3358d4" : "#999"} strokeWidth={Math.max(2, quadImageSize.w / 500)} />
                        <text x={p.x} y={p.y} textAnchor="middle" dominantBaseline="central" fontSize={Math.max(10, quadImageSize.w / 140)} fill={showQuadEditor ? "#3358d4" : "#777"} style={{userSelect:"none"}}>{i+1}</text>
                      </g>
                    ))}
                  </svg>
                </div>
              </div>
              <p className="hint" style={{marginTop:8}}>Corner order: 1 top-left, 2 top-right, 3 bottom-right, 4 bottom-left.</p>
            </div>
          )}
        </section>

        {scan && <section className="card">
          <h2><span className="step">2</span>Scan status</h2>
          <p>{scan.status === "ready" ? `Ready — ${scan.regions_total} regions, ${scan.regions_needs_review} need review` : scan.status}{scan.error ? `: ${scan.error}` : ""}</p>
          <div className="progress"><div style={{width: scan.status==="ready"||scan.status==="failed"?"100%":scan.status==="running"?"55%":"15%"}}/></div>
          {scan.quality && <p className="hint">Quad {scan.quality.quad_detected?"detected":"estimated"} · coverage {Math.round((scan.quality.coverage||0)*100)}% · blur {Number(scan.quality.blur_variance||0).toFixed(1)}</p>}

          {scan.status === "ready" && <div className="viewer">
            <div className="viewer-stage-wrap">
              <div className="viewer-stage">
                <img ref={imgRef} className="viewer-image" src={`${API}${outline ? scan.urls.outline : scan.urls.rectified}`} alt="Rectified canvas" onLoad={()=>drawOverlay(scan,regions,selected?.raster_id??null,selectedNumber)} />
                <canvas ref={canvasRef} className="viewer-overlay" onClick={onImageClick} />
              </div>
            </div>
            <aside className="viewer-info">
              <h3>Region inspector</h3>
              <p className="hint">Click a region. All regions with the same number are highlighted.</p>
              <div className="row" style={{marginBottom:10}}>
                <label style={{display:"flex",gap:8,alignItems:"center"}}><input type="checkbox" checked={outline} onChange={e=>setOutline(e.target.checked)}/> Show outlines</label>
                <button onClick={()=>{setSelected(null); setSelectedNumber(null);}}>Clear</button>
              </div>
              {selected ? <div style={{display:"grid",gap:6}}>
                <div><span className="hint">Region</span> <b>#{selected.raster_id}</b></div>
                <div><span className="hint">Number</span> <b>{selected.number ?? "—"}</b></div>
                <div><span className="hint">State</span> {selected.manual ? <span className="badge manual">manual correction</span> : <span className="badge auto">auto from tokens</span>}</div>
                <div><span className="hint">Same number highlighted</span> <b>{selectedNumber==null?"—":regions.filter(r=>r.number===selectedNumber).length}</b></div>
                <div className="row"><label>Number<input key={selected.id} id="region-number" type="number" min={1} max={24} defaultValue={selected.number ?? ""}/></label><button className="primary" onClick={saveRegionNumber}>Save</button></div>
              </div> : <p className="hint">No region selected.</p>}
            </aside>
          </div>}
        </section>}

        {(clusters.length>0 || regions.some((r:any)=>r.needs_review)) && <section className="card">
          <h2><span className="step">3</span>Review numbers</h2>
          <p className="hint">OCR suggestions are applied automatically where confident. Fix clusters/tokens here; click the image to correct specific regions.</p>
          <div className="cluster-grid">
            {clusters.map((c:any)=> {
              const expanded = expandedClusters.has(c.id);
              const manual = c.label_manual_count > 0;
              return <div key={c.id} className={`cluster ${c.needs_review?"needs-review":""} ${manual?"manual-cluster":""}`}>
                <img src={`${API}${c.medoid_url}`} alt="crop" />
                <div><b>{c.needs_review?"Needs review":`Number ${c.label}`}</b> {manual ? <span className="badge manual">manual</span> : <span className="badge auto">auto</span>}</div>
                <div className="hint">{c.size} tokens · {(c.confidence*100).toFixed(0)}% · {confidenceLabel(c.confidence)} confidence</div>
                <div className="row">
                  <input type="number" min={1} max={24} defaultValue={c.needs_review?"":c.label} id={`cluster-${c.id}`} style={{width:76}}/>
                  <button onClick={()=>applyCluster(c.id,(document.getElementById(`cluster-${c.id}`) as HTMLInputElement).value)}>Apply to all</button>
                  <button onClick={()=>setExpandedClusters(prev => { const next = new Set(prev); if (next.has(c.id)) next.delete(c.id); else next.add(c.id); return next; })}>
                    {expanded ? "Hide tokens" : `Tokens (${c.tokens?.length || 0})`}
                  </button>
                </div>
                {expanded && <div className="token-list">
                  {(c.tokens || []).map((t:any) => (
                    <div className="token-row" key={t.id}>
                      <img src={t.crop_url} alt={`token ${t.id}`} />
                      <div className="token-meta">
                        <div><b>Token {t.id}</b> · region {t.raster_id || "—"}</div>
                        <div className="hint">suggestion {t.suggestion ?? "—"} · {(t.confidence*100).toFixed(0)}% · {confidenceLabel(t.confidence)}</div>
                        <div>{sourceBadge(t)}</div>
                      </div>
                      <div className="row">
                        <input type="number" min={1} max={24} defaultValue={t.label ?? t.suggestion ?? ""} id={`token-${t.id}`} style={{width:70}}/>
                        <button onClick={()=>applyToken(t.id,(document.getElementById(`token-${t.id}`) as HTMLInputElement).value)}>Save</button>
                      </div>
                    </div>
                  ))}
                </div>}
              </div>;
            })}
          </div>

          {tokens.length > 0 && <div className="token-review-panel">
            <div className="row" style={{marginBottom:10}}>
              <b>Token-level review</b>
              <select value={tokenFilter} onChange={e=>setTokenFilter(e.target.value as any)}>
                <option value="needs-review">Needs review</option>
                <option value="low">Low confidence (&lt;60%)</option>
                <option value="all">All tokens</option>
              </select>
              <span className="hint">{tokens.length} tokens total</span>
            </div>
            <div className="token-grid">
              {tokens.filter((t:any) => tokenFilter === "all"
                || (tokenFilter === "low" && (t.confidence||0) < 0.6)
                || (tokenFilter === "needs-review" && (t.label == null || t.label_state === "needs-review"))
              ).map((t:any) => (
                <div className="token-tile" key={t.id}>
                  <img src={t.crop_url} alt={`token ${t.id}`} />
                  <div className="hint">#{t.id} · {t.raster_id || "—"}</div>
                  <div>{(t.confidence*100).toFixed(0)}% · {confidenceLabel(t.confidence)}</div>
                  <div>{sourceBadge(t)}</div>
                  <div className="row">
                    <input type="number" min={1} max={24} defaultValue={t.label ?? t.suggestion ?? ""} id={`tile-token-${t.id}`} style={{width:64}}/>
                    <button onClick={()=>applyToken(t.id,(document.getElementById(`tile-token-${t.id}`) as HTMLInputElement).value)}>Save</button>
                  </div>
                </div>
              ))}
            </div>
            {tokens.filter((t:any) => tokenFilter === "all"
              || (tokenFilter === "low" && (t.confidence||0) < 0.6)
              || (tokenFilter === "needs-review" && (t.label == null || t.label_state === "needs-review"))
            ).length === 0 && <p className="hint">No tokens match this filter.</p>}
          </div>}

          {regions.some((r:any)=>r.needs_review) && <div style={{marginTop:18, paddingTop:14, borderTop:"1px solid #e2e5ea"}}>
            <h3 style={{margin:"0 0 6px", fontSize:15}}>Regions needing a number</h3>
            <p className="hint">These regions have no parsed/assigned number. Click “Show” to highlight them on the image, then enter a number.</p>
            <div className="palette-rows">
              {regions.filter((r:any)=>r.needs_review).map((r:any)=> (
                <div className="palette-row" key={r.id} style={selected?.id===r.id?{borderColor:"#f0b429", background:"#fffaf0"}:undefined}>
                  <b style={{minWidth:90}}>Region {r.raster_id}</b>
                  <span className="hint">{Math.round(r.area_px)} px²</span>
                  <button onClick={()=>{setSelected(r); setSelectedNumber(r.number ?? null); window.scrollTo({top:0, behavior:"smooth"});}}>Show</button>
                  <input type="number" min={1} max={24} defaultValue={r.number ?? ""} id={`region-needs-${r.id}`} style={{width:76}} />
                  <button className="primary" onClick={()=>{
                    const v = Number((document.getElementById(`region-needs-${r.id}`) as HTMLInputElement).value);
                    if (!v) return showToast("Enter a number first", "error");
                    saveSpecificRegion(r.id, v);
                  }}>Save</button>
                </div>
              ))}
            </div>
          </div>}
        </section>}

        {numbers.length>0 && <section className="card">
          <h2><span className="step">4</span>Map numbers to colors</h2>
          <div className="row">
            <label>Preset<select value={presetId} onChange={e=>setPresetId(e.target.value)}>{presets.map((p:any)=><option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
            <button onClick={()=>{ // apply preset to inputs
              const p=presets.find((x:any)=>x.id===presetId); if(!p) return;
              for(const n of numbers){ const e=p.entries[String(n.number)]||p.entries[String(((n.number-1)%24)+1)]; const c=document.getElementById(`color-${n.number}`) as HTMLInputElement; const nm=document.getElementById(`name-${n.number}`) as HTMLInputElement; if(c&&e) c.value=e.hex; if(nm&&e) nm.value=e.name; }
            }}>Apply preset</button>
          </div>
          <div className="palette-rows">
            {numbers.map((n:any)=>{
              const e=preset?.entries?.[String(n.number)] || {hex:"#CCCCCC",name:`Color ${n.number}`};
              return <div className="palette-row" key={n.number}>
                <b style={{minWidth:90}}>Number {n.number}</b>
                <span className="hint">{n.count} regions</span>
                <input id={`color-${n.number}`} type="color" defaultValue={e.hex} />
                <input id={`name-${n.number}`} type="text" defaultValue={e.name} style={{flex:1}} />
              </div>;
            })}
          </div>
          <div className="row"><button onClick={savePalette}>Save palette</button><button className="primary" onClick={finalize}>Finalize template</button></div>
        </section>}

        {template && <section className="card">
          <h2><span className="step">5</span>Template ready</h2>
          <p>Template #{template.id} · {template.regions?.length} regions · {Object.keys(template.number_to_color||{}).length} colors</p>
          <img className="preview" src={`${API}${template.urls.export}`} alt="Template export" />
          <p><a href={`${API}${template.urls.label}`} download="label.png">Download RGB label raster</a></p>
        </section>}
      </main>
      {toast && <div className={`toast ${toast.kind||""}`}>{toast.msg}</div>}
    </>
  );
}

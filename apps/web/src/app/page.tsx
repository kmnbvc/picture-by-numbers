"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CaptureSection } from "../components/CaptureSection";
import { PaletteSection } from "../components/PaletteSection";
import { ProjectList } from "../components/ProjectList";
import { ReviewSection } from "../components/ReviewSection";
import { ScanStatusSection } from "../components/ScanStatusSection";
import { TemplateSection } from "../components/TemplateSection";
import { API, client } from "../lib/api";
import { analyzeImageData, cameraErrorMessage, clampPoint, defaultQuad, drawBitmapToCanvas, openCameraStream } from "../lib/image";
import type { Cluster, Gate, Point, Preset, ProjectDetail, Region, Scan, ToastState, Token } from "../lib/types";

export default function Home() {
  const [title, setTitle] = useState("My kit");
  const [projects, setProjects] = useState<ProjectDetail[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<number | null>(null);
  const [loadingProjects, setLoadingProjects] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [scan, setScan] = useState<Scan | null>(null);
  const [clusters, setClusters] = useState<Cluster[]>([]);
  const [tokens, setTokens] = useState<Token[]>([]);
  const [tokenFilter, setTokenFilter] = useState<"all" | "low" | "needs-review">("needs-review");
  const [expandedClusters, setExpandedClusters] = useState<Set<number>>(new Set());
  const [regions, setRegions] = useState<Region[]>([]);
  const [numbers, setNumbers] = useState<any[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [presetId, setPresetId] = useState("");
  const [selected, setSelected] = useState<Region | null>(null);
  const [selectedNumber, setSelectedNumber] = useState<number | null>(null);
  const [toast, setToast] = useState<ToastState>(null);
  const [outline, setOutline] = useState(false);
  const [template, setTemplate] = useState<any>(null);
  const [gate, setGate] = useState<Gate | null>(null);
  const [liveGate, setLiveGate] = useState<Gate | null>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [fileUrl, setFileUrl] = useState<string | null>(null);
  const [quadPoints, setQuadPoints] = useState<Point[] | null>(null);
  const [quadImageSize, setQuadImageSize] = useState<{ w: number; h: number } | null>(null);
  const [showQuadEditor, setShowQuadEditor] = useState(false);
  const [quadDragIdx, setQuadDragIdx] = useState<number | null>(null);
  const [activeQuadCorner, setActiveQuadCorner] = useState(0);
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

  const showToast = (msg: string, kind?: "ok" | "error") => { setToast({ msg, kind }); setTimeout(() => setToast(null), 4000); };
  const selectedRegions = useMemo(() => selectedNumber == null ? (selected ? [selected] : []) : regions.filter(r => r.number === selectedNumber), [regions, selected, selectedNumber]);
  void selectedRegions;

  useEffect(() => { client.listPalettes().then((p) => { setPresets(p); setPresetId(p[0]?.id || ""); }).catch(e => showToast((e as Error).message, "error")); }, []);
  useEffect(() => { void refreshProjects(); }, []);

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
      setQuadPoints((prev) => {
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
    setCameraOn(false);
  }

  async function startCamera() {
    setCameraError(null);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera API is not available in this browser.");
      stopCamera();
      const stream = await openCameraStream();
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error("Video element is not ready.");
      video.srcObject = stream;
      await video.play();
      setCameraOn(true);
      const tick = () => {
        const v = videoRef.current; if (!v || !v.videoWidth || !v.videoHeight) return;
        const c = liveCanvasRef.current || document.createElement("canvas");
        liveCanvasRef.current = c;
        const ctx = c.getContext("2d", { willReadFrequently: true })!;
        const d = drawBitmapToCanvas(ctx, v, v.videoWidth, v.videoHeight, 480);
        setLiveGate(analyzeImageData(d.data, d.width, d.height, v.videoWidth, v.videoHeight));
      };
      tick();
      liveTimerRef.current = setInterval(tick, 700);
    } catch (err: any) {
      stopCamera();
      const message = await cameraErrorMessage(err);
      setCameraError(message);
      showToast(message, "error");
    }
  }

  async function capturePhoto() {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) { showToast("Camera is not ready yet.", "error"); return; }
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

  async function refreshProjects(preferredProjectId?: number) {
    setLoadingProjects(true);
    try {
      const list = await client.listProjects();
      const details = await Promise.all(list.map((p: { id: number }) => client.getProject(p.id)));
      setProjects(details);
      const wanted = preferredProjectId ?? selectedProjectId ?? details[0]?.id ?? null;
      setSelectedProjectId(wanted && details.some((p: ProjectDetail) => p.id === wanted) ? wanted : (details[0]?.id ?? null));
    } catch (e: any) {
      showToast(e.message, "error");
    } finally {
      setLoadingProjects(false);
    }
  }

  async function loadScan(scanId: number, projectId?: number) {
    if (pollRef.current) { clearTimeout(pollRef.current); pollRef.current = null; }
    try {
      const s = await client.getScan(scanId);
      if (projectId) setSelectedProjectId(projectId);
      setScan(s);
      setTemplate(null);
      setSelected(null); setSelectedNumber(null);
      setClusters([]); setTokens([]); setRegions([]); setNumbers([]);
      if (s.status === "ready") {
        await loadReviewData(scanId);
        try {
          const t = await client.getTemplateForScan(scanId);
          setTemplate(t);
        } catch {
          // no template yet
        }
      } else {
        refreshScan(scanId);
      }
    } catch (e: any) {
      showToast(e.message, "error");
    }
  }

  async function loadReviewData(scanId: number) {
    const [c, t, r] = await Promise.all([
      client.getClusters(scanId),
      client.getTokens(scanId),
      client.getRegions(scanId),
    ]);
    setClusters(c.clusters || []); setTokens(t.tokens || []); setRegions(r.regions || []); setNumbers(r.numbers || []);
    // load label raster for fast hit testing
    const scanNow = await client.getScan(scanId);
    setScan(scanNow);
    if (scanNow.urls?.label) {
      const labelImg = new Image();
      labelImg.crossOrigin = "anonymous";
      labelImg.src = `${API}${scanNow.urls.label}`;
      await labelImg.decode();
      const lc = document.createElement("canvas"); lc.width = labelImg.naturalWidth; lc.height = labelImg.naturalHeight;
      const lctx = lc.getContext("2d", { willReadFrequently: true })!;
      lctx.drawImage(labelImg, 0, 0);
      labelRef.current = lctx.getImageData(0, 0, lc.width, lc.height);
      drawOverlay(scanNow, r.regions || [], selected?.raster_id ?? null, selectedNumber);
    }
  }

  async function refreshScan(scanId: number) {
    try {
      const s = await client.getScan(scanId);
      setScan(s);
      if (s.status === "queued" || s.status === "running") {
        pollRef.current = setTimeout(() => refreshScan(scanId), 1000);
      } else if (s.status === "ready") {
        await loadReviewData(scanId);
        try { setTemplate(await client.getTemplateForScan(scanId)); } catch { /* no template yet */ }
        void refreshProjects();
      } else if (s.status === "failed") {
        showToast(s.error || "Scan failed", "error");
        void refreshProjects();
      }
    } catch (e: any) {
      showToast(e.message, "error");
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

  useEffect(() => { if (scan && scan.status === "ready") drawOverlay(scan, regions, selected?.raster_id ?? null, selectedNumber); }, [scan, regions, selected, selectedNumber]);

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
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < quadPoints.length; i++) {
      const dx = quadPoints[i].x - p.x;
      const dy = quadPoints[i].y - p.y;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < bestDist) { bestDist = d; best = i; }
    }
    // Mobile-friendly: if the tap is near any corner, grab it; otherwise select nearest corner without dragging.
    const grabThreshold = Math.max(36, Math.min(quadImageSize.w, quadImageSize.h) * 0.07);
    setActiveQuadCorner(best);
    if (bestDist <= grabThreshold) {
      setQuadDragIdx(best);
      (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
      e.preventDefault();
    }
  }

  function onQuadPointerMove(e: React.PointerEvent) {
    if (quadDragIdx == null || !quadImageSize) return;
    const p = localPointFromQuadEvent(e);
    setQuadPoints((prev) => prev ? prev.map((pt, i) => i === quadDragIdx ? p : pt) : prev);
    e.preventDefault();
  }

  function onQuadPointerUp(e: React.PointerEvent) {
    if (quadDragIdx != null) {
      setQuadDragIdx(null);
      (e.currentTarget as HTMLElement).releasePointerCapture?.(e.pointerId);
    }
  }

  function nudgeActiveQuadCorner(dx: number, dy: number) {
    if (!quadImageSize) return;
    setQuadPoints((prev) => prev ? prev.map((pt, i) => i === activeQuadCorner ? clampPoint({ x: pt.x + dx, y: pt.y + dy }, quadImageSize.w, quadImageSize.h) : pt) : prev);
  }

  async function onUpload() {
    if (!file) return showToast("Choose or capture a photo first", "error");
    const g = gate || await runCaptureGate(file);
    if (!g.ok) showToast("Capture quality looks low; upload will still work, but results may need review.", "error");
    try {
      const project = await client.createProject(title);
      const quad = (showQuadEditor && quadPoints && quadPoints.length === 4)
        ? quadPoints.map(p => [Math.round(p.x), Math.round(p.y)] as [number, number])
        : undefined;
      const s = await client.uploadScan(project.id, file, quad);
      setSelectedProjectId(project.id);
      setScan(s); setClusters([]); setRegions([]); setNumbers([]); setTemplate(null); setSelected(null); setSelectedNumber(null);
      void refreshProjects(project.id);
      refreshScan(s.id);
    } catch (e:any) { showToast(e.message, "error"); }
  }

  function pointFromEvent(e: React.MouseEvent) {
    const img = imgRef.current!; const rect = img.getBoundingClientRect();
    const w = scan?.width || img.naturalWidth; const h = scan?.height || img.naturalHeight;
    const x = Math.min(w - 1, Math.max(0, Math.floor((e.clientX - rect.left) * w / rect.width)));
    const y = Math.min(h - 1, Math.max(0, Math.floor((e.clientY - rect.top) * h / rect.height)));
    return { x, y };
  }

  async function onImageClick(e: React.MouseEvent) {
    if (!scan || scan.status !== "ready") return;
    const scanId = scan.id;
    const { x, y } = pointFromEvent(e);
    const d = labelRef.current;
    if (d) {
      const off = (y * d.width + x) * 4;
      const rasterId = d.data[off] | (d.data[off + 1] << 8) | (d.data[off + 2] << 16);
      const region = regions.find(r => r.raster_id === rasterId);
      if (region) { setSelected(region); setSelectedNumber(region.number ?? null); return; }
    }
    try {
      const hit = await client.getRegionAt(scanId, x, y);
      if (hit.region) { setSelected(hit.region); setSelectedNumber(hit.region.number ?? null); }
      else { setSelected(null); setSelectedNumber(null); }
    } catch (err: any) { showToast(err.message, "error"); }
  }

  async function saveRegionNumber() {
    if (!selected) return;
    const input = (document.getElementById("region-number") as HTMLInputElement).value;
    const label = Number(input); if (!label) return;
    await saveSpecificRegion(selected.id, label);
  }

  async function saveSpecificRegion(regionId: number, label: number) {
    if (!label || !scan) return;
    const scanId = scan.id;
    const updated = await client.patchRegion(scanId, regionId, label);
    setSelected(updated); setSelectedNumber(updated.number ?? null);
    const r = await client.getRegions(scanId); setRegions(r.regions || []); setNumbers(r.numbers || []);
    const s = await client.getScan(scanId); setScan(s);
    showToast(`Region ${updated.raster_id} set to ${label}`, "ok");
  }

  async function refreshReview() {
    if (!scan) return;
    const scanId = scan.id;
    const [c, t, r, s] = await Promise.all([
      client.getClusters(scanId),
      client.getTokens(scanId),
      client.getRegions(scanId),
      client.getScan(scanId),
    ]);
    setClusters(c.clusters || []); setTokens(t.tokens || []); setRegions(r.regions || []); setNumbers(r.numbers || []); setScan(s);
  }

  async function applyCluster(clusterId:number, value:string) {
    const label = Number(value); if (!label || !scan) return;
    try {
      const scanId = scan.id;
      await client.patchCluster(scanId, clusterId, label);
      await refreshReview();
      showToast(`Cluster ${clusterId} set to ${label} (manual)`, "ok");
    } catch (e:any) { showToast(e.message, "error"); }
  }

  async function applyToken(tokenId:number, value:string) {
    const label = Number(value); if (!label || !scan) return;
    try {
      const scanId = scan.id;
      await client.patchToken(scanId, tokenId, label);
      await refreshReview();
      showToast(`Token ${tokenId} set to ${label} (manual)`, "ok");
    } catch (e:any) { showToast(e.message, "error"); }
  }


  async function savePalette() {
    if (!scan) return;
    const scanId = scan.id;
    const entries: Record<string, { hex: string; name?: string }> = {};
    for (const n of numbers) {
      const hex = (document.getElementById(`color-${n.number}`) as HTMLInputElement)?.value;
      const name = (document.getElementById(`name-${n.number}`) as HTMLInputElement)?.value || `Color ${n.number}`;
      if (hex) entries[String(n.number)] = { hex, name };
    }
    await client.savePalette(scanId, { entries });
    showToast("Palette saved", "ok");
  }

  async function finalize() {
    if (!scan) return;
    const scanId = scan.id;
    try {
      const t = await client.finalize(scanId);
      setTemplate(t); showToast("Template finalized", "ok");
      void refreshProjects(selectedProjectId ?? undefined);
    } catch (e: any) { showToast(e.message, "error"); }
  }


  function showRegion(r: Region) {
    setSelected(r);
    setSelectedNumber(r.number ?? null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function handleFileChange(f: File | null) {
    setSelectedFile(f);
    if (f) await runCaptureGate(f);
  }

  return (
    <>
      <header>
        <h1>Picture by Numbers</h1>
        <p>Production port (M1): Next.js UI + FastAPI + worker + Docker/Postgres-ready stack.</p>
      </header>
      <main>
        <ProjectList
          projects={projects}
          selectedProjectId={selectedProjectId}
          currentScanId={scan?.id ?? null}
          loading={loadingProjects}
          onRefresh={() => void refreshProjects()}
          onSelectProject={(id) => setSelectedProjectId(id)}
          onOpenScan={(scanId, projectId) => void loadScan(scanId, projectId)}
        />
        <CaptureSection
          title={title}
          setTitle={setTitle}
          onUpload={onUpload}
          file={file}
          gate={gate}
          liveGate={liveGate}
          cameraOn={cameraOn}
          cameraError={cameraError}
          startCamera={startCamera}
          stopCamera={stopCamera}
          capturePhoto={capturePhoto}
          onFileChange={handleFileChange}
          videoRef={videoRef}
          fileUrl={fileUrl}
          quadPoints={quadPoints}
          quadImageSize={quadImageSize}
          showQuadEditor={showQuadEditor}
          setShowQuadEditor={setShowQuadEditor}
          resetQuad={() => { if (quadImageSize) { setQuadPoints(defaultQuad(quadImageSize.w, quadImageSize.h)); setActiveQuadCorner(0); } }}
          activeQuadCorner={activeQuadCorner}
          setActiveQuadCorner={setActiveQuadCorner}
          nudgeActiveQuadCorner={nudgeActiveQuadCorner}
          quadImgRef={quadImgRef}
          onQuadPointerDown={onQuadPointerDown}
          onQuadPointerMove={onQuadPointerMove}
          onQuadPointerUp={onQuadPointerUp}
        />

        {scan && (
          <ScanStatusSection
            scan={scan}
            outline={outline}
            setOutline={setOutline}
            imgRef={imgRef}
            canvasRef={canvasRef}
            onImageClick={onImageClick}
            onImageLoad={() => { if (scan) drawOverlay(scan, regions, selected?.raster_id ?? null, selectedNumber); }}
            selected={selected}
            selectedNumber={selectedNumber}
            regions={regions}
            clearSelection={() => { setSelected(null); setSelectedNumber(null); }}
            saveRegionNumber={saveRegionNumber}
          />
        )}

        {(clusters.length > 0 || regions.some((r: any) => r.needs_review)) && (
          <ReviewSection
            clusters={clusters}
            tokens={tokens}
            regions={regions}
            selected={selected}
            expandedClusters={expandedClusters}
            setExpandedClusters={setExpandedClusters}
            tokenFilter={tokenFilter}
            setTokenFilter={setTokenFilter}
            applyCluster={applyCluster}
            applyToken={applyToken}
            saveSpecificRegion={saveSpecificRegion}
            showRegion={showRegion}
            showToast={showToast}
          />
        )}

        {numbers.length > 0 && (
          <PaletteSection
            numbers={numbers}
            presets={presets}
            presetId={presetId}
            setPresetId={setPresetId}
            savePalette={savePalette}
            finalize={finalize}
          />
        )}

        {template && <TemplateSection template={template} />}
      </main>
      {toast && <div className={`toast ${toast.kind || ""}`}>{toast.msg}</div>}
    </>
  );
}

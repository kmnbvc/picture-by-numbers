"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { AppHeader } from "./AppHeader";
import { AuthGate } from "./AuthGate";
import { CaptureSection } from "./CaptureSection";
import { client, errorMessage } from "../lib/api";
import { analyzeImageData, cameraErrorMessage, clampPoint, defaultQuad, drawBitmapToCanvas, openCameraStream } from "../lib/image";
import { useAuth } from "../lib/useAuth";
import type { Gate, Point, ToastState } from "../lib/types";

export function CaptureFlow({ mode }: { mode: "new-project" | "existing-project" }) {
  const router = useRouter();
  const search = useSearchParams();
  const auth = useAuth();
  const existingMode = mode === "existing-project";
  const projectIdParam = search.get("projectId");
  const requestedProjectId = projectIdParam && Number.isFinite(Number(projectIdParam)) ? Number(projectIdParam) : null;
  const [projectValid, setProjectValid] = useState(false);
  const [title, setTitle] = useState(existingMode ? "" : search.get("title") || "My kit");
  const [file, setFile] = useState<File | null>(null);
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
  const [toast, setToast] = useState<ToastState>(null);
  const [uploading, setUploading] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const liveTimerRef = useRef<any>(null);
  const quadImgRef = useRef<HTMLImageElement>(null);
  const fileUrlRef = useRef<string | null>(null);

  const showToast = (msg: string, kind?: "ok" | "error") => { setToast({ msg, kind }); setTimeout(() => setToast(null), 4000); };

  useEffect(() => () => {
    if (liveTimerRef.current) clearInterval(liveTimerRef.current);
    if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
    if (fileUrlRef.current) URL.revokeObjectURL(fileUrlRef.current);
  }, []);

  useEffect(() => {
    if (!existingMode || !auth.checked || !auth.authenticated) return;
    if (requestedProjectId == null) { setProjectValid(false); setTitle(""); return; }
    void (async () => {
      try {
        const detail = await client.getProject(requestedProjectId);
        setTitle(detail.title);
        setProjectValid(true);
      } catch (e) {
        setProjectValid(false);
        if (!auth.handleApiError(e, "Failed to load project")) showToast(errorMessage(e, "Failed to load project"), "error");
      }
    })();
  }, [existingMode, requestedProjectId, auth.checked, auth.authenticated]); // eslint-disable-line react-hooks/exhaustive-deps

  function setSelectedFile(f: File | null) {
    setFile(f);
    if (fileUrlRef.current) { URL.revokeObjectURL(fileUrlRef.current); fileUrlRef.current = null; }
    if (f) { const url = URL.createObjectURL(f); fileUrlRef.current = url; setFileUrl(url); }
    else { setFileUrl(null); setQuadPoints(null); setQuadImageSize(null); }
  }

  async function runCaptureGate(f: File) {
    const url = URL.createObjectURL(f);
    try {
      const img = new Image(); img.src = url; await img.decode();
      const c = document.createElement("canvas");
      const ctx = c.getContext("2d", { willReadFrequently: true })!;
      const d = drawBitmapToCanvas(ctx, img, img.naturalWidth, img.naturalHeight);
      const result = analyzeImageData(d.data, d.width, d.height, img.naturalWidth, img.naturalHeight);
      setGate(result);
      setQuadPoints((prev) => (prev && quadImageSize && quadImageSize.w === img.naturalWidth && quadImageSize.h === img.naturalHeight) ? prev : defaultQuad(img.naturalWidth, img.naturalHeight));
      setQuadImageSize({ w: img.naturalWidth, h: img.naturalHeight });
      return result;
    } finally { URL.revokeObjectURL(url); }
  }

  function stopCamera() {
    if (liveTimerRef.current) { clearInterval(liveTimerRef.current); liveTimerRef.current = null; }
    if (streamRef.current) { streamRef.current.getTracks().forEach((t) => t.stop()); streamRef.current = null; }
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
      video.srcObject = stream; await video.play(); setCameraOn(true);
      const tick = () => {
        const v = videoRef.current; if (!v || !v.videoWidth || !v.videoHeight) return;
        const c = liveCanvasRef.current || document.createElement("canvas"); liveCanvasRef.current = c;
        const ctx = c.getContext("2d", { willReadFrequently: true })!;
        const d = drawBitmapToCanvas(ctx, v, v.videoWidth, v.videoHeight, 480);
        setLiveGate(analyzeImageData(d.data, d.width, d.height, v.videoWidth, v.videoHeight));
      };
      tick(); liveTimerRef.current = setInterval(tick, 700);
    } catch (err: any) { stopCamera(); const message = await cameraErrorMessage(err); setCameraError(message); showToast(message, "error"); }
  }

  async function capturePhoto() {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) { showToast("Camera is not ready yet.", "error"); return; }
    const canvas = document.createElement("canvas"); canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d")!; ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob: Blob | null = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.95));
    if (!blob) { showToast("Could not capture photo.", "error"); return; }
    const captured = new File([blob], "capture-" + Date.now() + ".jpg", { type: "image/jpeg" });
    setSelectedFile(captured); await runCaptureGate(captured);
    showToast("Photo captured. Review quality / adjust corners if needed, then upload & scan.", "ok");
  }

  function localPointFromQuadEvent(e: React.PointerEvent) {
    const img = quadImgRef.current; if (!img || !quadImageSize) return { x: 0, y: 0 };
    const rect = img.getBoundingClientRect(); const w = quadImageSize.w; const h = quadImageSize.h;
    return clampPoint({ x: (e.clientX - rect.left) * (w / rect.width), y: (e.clientY - rect.top) * (h / rect.height) }, w, h);
  }
  function onQuadPointerDown(e: React.PointerEvent) {
    if (!quadPoints || !quadImageSize) return;
    const p = localPointFromQuadEvent(e); let best = 0; let bestDist = Infinity;
    for (let i = 0; i < quadPoints.length; i++) { const d = Math.hypot(quadPoints[i].x - p.x, quadPoints[i].y - p.y); if (d < bestDist) { bestDist = d; best = i; } }
    const grabThreshold = Math.max(36, Math.min(quadImageSize.w, quadImageSize.h) * 0.07);
    setActiveQuadCorner(best);
    if (bestDist <= grabThreshold) { setQuadDragIdx(best); (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId); e.preventDefault(); }
  }
  function onQuadPointerMove(e: React.PointerEvent) {
    if (quadDragIdx == null || !quadImageSize) return;
    const p = localPointFromQuadEvent(e); setQuadPoints((prev) => prev ? prev.map((pt, i) => i === quadDragIdx ? p : pt) : prev); e.preventDefault();
  }
  function onQuadPointerUp(e: React.PointerEvent) { if (quadDragIdx != null) { setQuadDragIdx(null); (e.currentTarget as HTMLElement).releasePointerCapture?.(e.pointerId); } }
  function nudgeActiveQuadCorner(dx: number, dy: number) { if (!quadImageSize) return; setQuadPoints((prev) => prev ? prev.map((pt, i) => i === activeQuadCorner ? clampPoint({ x: pt.x + dx, y: pt.y + dy }, quadImageSize.w, quadImageSize.h) : pt) : prev); }

  async function onUpload() {
    if (!file) return showToast("Choose or capture a photo first", "error");
    if (auth.enabled && !auth.authenticated) return showToast("Log in before uploading a scan.", "error");
    if (existingMode && (requestedProjectId == null || !projectValid)) return showToast("Open a project first, then use New scan for it.", "error");
    const g = gate || await runCaptureGate(file);
    if (!g.ok) showToast("Capture quality looks low; upload will still work, but results may need review.", "error");
    setUploading(true);
    try {
      const projectId = existingMode ? requestedProjectId! : (await client.createProject(title)).id;
      const quad = (showQuadEditor && quadPoints && quadPoints.length === 4)
        ? quadPoints.map((p): [number, number] => [Math.round(p.x), Math.round(p.y)])
        : undefined;
      const s = await client.createScan(projectId, file, quad);
      router.push("/scans/" + s.id);
    } catch (e: unknown) {
      if (auth.handleApiError(e, "Upload failed")) return;
      showToast(errorMessage(e, "Upload failed"), "error");
    } finally { setUploading(false); }
  }

  async function handleFileChange(f: File | null) { setSelectedFile(f); if (f) await runCaptureGate(f); }
  const authBlocked = auth.enabled && !auth.authenticated;
  async function onLogin(e?: React.FormEvent): Promise<boolean> { const ok = await auth.login(e); if (ok) showToast("Logged in.", "ok"); return ok; }
  async function onLogout() { await auth.logout(); router.push("/"); }

  return (
    <>
      <AppHeader
        authEnabled={auth.enabled}
        authenticated={auth.authenticated}
        authBusy={auth.busy}
        onLogout={() => void onLogout()}
      />
      <main>
        <AuthGate checked={auth.checked} blocked={authBlocked} busy={auth.busy} error={auth.error} password={auth.password} setPassword={auth.setPassword} onLogin={onLogin} />
        {auth.checked && !authBlocked && (
          <>
            <div className="breadcrumbs"><Link href="/">Projects</Link><span>/</span><span>{existingMode ? "New scan" : "New project"}</span></div>
            {existingMode && !projectValid && auth.checked && (
              <section className="card">
                <p className="hint" style={{ margin: 0 }}>No project selected. Open a project on the <Link href="/">Projects</Link> screen and use its <b>New scan</b> button.</p>
              </section>
            )}
            <CaptureSection
              title={title}
              setTitle={setTitle}
              titleDisabled={existingMode}
              onUpload={() => { void onUpload(); }}
              file={file}
              gate={gate}
              liveGate={liveGate}
              cameraOn={cameraOn}
              cameraError={cameraError}
              startCamera={() => { void startCamera(); }}
              stopCamera={stopCamera}
              capturePhoto={() => { void capturePhoto(); }}
              onFileChange={(f) => { void handleFileChange(f); }}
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
            {uploading && <p className="hint">Uploading and creating scan…</p>}
          </>
        )}
      </main>
      {toast && <div className={`toast ${toast.kind || ""}`}>{toast.msg}</div>}
    </>
  );
}

"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { AppHeader } from "../../../components/AppHeader";
import { AuthGate } from "../../../components/AuthGate";
import { ScanStatusSection } from "../../../components/ScanStatusSection";
import { API, client, errorMessage, isUnauthorized } from "../../../lib/api";
import { useAuth } from "../../../lib/useAuth";
import type { Region, Scan, ToastState } from "../../../lib/types";

function ScanInner() {
  const params = useParams<{ scanId: string }>();
  const scanId = Number(params.scanId);
  const router = useRouter();
  const auth = useAuth();
  const [scan, setScan] = useState<Scan | null>(null);
  const [regions, setRegions] = useState<Region[]>([]);
  const [selected, setSelected] = useState<Region | null>(null);
  const [selectedNumber, setSelectedNumber] = useState<number | null>(null);
  const [template, setTemplate] = useState<any>(null);
  const [outline, setOutline] = useState(false);
  const [highlightNeedsReview, setHighlightNeedsReview] = useState(true);
  const [toast, setToast] = useState<ToastState>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRef = useRef<ImageData | null>(null);
  const pollRef = useRef<any>(null);

  const showToast = (msg: string, kind?: "ok" | "error") => { setToast({ msg, kind }); setTimeout(() => setToast(null), 4000); };

  useEffect(() => () => { if (pollRef.current) clearTimeout(pollRef.current); }, []);

  function drawPoly(ctx: CanvasRenderingContext2D, polygon: number[][], fill: string, stroke: string, lineWidth: number) {
    if (!polygon || polygon.length < 3) return;
    ctx.save(); ctx.beginPath(); polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.fillStyle = fill; ctx.fill();
    if (lineWidth > 0) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
    ctx.restore();
  }

  function drawOverlay(s: Scan, regs: Region[], selectedRasterId: number | null, selNumber: number | null, highlightReview: boolean) {
    const img = imgRef.current; const canvas = canvasRef.current; if (!img || !canvas || !s) return;
    const w = s.width || img.naturalWidth; const h = s.height || img.naturalHeight;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d")!; ctx.clearRect(0, 0, w, h);
    if (highlightReview) {
      const needs = regs.filter((r) => r.needs_review);
      for (const r of needs) {
        const isSel = selectedRasterId != null && r.raster_id === selectedRasterId;
        drawPoly(ctx, r.polygon, isSel ? "rgba(255,140,0,0.22)" : "rgba(220,60,60,0.16)", isSel ? "rgba(255,120,0,0.95)" : "rgba(200,40,40,0.9)", Math.max(2, w / 600));
      }
    }
    const same = selNumber == null ? [] : regs.filter((r: Region) => r.number === selNumber);
    for (const r of same) drawPoly(ctx, r.polygon, "rgba(64,156,255,0.18)", "rgba(51,88,212,0.55)", Math.max(2, w / 700));
    const sel = selectedRasterId == null ? null : regs.find((r: Region) => r.raster_id === selectedRasterId);
    if (sel) drawPoly(ctx, sel.polygon, "rgba(255,214,0,0.32)", "rgba(255,140,0,0.95)", Math.max(2.5, w / 450));
    ctx.font = "bold " + Math.max(12, w / 95) + "px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.lineWidth = 3;
    for (const r of [...same, ...(sel && !same.find((x: Region) => x.raster_id === sel.raster_id) ? [sel] : [])]) {
      const [cx, cy] = r.centroid || [0, 0]; const label = String(r.number ?? "?");
      ctx.strokeStyle = "rgba(255,255,255,0.95)"; ctx.fillStyle = "#1d2229"; ctx.strokeText(label, cx, cy); ctx.fillText(label, cx, cy);
    }
  }

  async function loadReviewData(s: Scan) {
    const r = await client.getRegions(s.id);
    setRegions(r.regions || []);
    if (s.urls?.label) {
      const labelImg = new Image(); labelImg.crossOrigin = "anonymous"; labelImg.src = `${API}${s.urls.label}`; await labelImg.decode();
      const lc = document.createElement("canvas"); lc.width = labelImg.naturalWidth; lc.height = labelImg.naturalHeight;
      const lctx = lc.getContext("2d", { willReadFrequently: true })!; lctx.drawImage(labelImg, 0, 0);
      labelRef.current = lctx.getImageData(0, 0, lc.width, lc.height);
      drawOverlay(s, r.regions || [], selected?.raster_id ?? null, selectedNumber, highlightNeedsReview);
    } else {
      labelRef.current = null;
    }
  }

  async function refreshScan() {
    try {
      const s = await client.getScan(scanId);
      setScan(s);
      if (s.status === "queued" || s.status === "running") {
        pollRef.current = setTimeout(() => { void refreshScan(); }, 3000);
      } else if (s.status === "ready") {
        await loadReviewData(s);
        try { const t = await client.getTemplate(scanId); setTemplate(t); } catch (err) { if (isUnauthorized(err)) { auth.handleApiError(err, "Session expired"); return; } setTemplate(null); }
      }
    } catch (e: unknown) {
      if (auth.handleApiError(e, "Failed to load scan")) return;
      showToast(errorMessage(e, "Failed to load scan"), "error");
    }
  }

  useEffect(() => {
    if (!auth.checked || !auth.authenticated || !Number.isFinite(scanId)) return;
    void (async () => {
      try {
        const s = await client.getScan(scanId);
        setScan(s); setTemplate(null); setSelected(null); setSelectedNumber(null); setRegions([]);
        if (s.status === "ready") { await loadReviewData(s); try { setTemplate(await client.getTemplate(scanId)); } catch {} }
        else { pollRef.current = setTimeout(() => { void refreshScan(); }, 1000); }
      } catch (e) {
        if (auth.handleApiError(e, "Failed to load scan")) return;
        showToast(errorMessage(e, "Failed to load scan"), "error");
      }
    })();
    return () => { if (pollRef.current) clearTimeout(pollRef.current); };
  }, [auth.checked, auth.authenticated, scanId]); // eslint-disable-line react-hooks/exhaustive-deps

  function pointFromEvent(e: React.MouseEvent) {
    const img = imgRef.current!; const rect = img.getBoundingClientRect();
    const w = scan?.width || img.naturalWidth; const h = scan?.height || img.naturalHeight;
    return { x: Math.min(w - 1, Math.max(0, Math.floor((e.clientX - rect.left) * w / rect.width))), y: Math.min(h - 1, Math.max(0, Math.floor((e.clientY - rect.top) * h / rect.height))) };
  }

  async function onImageClick(e: React.MouseEvent) {
    if (!scan || scan.status !== "ready") return;
    const { x, y } = pointFromEvent(e);
    const d = labelRef.current;
    if (d) {
      const off = (y * d.width + x) * 4;
      const rasterId = d.data[off] | (d.data[off + 1] << 8) | (d.data[off + 2] << 16);
      const region = regions.find((r) => r.raster_id === rasterId);
      if (region) { setSelected(region); setSelectedNumber(region.number ?? null); drawOverlay(scan, regions, region.raster_id, region.number ?? null, highlightNeedsReview); return; }
    }
    try {
      const hit = await client.getRegionAt(scan.id, x, y);
      if (hit.region) { setSelected(hit.region); setSelectedNumber(hit.region.number ?? null); drawOverlay(scan, regions, hit.region.raster_id, hit.region.number ?? null, highlightNeedsReview); }
      else { setSelected(null); setSelectedNumber(null); if (scan) drawOverlay(scan, regions, null, null, highlightNeedsReview); }
    } catch (err: unknown) { if (auth.handleApiError(err, "Failed to inspect region")) return; showToast(errorMessage(err, "Failed to inspect region"), "error"); }
  }

  async function saveRegionNumber() {
    if (!selected || !scan) return;
    const input = (document.getElementById("region-number") as HTMLInputElement).value;
    const label = Number(input); if (!label) return;
    try {
      const updated = await client.patchRegion(scan.id, selected.id, label);
      setSelected(updated); setSelectedNumber(updated.number ?? null);
      const r = await client.getRegions(scan.id); setRegions(r.regions || []);
      const s = await client.getScan(scan.id); setScan(s);
      drawOverlay(s, r.regions || [], updated.raster_id, updated.number ?? null, highlightNeedsReview);
      showToast("Region " + updated.raster_id + " set to " + label, "ok");
    } catch (err) {
      if (auth.handleApiError(err, "Failed to save region number")) return;
      showToast(errorMessage(err, "Failed to save region number"), "error");
    }
  }

  async function finalize() {
    if (!scan) return;
    try {
      const t = await client.finalize(scan.id);
      setTemplate(t);
      router.push("/templates/" + t.id);
    } catch (e: unknown) {
      if (auth.handleApiError(e, "Failed to finalize template")) return;
      showToast(errorMessage(e, "Failed to finalize template"), "error");
    }
  }

  useEffect(() => { if (scan && scan.status === "ready") drawOverlay(scan, regions, selected?.raster_id ?? null, selectedNumber, highlightNeedsReview); }, [scan, regions, selected, selectedNumber, outline, highlightNeedsReview]);

  const authBlocked = auth.enabled && !auth.authenticated;
  async function onLogin(e?: React.FormEvent): Promise<boolean> { const ok = await auth.login(e); if (ok) { showToast("Logged in.", "ok"); void refreshScan(); } return ok; }
  async function onLogout() { await auth.logout(); router.push("/"); }

  return (
    <>
      <AppHeader authEnabled={auth.enabled} authenticated={auth.authenticated} authBusy={auth.busy} onLogout={() => void onLogout()} />
      <main>
        <AuthGate checked={auth.checked} blocked={authBlocked} busy={auth.busy} error={auth.error} password={auth.password} setPassword={auth.setPassword} onLogin={onLogin} />
        {auth.checked && !authBlocked && (
          <>
            <div className="breadcrumbs"><Link href="/">Projects</Link><span>/</span><span>Scan #{scanId}</span>{template?.id ? <><span>/</span><Link href={"/templates/" + template.id}>Template #{template.id}</Link></> : null}</div>
            {scan ? (
              <ScanStatusSection
                scan={scan}
                template={template}
                onTemplateChange={setTemplate}
                mode="review"
                outline={outline}
                setOutline={setOutline}
                highlightNeedsReview={highlightNeedsReview}
                setHighlightNeedsReview={setHighlightNeedsReview}
                imgRef={imgRef}
                canvasRef={canvasRef}
                onImageClick={onImageClick}
                onImageLoad={() => { if (scan) drawOverlay(scan, regions, selected?.raster_id ?? null, selectedNumber, highlightNeedsReview); }}
                selected={selected}
                selectedNumber={selectedNumber}
                regions={regions}
                clearSelection={() => { setSelected(null); setSelectedNumber(null); if (scan) drawOverlay(scan, regions, null, null, highlightNeedsReview); }}
                saveRegionNumber={() => { void saveRegionNumber(); }}
                finalize={() => { void finalize(); }}
              />
            ) : <section className="card"><p className="hint">Loading scan…</p></section>}
          </>
        )}
      </main>
      {toast && <div className={`toast ${toast.kind || ""}`}>{toast.msg}</div>}
    </>
  );
}

export default function ScanPage() {
  return <Suspense fallback={<main><section className="card"><p className="hint">Loading…</p></section></main>}><ScanInner /></Suspense>;
}

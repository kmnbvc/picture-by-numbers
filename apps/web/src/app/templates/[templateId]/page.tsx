"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { AppHeader } from "../../../components/AppHeader";
import { AuthGate } from "../../../components/AuthGate";
import { ScanStatusSection } from "../../../components/ScanStatusSection";
import { client, errorMessage } from "../../../lib/api";
import { useAuth } from "../../../lib/useAuth";
import type { Scan, ToastState } from "../../../lib/types";

function TemplateInner() {
  const params = useParams<{ templateId: string }>();
  const templateId = Number(params.templateId);
  const router = useRouter();
  const auth = useAuth();
  const [template, setTemplate] = useState<any>(null);
  const [toast, setToast] = useState<ToastState>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const showToast = (msg: string, kind?: "ok" | "error") => { setToast({ msg, kind }); setTimeout(() => setToast(null), 4000); };

  useEffect(() => {
    if (!auth.checked || !auth.authenticated || !Number.isFinite(templateId)) return;
    void (async () => {
      try { setTemplate(await client.getTemplateById(templateId)); }
      catch (e) { if (auth.handleApiError(e, "Failed to load template")) return; showToast(errorMessage(e, "Failed to load template"), "error"); }
    })();
  }, [auth.checked, auth.authenticated, templateId]); // eslint-disable-line react-hooks/exhaustive-deps

  const scan: Scan | null = template ? {
    id: template.scan_id,
    project_id: 0,
    status: "ready",
    source_name: "template",
    created_at: new Date().toISOString(),
    regions_total: template.regions?.length ?? 0,
    regions_needs_review: 0,
    width: template.width,
    height: template.height,
    urls: template.urls,
  } : null;

  const authBlocked = auth.enabled && !auth.authenticated;
  async function onLogin(e?: React.FormEvent): Promise<boolean> { const ok = await auth.login(e); if (ok) { try { setTemplate(await client.getTemplateById(templateId)); showToast("Logged in.", "ok"); } catch {} } return ok; }
  async function onLogout() { await auth.logout(); router.push("/"); }

  return (
    <>
      <AppHeader authEnabled={auth.enabled} authenticated={auth.authenticated} authBusy={auth.busy} onLogout={() => void onLogout()} />
      <main>
        <AuthGate checked={auth.checked} blocked={authBlocked} busy={auth.busy} error={auth.error} password={auth.password} setPassword={auth.setPassword} onLogin={onLogin} />
        {auth.checked && !authBlocked && (
          <>
            <div className="breadcrumbs"><Link href="/">Projects</Link><span>/</span>{template ? <><Link href={"/scans/" + template.scan_id}>Scan #{template.scan_id}</Link><span>/</span></> : null}<span>Template #{templateId}</span></div>
            {template && scan ? (
              <ScanStatusSection
                scan={scan}
                template={template}
                onTemplateChange={setTemplate}
                mode="color"
                outline={false}
                setOutline={() => {}}
                highlightNeedsReview={false}
                setHighlightNeedsReview={() => {}}
                imgRef={imgRef}
                canvasRef={canvasRef}
                onImageClick={() => {}}
                onImageLoad={() => {}}
                selected={null}
                selectedNumber={null}
                regions={[]}
                clearSelection={() => {}}
                saveRegionNumber={() => {}}
                finalize={() => {}}
              />
            ) : <section className="card"><p className="hint">Loading template…</p></section>}
          </>
        )}
      </main>
      {toast && <div className={`toast ${toast.kind || ""}`}>{toast.msg}</div>}
    </>
  );
}

export default function TemplatePage() {
  return <Suspense fallback={<main><section className="card"><p className="hint">Loading…</p></section></main>}><TemplateInner /></Suspense>;
}

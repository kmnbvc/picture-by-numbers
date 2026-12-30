"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AppHeader } from "../components/AppHeader";
import { AuthGate } from "../components/AuthGate";
import { ProjectList } from "../components/ProjectList";
import { client, errorMessage } from "../lib/api";
import { useAuth } from "../lib/useAuth";
import type { ProjectDetail, Scan, ToastState } from "../lib/types";

export default function Home() {
  const auth = useAuth();
  const [projects, setProjects] = useState<ProjectDetail[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<number | null>(null);
  const [toast, setToast] = useState<ToastState>(null);
  const pollingRef = useRef(false);

  const showToast = (msg: string, kind?: "ok" | "error") => { setToast({ msg, kind }); setTimeout(() => setToast(null), 4000); };

  const refreshProjects = useCallback(async (preferredProjectId?: number) => {
    try {
      const list = await client.listProjects();
      const details = await Promise.all(list.map((p: { id: number }) => client.getProject(p.id)));
      setProjects(details);
      const wanted = preferredProjectId ?? selectedProjectId ?? details[0]?.id ?? null;
      setSelectedProjectId(wanted && details.some((p: ProjectDetail) => p.id === wanted) ? wanted : (details[0]?.id ?? null));
    } catch (e: unknown) {
      if (auth.handleApiError(e, "Failed to load projects", { onUnauthorized: () => setProjects([]) })) return;
      showToast(errorMessage(e, "Failed to load projects"), "error");
    }
  }, [auth, selectedProjectId]);

  useEffect(() => {
    if (auth.checked && auth.authenticated) void refreshProjects();
    if (auth.checked && !auth.authenticated) setProjects([]);
  }, [auth.checked, auth.authenticated]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!auth.checked || !auth.authenticated || selectedProjectId == null) return;
    const projectId = selectedProjectId;
    let cancelled = false;
    const poll = async () => {
      if (pollingRef.current || cancelled) return;
      pollingRef.current = true;
      try {
        const detail = await client.getProject(projectId);
        if (!cancelled) setProjects((prev) => prev.map((p) => (p.id === projectId ? detail : p)));
      } catch (e: unknown) {
        if (!cancelled) auth.handleApiError(e, "Failed to refresh project", { silent: true });
      } finally {
        pollingRef.current = false;
      }
    };
    void poll();
    const timer = setInterval(() => { void poll(); }, 3000);
    return () => { cancelled = true; clearInterval(timer); };
  }, [auth.checked, auth.authenticated, auth.handleApiError, selectedProjectId]);

  async function onLogin(e?: React.FormEvent): Promise<boolean> {
    const ok = await auth.login(e);
    if (ok) {
      showToast("Logged in.", "ok");
      await refreshProjects();
    }
    return ok;
  }

  async function onLogout() {
    await auth.logout();
    setProjects([]);
    setSelectedProjectId(null);
    showToast("Logged out.", "ok");
  }

  async function onDeleteScan(scan: Scan) {
    try {
      await client.deleteScan(scan.id);
      showToast(`Scan #${scan.id} deleted.`, "ok");
      await refreshProjects(selectedProjectId ?? undefined);
    } catch (e: unknown) {
      if (auth.handleApiError(e, "Failed to delete scan")) return;
      showToast(errorMessage(e, "Failed to delete scan"), "error");
    }
  }

  const authBlocked = auth.enabled && !auth.authenticated;

  return (
    <>
      <AppHeader authEnabled={auth.enabled} authenticated={auth.authenticated} authBusy={auth.busy} onLogout={() => void onLogout()} />
      <main>
        <AuthGate checked={auth.checked} blocked={authBlocked} busy={auth.busy} error={auth.error} password={auth.password} setPassword={auth.setPassword} onLogin={onLogin} />
        {auth.checked && !authBlocked && (
          <ProjectList
            projects={projects}
            selectedProjectId={selectedProjectId}
            onSelectProject={(id) => setSelectedProjectId(id)}
            onDeleteScan={onDeleteScan}
          />
        )}
      </main>
      {toast && <div className={`toast ${toast.kind || ""}`}>{toast.msg}</div>}
    </>
  );
}

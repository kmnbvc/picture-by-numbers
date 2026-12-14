import type { ProjectDetail, Scan } from "../lib/types";

function scanLabel(scan: Scan) {
  const base = `#${scan.id} · ${scan.status}`;
  const extra = scan.status === "ready" ? ` · ${scan.regions_total ?? 0} regions` : "";
  const tpl = scan.template_id ? " · template" : "";
  return base + extra + tpl;
}

export function ProjectList({
  projects,
  selectedProjectId,
  currentScanId,
  loading,
  onRefresh,
  onSelectProject,
  onOpenScan,
}: {
  projects: ProjectDetail[];
  selectedProjectId: number | null;
  currentScanId: number | null;
  loading: boolean;
  onRefresh: () => void;
  onSelectProject: (id: number) => void;
  onOpenScan: (scanId: number, projectId: number) => void;
}) {
  const selected = projects.find((p) => p.id === selectedProjectId) || projects[0] || null;
  return (
    <section className="card">
      <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h2 style={{ marginBottom: 4 }}>Projects & scans</h2>
          <p className="hint" style={{ margin: 0 }}>Resume an existing scan or finalized template.</p>
        </div>
        <button onClick={onRefresh} disabled={loading}>{loading ? "Refreshing..." : "Refresh"}</button>
      </div>
      {projects.length === 0 ? (
        <p className="hint" style={{ marginTop: 12 }}>No projects yet. Create one by uploading a canvas below.</p>
      ) : (
        <div className="row" style={{ marginTop: 12, alignItems: "flex-start" }}>
          <div style={{ minWidth: 260, flex: 1 }}>
            <label>Project
              <select value={selected?.id ?? ""} onChange={(e) => onSelectProject(Number(e.target.value))}>
                {projects.map((p) => <option key={p.id} value={p.id}>#{p.id} — {p.title}</option>)}
              </select>
            </label>
          </div>
          <div style={{ flex: 2, minWidth: 280 }}>
            <div className="hint" style={{ marginBottom: 6 }}>Scans</div>
            <div style={{ display: "grid", gap: 8 }}>
              {(selected?.scans || []).length === 0 && <div className="hint">No scans in this project.</div>}
              {(selected?.scans || []).map((scan: Scan) => (
                <div key={scan.id} className="row" style={{ justifyContent: "space-between", alignItems: "center", border: "1px solid #e2e5ea", borderRadius: 8, padding: "8px 10px", background: currentScanId === scan.id ? "#fffaf0" : "#fff" }}>
                  <div>
                    <div><b>{scanLabel(scan)}</b></div>
                    <div className="hint">{scan.source_name || "upload"}{scan.error ? ` · ${scan.error}` : ""}</div>
                  </div>
                  <button className={currentScanId === scan.id ? "primary" : ""} onClick={() => onOpenScan(scan.id, selected!.id)}>
                    {currentScanId === scan.id ? "Open" : "Resume"}
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

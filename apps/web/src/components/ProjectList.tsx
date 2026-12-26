import Link from "next/link";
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
  onSelectProject,
}: {
  projects: ProjectDetail[];
  selectedProjectId: number | null;
  onSelectProject: (id: number) => void;
}) {
  const selected = projects.find((p) => p.id === selectedProjectId) || projects[0] || null;
  return (
    <section className="card">
      <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h2 style={{ marginBottom: 4 }}>Projects & scans</h2>
          <p className="hint" style={{ margin: 0 }}>Resume an existing scan or finalized template.</p>
        </div>
        <div className="row" style={{ gap: 8 }}>
          {selected && <Link className="button-link" href={`/scans/new?projectId=${selected.id}`}>New scan</Link>}
          <Link className="button-link primary" href="/project/new">New project</Link>
        </div>
      </div>
      {projects.length === 0 ? (
        <p className="hint" style={{ marginTop: 12 }}>No projects yet. <Link href="/project/new">Create one by uploading a canvas</Link>.</p>
      ) : (
        <div className="row" style={{ marginTop: 12, alignItems: "flex-start" }}>
          <div style={{ minWidth: 260, flex: 1 }}>
            <div className="block-title">Project</div>
            <select aria-label="Project" style={{ width: "100%" }} value={selected?.id ?? ""} onChange={(e) => onSelectProject(Number(e.target.value))}>
              {projects.map((p) => <option key={p.id} value={p.id}>#{p.id} — {p.title}</option>)}
            </select>
          </div>
          <div style={{ flex: 2, minWidth: 280 }}>
            <div className="block-title">Scans</div>
            <div style={{ display: "grid", gap: 8 }}>
              {(selected?.scans || []).length === 0 && <div className="hint">No scans in this project.</div>}
              {(selected?.scans || []).map((scan: Scan) => (
                <div key={scan.id} className="row" style={{ justifyContent: "space-between", alignItems: "center", border: "1px solid #e2e5ea", borderRadius: 8, padding: "8px 10px", background: "#fff" }}>
                  <div>
                    <div><b>{scanLabel(scan)}</b></div>
                    <div className="hint">{scan.source_name || "upload"}{scan.error ? ` · ${scan.error}` : ""}</div>
                  </div>
                  <div className="row" style={{ gap: 8 }}>
                    <Link className="button-link" href={`/scans/${scan.id}`}>{scan.template_id ? "Open scan" : "Continue"}</Link>
                    {scan.template_id ? <Link className="button-link" href={`/templates/${scan.template_id}`}>Open coloring</Link> : null}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

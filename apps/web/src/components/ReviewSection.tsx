import { API } from "../lib/api";
import type { Cluster, Region, Token } from "../lib/types";

type Props = {
  clusters: Cluster[];
  tokens: Token[];
  regions: Region[];
  selected: Region | null;
  expandedClusters: Set<number>;
  setExpandedClusters: React.Dispatch<React.SetStateAction<Set<number>>>;
  tokenFilter: "all" | "low" | "needs-review";
  setTokenFilter: (v: "all" | "low" | "needs-review") => void;
  applyCluster: (clusterId: number, value: string) => void;
  applyToken: (tokenId: number, value: string) => void;
  saveSpecificRegion: (regionId: number, label: number) => void;
  showRegion: (r: Region) => void;
  showToast: (msg: string, kind?: "ok" | "error") => void;
};

function confidenceLabel(confidence: number) {
  const pct = Math.round((confidence || 0) * 100);
  return pct >= 85 ? "high" : pct >= 60 ? "medium" : "low";
}
function sourceBadge(token: any) {
  if (token.label_state === "manual" || token.label_manual) return <span className="badge manual">manual</span>;
  if (token.label_state === "needs-review" || token.label == null) return <span className="badge needs">needs review</span>;
  return <span className="badge auto">auto · {token.label_source || "ocr"}</span>;
}

export function ReviewSection({ clusters, tokens, regions, selected, expandedClusters, setExpandedClusters, tokenFilter, setTokenFilter, applyCluster, applyToken, saveSpecificRegion, showRegion, showToast }: Props) {
  const visibleTokens = tokens.filter((t: any) => tokenFilter === "all" || (tokenFilter === "low" && (t.confidence || 0) < 0.6) || (tokenFilter === "needs-review" && (t.label == null || t.label_state === "needs-review")));
  return (
    <section className="card">
      <h2><span className="step">3</span>Review numbers</h2>
      <p className="hint">OCR suggestions are applied automatically where confident. Fix clusters/tokens here; click the image to correct specific regions.</p>
      <div className="cluster-grid">
        {clusters.map((c: any) => {
          const expanded = expandedClusters.has(c.id);
          const manual = c.label_manual_count > 0;
          return <div key={c.id} className={`cluster ${c.needs_review ? "needs-review" : ""} ${manual ? "manual-cluster" : ""}`}>
            <img src={`${API}${c.medoid_url}`} alt="crop" />
            <div><b>{c.needs_review ? "Needs review" : `Number ${c.label}`}</b> {manual ? <span className="badge manual">manual</span> : <span className="badge auto">auto</span>}</div>
            <div className="hint">{c.size} tokens · {(c.confidence * 100).toFixed(0)}% · {confidenceLabel(c.confidence)} confidence</div>
            <div className="row">
              <input type="number" min={1} max={24} defaultValue={c.needs_review ? "" : c.label} id={`cluster-${c.id}`} style={{ width: 76 }} />
              <button onClick={() => applyCluster(c.id, (document.getElementById(`cluster-${c.id}`) as HTMLInputElement).value)}>Apply to all</button>
              <button onClick={() => setExpandedClusters(prev => { const next = new Set(prev); if (next.has(c.id)) next.delete(c.id); else next.add(c.id); return next; })}>
                {expanded ? "Hide tokens" : `Tokens (${c.tokens?.length || 0})`}
              </button>
            </div>
            {expanded && <div className="token-list">
              {(c.tokens || []).map((t: any) => (
                <div className="token-row" key={t.id}>
                  <img src={t.crop_url} alt={`token ${t.id}`} />
                  <div className="token-meta">
                    <div><b>Token {t.id}</b> · region {t.raster_id || "—"}</div>
                    <div className="hint">suggestion {t.suggestion ?? "—"} · {(t.confidence * 100).toFixed(0)}% · {confidenceLabel(t.confidence)}</div>
                    <div>{sourceBadge(t)}</div>
                  </div>
                  <div className="row">
                    <input type="number" min={1} max={24} defaultValue={t.label ?? t.suggestion ?? ""} id={`token-${t.id}`} style={{ width: 70 }} />
                    <button onClick={() => applyToken(t.id, (document.getElementById(`token-${t.id}`) as HTMLInputElement).value)}>Save</button>
                  </div>
                </div>
              ))}
            </div>}
          </div>;
        })}
      </div>

      {tokens.length > 0 && <div className="token-review-panel">
        <div className="row" style={{ marginBottom: 10 }}>
          <b>Token-level review</b>
          <select value={tokenFilter} onChange={e => setTokenFilter(e.target.value as any)}>
            <option value="needs-review">Needs review</option>
            <option value="low">Low confidence (&lt;60%)</option>
            <option value="all">All tokens</option>
          </select>
          <span className="hint">{tokens.length} tokens total</span>
        </div>
        <div className="token-grid">
          {visibleTokens.map((t: any) => (
            <div className="token-tile" key={t.id}>
              <img src={t.crop_url} alt={`token ${t.id}`} />
              <div className="hint">#{t.id} · {t.raster_id || "—"}</div>
              <div>{(t.confidence * 100).toFixed(0)}% · {confidenceLabel(t.confidence)}</div>
              <div>{sourceBadge(t)}</div>
              <div className="row">
                <input type="number" min={1} max={24} defaultValue={t.label ?? t.suggestion ?? ""} id={`tile-token-${t.id}`} style={{ width: 64 }} />
                <button onClick={() => applyToken(t.id, (document.getElementById(`tile-token-${t.id}`) as HTMLInputElement).value)}>Save</button>
              </div>
            </div>
          ))}
        </div>
        {visibleTokens.length === 0 && <p className="hint">No tokens match this filter.</p>}
      </div>}

      {regions.some((r: any) => r.needs_review) && <div style={{ marginTop: 18, paddingTop: 14, borderTop: "1px solid #e2e5ea" }}>
        <h3 style={{ margin: "0 0 6px", fontSize: 15 }}>Regions needing a number</h3>
        <p className="hint">These regions have no parsed/assigned number. Click “Show” to highlight them on the image, then enter a number.</p>
        <div className="palette-rows">
          {regions.filter((r: any) => r.needs_review).map((r: any) => (
            <div className="palette-row" key={r.id} style={selected?.id === r.id ? { borderColor: "#f0b429", background: "#fffaf0" } : undefined}>
              <b style={{ minWidth: 90 }}>Region {r.raster_id}</b>
              <span className="hint">{Math.round(r.area_px)} px²</span>
              <button onClick={() => showRegion(r)}>Show</button>
              <input type="number" min={1} max={24} defaultValue={r.number ?? ""} id={`region-needs-${r.id}`} style={{ width: 76 }} />
              <button className="primary" onClick={() => {
                const v = Number((document.getElementById(`region-needs-${r.id}`) as HTMLInputElement).value);
                if (!v) return showToast("Enter a number first", "error");
                saveSpecificRegion(r.id, v);
              }}>Save</button>
            </div>
          ))}
        </div>
      </div>}
    </section>
  );
}

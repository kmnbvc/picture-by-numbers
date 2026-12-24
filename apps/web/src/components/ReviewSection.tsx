import { API } from "../lib/api";
import { MAX_NUMBERS } from "../lib/types";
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

function confidenceBand(confidence: number) {
  const pct = Math.round((confidence || 0) * 100);
  return pct >= 85 ? "high" : pct >= 60 ? "medium" : "low";
}
function confidencePct(confidence: number) {
  return Math.round((confidence || 0) * 100);
}
function ConfidenceBadge({ confidence }: { confidence: number }) {
  const band = confidenceBand(confidence);
  return <span className={`conf-badge conf-${band}`}>{confidencePct(confidence)}% · {band}</span>;
}
function sourceBadge(token: any) {
  if (token.label_state === "manual" || token.label_manual) return <span className="badge manual">manual</span>;
  if (token.label_state === "needs-review" || token.label == null) return <span className="badge needs">needs review</span>;
  return <span className="badge auto">auto · {token.label_source || "ocr"}</span>;
}

export function ReviewSection({ clusters, tokens, regions, selected, expandedClusters, setExpandedClusters, tokenFilter, setTokenFilter, applyCluster, applyToken, saveSpecificRegion, showRegion, showToast }: Props) {
  const visibleTokens = tokens.filter((t: any) => tokenFilter === "all" || (tokenFilter === "low" && (t.confidence || 0) < 0.6) || (tokenFilter === "needs-review" && (t.label == null || t.label_state === "needs-review")));
  const sortedClusters = [...clusters].sort((a: any, b: any) => {
    const ar = a.needs_review ? 0 : 1;
    const br = b.needs_review ? 0 : 1;
    if (ar !== br) return ar - br;
    return (a.confidence || 0) - (b.confidence || 0);
  });
  const needsReviewClusters = clusters.filter((c: any) => c.needs_review).length;
  const lowConfidenceClusters = clusters.filter((c: any) => (c.confidence || 0) < 0.6 && !c.needs_review).length;
  const needsReviewTokens = tokens.filter((t: any) => t.label == null || t.label_state === "needs-review").length;
  const lowConfidenceTokens = tokens.filter((t: any) => (t.confidence || 0) < 0.6).length;
  const needsReviewRegions = regions.filter((r: any) => r.needs_review).length;
  const ready = needsReviewClusters === 0 && needsReviewTokens === 0 && needsReviewRegions === 0;
  return (
    <section className="card">
      <h2><span className="step">3</span>Review numbers</h2>
      <p className="hint">Fix anything marked <b>Needs review</b> or <b>low confidence</b>. Cluster fixes apply to all matching tokens; token/region fixes override specific cases.</p>

      <div className="review-summary" aria-label="Review summary">
        <span className={`review-pill ${ready ? "ok" : "warn"}`}>{ready ? "Ready to finalize" : "Review needed"}</span>
        <span className={`review-pill ${needsReviewClusters ? "warn" : ""}`}>Clusters needing review: <b>{needsReviewClusters}</b></span>
        <span className={`review-pill ${needsReviewTokens ? "warn" : ""}`}>Tokens needing review: <b>{needsReviewTokens}</b></span>
        <span className={`review-pill ${needsReviewRegions ? "warn" : ""}`}>Regions needing number: <b>{needsReviewRegions}</b></span>
        <span className="review-pill">Low-confidence clusters: <b>{lowConfidenceClusters}</b></span>
        <span className="review-pill">Low-confidence tokens: <b>{lowConfidenceTokens}</b></span>
      </div>
      <div className="cluster-grid">
        {sortedClusters.map((c: any) => {
          const expanded = expandedClusters.has(c.id);
          const manual = c.label_manual_count > 0;
          const band = confidenceBand(c.confidence || 0);
          return <div key={c.id} className={`cluster ${c.needs_review ? "needs-review" : ""} ${manual ? "manual-cluster" : ""}`}>
            <img src={`${API}${c.medoid_url}`} alt="crop" />
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <b>{c.needs_review ? "Needs review" : `Number ${c.label}`}</b>
              {manual ? <span className="badge manual">manual</span> : <span className="badge auto">auto</span>}
              <ConfidenceBadge confidence={c.confidence || 0} />
            </div>
            <div className="hint">{c.size} tokens{c.needs_review ? " · assign a number to clear review" : " · looks OK"}{band === "low" && !c.needs_review ? " · check this group" : ""}</div>
            <div className="cluster-actions">
              <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 600 }}>Number
                <input type="number" min={1} max={MAX_NUMBERS} defaultValue={c.needs_review ? "" : c.label} id={`cluster-${c.id}`} style={{ width: 84 }} placeholder={`1-${MAX_NUMBERS}`} />
              </label>
              <button className="primary" onClick={() => applyCluster(c.id, (document.getElementById(`cluster-${c.id}`) as HTMLInputElement).value)}>Apply to all</button>
              <button onClick={() => setExpandedClusters(prev => { const next = new Set(prev); if (next.has(c.id)) next.delete(c.id); else next.add(c.id); return next; })}>
                {expanded ? "Hide tokens" : `Tokens (${c.tokens?.length || 0})`}
              </button>
            </div>
            {expanded && <div className="token-list">
              {(c.tokens || []).map((t: any) => (
                <div className="token-row" key={t.id}>
                  <img src={t.crop_url?.startsWith("http") ? t.crop_url : `${API}${t.crop_url}`} alt={`token ${t.id}`} />
                  <div className="token-meta">
                    <div><b>Token {t.id}</b> · region {t.raster_id || "—"}</div>
                    <div className="hint">suggestion {t.suggestion ?? "—"} · <ConfidenceBadge confidence={t.confidence || 0} /></div>
                    <div>{sourceBadge(t)}</div>
                  </div>
                  <div className="row">
                    <input type="number" min={1} max={MAX_NUMBERS} defaultValue={t.label ?? t.suggestion ?? ""} id={`token-${t.id}`} style={{ width: 70 }} />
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
          <span className="hint">{visibleTokens.length} shown · {tokens.length} total</span>
        </div>
        <p className="hint" style={{ marginTop: 0 }}>Use this when a cluster is mixed up (e.g. 6/8/9). Saving a token fixes only that token.</p>
        <div className="token-grid">
          {visibleTokens.map((t: any) => {
            const needs = t.label == null || t.label_state === "needs-review";
            const low = (t.confidence || 0) < 0.6;
            return (
              <div className={`token-tile ${needs ? "needs" : low ? "lowconf" : ""}`} key={t.id}>
                <img src={t.crop_url?.startsWith("http") ? t.crop_url : `${API}${t.crop_url}`} alt={`token ${t.id}`} />
                <div className="hint">#{t.id} · region {t.raster_id || "—"}</div>
                <div><ConfidenceBadge confidence={t.confidence || 0} /></div>
                <div>{sourceBadge(t)}</div>
                <div className="row">
                  <input type="number" min={1} max={MAX_NUMBERS} defaultValue={t.label ?? t.suggestion ?? ""} id={`tile-token-${t.id}`} style={{ width: 68 }} placeholder="#" />
                  <button onClick={() => applyToken(t.id, (document.getElementById(`tile-token-${t.id}`) as HTMLInputElement).value)}>Save</button>
                </div>
              </div>
            );
          })}
        </div>
        {visibleTokens.length === 0 && <p className="hint">No tokens match this filter. {tokenFilter === "needs-review" ? "All detected tokens have labels." : "Try another filter."}</p>}
      </div>}

      {regions.some((r: any) => r.needs_review) && <div style={{ marginTop: 18, paddingTop: 14, borderTop: "1px solid #e2e5ea" }}>
        <h3 style={{ margin: "0 0 6px", fontSize: 15 }}>Regions needing a number</h3>
        <p className="hint">These regions still have no number. Click <b>Show</b> to jump to the canvas highlight, then enter the correct number.</p>
        <div className="palette-rows">
          {regions.filter((r: any) => r.needs_review).map((r: any) => (
            <div className="palette-row" key={r.id} style={selected?.id === r.id ? { borderColor: "#f0b429", background: "#fffaf0" } : undefined}>
              <b style={{ minWidth: 90 }}>Region {r.raster_id}</b>
              <span className="hint">{Math.round(r.area_px)} px²</span>
              <button onClick={() => showRegion(r)}>Show</button>
              <input type="number" min={1} max={MAX_NUMBERS} defaultValue={r.number ?? ""} id={`region-needs-${r.id}`} style={{ width: 76 }} placeholder={`1-${MAX_NUMBERS}`} />
              <button className="primary" onClick={() => {
                const v = Number((document.getElementById(`region-needs-${r.id}`) as HTMLInputElement).value);
                if (!v) return showToast("Enter a number first", "error");
                saveSpecificRegion(r.id, v);
              }}>Save number</button>
            </div>
          ))}
        </div>
      </div>}
    </section>
  );
}

import type {
  Cluster,
  ClustersResponse,
  PalettePreset,
  PaletteRecord,
  PaletteResponse,
  Project,
  ProjectDetail,
  Region,
  RegionAtResponse,
  RegionsResponse,
  Scan,
  Template,
  Token,
  TokensResponse,
} from "./types";

export const API = process.env.NEXT_PUBLIC_API_BASE || "";

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API}${path}`, { credentials: "include", ...options });
  const text = await res.text();
  let payload: any = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }
  if (!res.ok) {
    const detail = typeof payload?.detail === "string" ? payload.detail : `${res.status} ${res.statusText}`;
    throw new Error(detail);
  }
  return payload as T;
}

function jsonBody(body: unknown): RequestInit {
  return { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export const client = {
  listPalettes: () => request<PalettePreset[]>("/v1/palettes"),
  listProjects: () => request<Project[]>("/v1/projects"),
  createProject: (title: string) => request<Project>("/v1/projects", { method: "POST", ...jsonBody({ title }) }),
  getProject: (projectId: number) => request<ProjectDetail>(`/v1/projects/${projectId}`),

  uploadScan: (projectId: number, file: File, quad?: [number, number][]) => {
    const form = new FormData();
    form.append("file", file);
    const quadParam = quad && quad.length === 4 ? `?quad=${encodeURIComponent(JSON.stringify(quad))}` : "";
    return request<Scan>(`/v1/projects/${projectId}/scans${quadParam}`, { method: "POST", body: form });
  },

  getScan: (scanId: number) => request<Scan>(`/v1/scans/${scanId}`),
  getClusters: (scanId: number) => request<ClustersResponse>(`/v1/scans/${scanId}/clusters`),
  getTokens: (scanId: number) => request<TokensResponse>(`/v1/scans/${scanId}/tokens`),
  getRegions: (scanId: number) => request<RegionsResponse>(`/v1/scans/${scanId}/regions`),
  getRegionAt: (scanId: number, x: number, y: number) => request<RegionAtResponse>(`/v1/scans/${scanId}/region-at?x=${x}&y=${y}`),

  patchCluster: (scanId: number, clusterId: number, label: number) =>
    request<Cluster>(`/v1/scans/${scanId}/clusters/${clusterId}`, { method: "PATCH", ...jsonBody({ label }) }),
  patchToken: (scanId: number, tokenId: number, label: number) =>
    request<Token>(`/v1/scans/${scanId}/tokens/${tokenId}`, { method: "PATCH", ...jsonBody({ label }) }),
  patchRegion: (scanId: number, regionId: number, label: number) =>
    request<Region>(`/v1/scans/${scanId}/regions/${regionId}`, { method: "PATCH", ...jsonBody({ label }) }),

  getPalette: (scanId: number) => request<PaletteResponse>(`/v1/scans/${scanId}/palette`),
  savePalette: (scanId: number, body: { paletteId?: string; entries?: Record<string, { hex: string; name?: string }> }) =>
    request<PaletteRecord>(`/v1/scans/${scanId}/palette`, { method: "POST", ...jsonBody(body) }),

  finalize: (scanId: number) => request<Template>(`/v1/scans/${scanId}/finalize`, { method: "POST" }),
  getTemplateForScan: (scanId: number) => request<Template>(`/v1/scans/${scanId}/template`),
  getTemplate: (templateId: number) => request<Template>(`/v1/templates/${templateId}`),
};

// Backward-compatible helper (untyped) for rare cases.
export const api = request;

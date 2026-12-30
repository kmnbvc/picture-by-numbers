import type {
  AuthStatus,
  Cluster,
  ClustersResponse,
  FillDelta,
  FillsResponse,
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

export class ApiError extends Error {
  status: number;
  detail: string;
  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function isUnauthorized(err: unknown): boolean {
  return err instanceof ApiError && err.status === 401;
}

export function errorMessage(err: unknown, fallback = "Something went wrong"): string {
  if (err instanceof ApiError) return err.detail || fallback;
  if (err instanceof Error) return err.message || fallback;
  if (typeof err === "string" && err.trim()) return err;
  return fallback;
}

function formatDetail(payload: any, status: number, statusText: string): string {
  const detail = payload?.detail;
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((d: any) => {
      const loc = Array.isArray(d?.loc) ? d.loc.filter((x: any) => x !== "body").join(".") : "";
      const msg = typeof d?.msg === "string" ? d.msg : typeof d === "string" ? d : JSON.stringify(d);
      return loc ? `${loc}: ${msg}` : msg;
    }).filter(Boolean);
    if (parts.length) return parts.join("; ");
  }
  if (typeof payload === "string" && payload.trim()) return payload;
  return `${status} ${statusText}`.trim() || "Request failed";
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API}${path}`, { credentials: "include", ...options });
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Network request failed";
    throw new ApiError(0, `Cannot reach API${msg ? `: ${msg}` : ""}`);
  }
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
    throw new ApiError(res.status, formatDetail(payload, res.status, res.statusText));
  }
  return payload as T;
}

function jsonBody(body: unknown): RequestInit {
  return { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export const client = {
  authStatus: () => request<AuthStatus>("/v1/auth/status"),
  login: (password: string) => request<{ ok: boolean; auth?: string }>("/v1/auth/login", { method: "POST", ...jsonBody({ password }) }),
  logout: async () => {
    // API may return a redirect; avoid following it into API root. Also tolerate non-JSON.
    try {
      await fetch(`${API}/v1/auth/logout`, { method: "POST", credentials: "include", redirect: "manual" });
    } catch {
      // ignore network/logout hiccups; local UI will clear state
    }
  },

  listPalettes: () => request<PalettePreset[]>("/v1/palettes"),
  listProjects: () => request<Project[]>("/v1/projects"),
  createProject: (title: string) => request<Project>("/v1/projects", { method: "POST", ...jsonBody({ title }) }),
  getProject: (projectId: number) => request<ProjectDetail>(`/v1/projects/${projectId}`),
  getScan: (scanId: number) => request<Scan>(`/v1/scans/${scanId}`),
  deleteScan: (scanId: number) => request<void>(`/v1/scans/${scanId}`, { method: "DELETE" }),
  createScan: async (projectId: number, file: File, quad?: [number, number][]) => {
    const form = new FormData();
    form.append("file", file);
    const query = quad ? `?quad=${encodeURIComponent(JSON.stringify(quad))}` : "";
    return request<Scan>(`/v1/projects/${projectId}/scans${query}`, { method: "POST", body: form });
  },
  getClusters: (scanId: number) => request<ClustersResponse>(`/v1/scans/${scanId}/clusters`),
  getTokens: (scanId: number) => request<TokensResponse>(`/v1/scans/${scanId}/tokens`),
  getRegions: (scanId: number) => request<RegionsResponse>(`/v1/scans/${scanId}/regions`),
  getRegionAt: (scanId: number, x: number, y: number) => request<RegionAtResponse>(`/v1/scans/${scanId}/region-at?x=${x}&y=${y}`),
  patchRegion: (scanId: number, regionId: number, label: number) => request<Region>(`/v1/scans/${scanId}/regions/${regionId}`, { method: "PATCH", ...jsonBody({ label }) }),
  patchCluster: (scanId: number, clusterId: number, label: number) => request<Cluster>(`/v1/scans/${scanId}/clusters/${clusterId}`, { method: "PATCH", ...jsonBody({ label }) }),
  patchToken: (scanId: number, tokenId: number, label: number) => request<Token>(`/v1/scans/${scanId}/tokens/${tokenId}`, { method: "PATCH", ...jsonBody({ label }) }),
  getPalette: (scanId: number) => request<PaletteResponse>(`/v1/scans/${scanId}/palette`),
  savePalette: (scanId: number, payload: { paletteId?: string; entries?: Record<string, { hex: string; name?: string } | string> }) =>
    request<PaletteRecord>(`/v1/scans/${scanId}/palette`, { method: "POST", ...jsonBody(payload) }),
  finalize: (scanId: number) => request<Template>(`/v1/scans/${scanId}/finalize`, { method: "POST" }),
  getTemplate: (scanId: number) => request<Template>(`/v1/scans/${scanId}/template`),
  getTemplateById: (templateId: number) => request<Template>(`/v1/templates/${templateId}`),
  getFills: (templateId: number) => request<FillsResponse>(`/v1/templates/${templateId}/fills`),
  putFills: (templateId: number, fills: FillDelta[]) =>
    request<FillsResponse>(`/v1/templates/${templateId}/fills`, {
      method: "PUT",
      ...jsonBody({ fills }),
    }),
  clearFills: (templateId: number) =>
    request<FillsResponse>(`/v1/templates/${templateId}/fills`, { method: "DELETE" }),
  shuffleTemplateColors: (templateId: number) =>
    request<Template>(`/v1/templates/${templateId}/colors/shuffle`, { method: "POST" }),
  setTemplateColor: (templateId: number, number: number, colorHex: string) =>
    request<Template>(`/v1/templates/${templateId}/colors/${number}`, { method: "PATCH", ...jsonBody({ color_hex: colorHex }) }),
};

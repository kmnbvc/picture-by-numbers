/** Shared API DTOs for web/client use (M1/M2 port). */

export type ScanStatus = "queued" | "running" | "ready" | "failed";

export interface Project {
  id: number;
  title: string;
  created_at: string;
}

export interface ScanQuality {
  quad_detected?: boolean;
  coverage?: number;
  blur_variance?: number;
  [key: string]: unknown;
}

export interface ScanUrls {
  detail: string;
  rectified: string;
  label: string;
  outline: string;
}

export interface ScanJob {
  status: string;
  attempts: number;
  error?: string | null;
}

export interface Scan {
  id: number;
  project_id: number;
  source_key?: string;
  source_name?: string;
  status: ScanStatus;
  quad?: [number, number][] | null;
  requested_quad?: [number, number][] | null;
  rectified_key?: string | null;
  label_key?: string | null;
  outline_key?: string | null;
  width?: number | null;
  height?: number | null;
  quality?: ScanQuality | null;
  error?: string | null;
  created_at?: string;
  updated_at?: string;
  urls?: ScanUrls;
  job?: ScanJob | null;
  regions_total?: number;
  regions_needs_review?: number;
  template_id?: number | null; // present in project scan listing
}

export interface ProjectDetail extends Project {
  scans: Scan[];
}

export interface Region {
  id: number;
  raster_id: number;
  number: number | null;
  polygon: [number, number][];
  centroid: [number, number];
  bbox: [number, number, number, number];
  area_px: number;
  needs_review: boolean;
  manual: number | boolean;
}

export interface NumberSummary {
  number: number;
  count: number;
}

export interface RegionsResponse {
  regions: Region[];
  numbers: NumberSummary[];
  needs_review: number;
}

export interface Token {
  id: number;
  scan_id: number;
  token_no: number;
  bbox: [number, number, number, number];
  crop_key: string;
  raster_id: number;
  suggestion: number | null;
  confidence: number;
  label_source: string;
  label: number | null;
  label_manual: number | boolean;
  crop_url?: string;
  label_state?: "manual" | "auto" | "needs-review";
  confidence_band?: "high" | "medium" | "low";
}

export interface Cluster {
  id: number;
  label: number | null;
  needs_review: boolean;
  size: number;
  confidence: number;
  label_manual_count: number;
  medoid_key: string;
  medoid_url?: string;
  tokens: Token[];
}

export interface ClustersResponse { clusters: Cluster[]; }
export interface TokensResponse { tokens: Token[]; }

export interface PaletteEntry { hex: string; name?: string; }
export interface PalettePreset { id: string; name: string; entries: Record<string, PaletteEntry>; }
export interface PaletteRecord { id: number; scan_id: number; name: string; entries: Record<string, PaletteEntry>; created_at: string; }
export interface PaletteResponse { palette: PaletteRecord | null; }

export interface TemplateRegion extends Region {
  color_hex?: string;
  target_color_hex?: string | null;
  filled_color_hex?: string | null;
}

export interface Fill {
  region_id: number;
  color_hex: string;
  updated_at: string;
}

/** null color_hex clears the fill for that region. */
export interface FillDelta {
  region_id: number;
  color_hex: string | null;
}

export interface FillProgressNumber {
  number: number;
  color_hex?: string | null;
  total: number;
  filled: number;
  remaining: number;
  done: boolean;
}

export interface FillProgress {
  total_regions: number;
  filled_regions: number;
  remaining_regions: number;
  percent: number;
  by_number: FillProgressNumber[];
}

export interface Template {
  id: number;
  scan_id: number;
  palette_id?: number | null;
  label_key: string;
  outline_key: string;
  export_key?: string | null;
  width: number;
  height: number;
  number_to_color: Record<string, string>;
  created_at: string;
  palette: PaletteRecord | null;
  regions: TemplateRegion[];
  fills: Fill[];
  progress: FillProgress;
  urls: { label: string; outline: string; export: string };
}

export interface FillsResponse {
  template_id: number;
  fills: Fill[];
  progress: FillProgress;
}

export interface RegionAtResponse { raster_id: number | null; region: Region | null; }


export interface AuthStatus {
  auth_enabled: boolean;
  authenticated: boolean;
}

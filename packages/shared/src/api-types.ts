/** Minimal shared API shapes for the web client (M1 production port). */
export type ScanStatus = "queued" | "running" | "ready" | "failed";

export interface Scan {
  id: number;
  project_id: number;
  status: ScanStatus;
  width?: number;
  height?: number;
  quality?: { quad_detected?: boolean; coverage?: number; blur_variance?: number };
  regions_total?: number;
  regions_needs_review?: number;
  urls?: { rectified: string; label: string; outline: string };
  error?: string | null;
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

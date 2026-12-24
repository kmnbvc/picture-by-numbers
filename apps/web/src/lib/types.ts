/** Keep in sync with pbs_spike.config.MAX_NUMBERS (1-2 digit labels). */
export const MAX_NUMBERS = 99;

export type {
  ScanStatus,
  Project,
  ProjectDetail,
  Scan,
  ScanQuality,
  ScanUrls,
  Region,
  NumberSummary,
  RegionsResponse,
  Token,
  Cluster,
  ClustersResponse,
  TokensResponse,
  PalettePreset,
  PaletteEntry,
  PaletteRecord,
  PaletteResponse,
  Template,
  TemplateRegion,
  Fill,
  FillDelta,
  FillProgress,
  FillProgressNumber,
  FillsResponse,
  RegionAtResponse,
  AuthStatus,
} from "@shared/api-types";

export type { PalettePreset as Preset } from "@shared/api-types";

export type Gate = { width: number; height: number; blurVariance: number; glareRatio: number; ok: boolean };
export type Point = { x: number; y: number };
export type ToastState = { msg: string; kind?: "ok" | "error" } | null;

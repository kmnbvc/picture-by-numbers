export type Scan = any;
export type Region = any;
export type Cluster = any;
export type Token = any;
export type Preset = { id: string; name: string; entries: Record<string, { hex: string; name?: string }> };

export type Gate = { width: number; height: number; blurVariance: number; glareRatio: number; ok: boolean };
export type Point = { x: number; y: number };
export type ToastState = { msg: string; kind?: "ok" | "error" } | null;

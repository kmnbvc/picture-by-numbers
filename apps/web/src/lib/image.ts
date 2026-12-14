import type { Gate, Point } from "./types";

export function defaultQuad(w: number, h: number): Point[] {
  const m = Math.round(Math.min(w, h) * 0.06);
  return [
    { x: m, y: m },
    { x: w - m, y: m },
    { x: w - m, y: h - m },
    { x: m, y: h - m },
  ];
}

export function clampPoint(p: Point, w: number, h: number): Point {
  return { x: Math.min(w - 1, Math.max(0, p.x)), y: Math.min(h - 1, Math.max(0, p.y)) };
}

const CAMERA_CONSTRAINTS: MediaStreamConstraints[] = [
  { video: { facingMode: { ideal: "environment" }, width: { ideal: 2560 }, height: { ideal: 1920 } }, audio: false },
  { video: { facingMode: { ideal: "environment" } }, audio: false },
  { video: true, audio: false },
];

export async function openCameraStream(): Promise<MediaStream> {
  let lastError: any = null;
  for (const constraints of CAMERA_CONSTRAINTS) {
    try {
      return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err: any) {
      lastError = err;
      if (err?.name === "NotAllowedError" || err?.name === "SecurityError") throw err;
    }
  }
  throw lastError || new Error("Could not start camera.");
}

export async function cameraErrorMessage(err: any): Promise<string> {
  let videoInputs = 0;
  try {
    videoInputs = (await navigator.mediaDevices.enumerateDevices()).filter((device) => device.kind === "videoinput").length;
  } catch {
    // ignore
  }
  if (err?.name === "NotAllowedError") return "Camera permission was denied. Allow camera access in your browser settings, or choose a photo file instead.";
  if (err?.name === "NotFoundError") return videoInputs ? "No usable camera was found. Connect/enable a camera, or choose a photo file instead." : "No camera is available on this device/browser. Choose a photo file instead.";
  if (err?.name === "NotReadableError") return "The camera is already in use or unavailable. Close other apps using it, or choose a photo file instead.";
  if (err?.name === "OverconstrainedError") return "This camera cannot provide the requested video settings. Try again, or choose a photo file instead.";
  if (err?.name === "SecurityError") return "Camera access requires HTTPS or localhost. Open the app over HTTPS/localhost, or choose a photo file instead.";
  return `${err?.message || "Could not start the camera."} Choose a photo file instead.`;
}

export function analyzeImageData(data: Uint8ClampedArray, width: number, height: number, sourceWidth = width, sourceHeight = height): Gate {
  let sum = 0, sum2 = 0, count = 0, bright = 0;
  for (let y = 1; y < height - 1; y += 2) {
    for (let x = 1; x < width - 1; x += 2) {
      const i = (y * width + x) * 4;
      const g = (data[i] + data[i + 1] + data[i + 2]) / 3;
      const gx = ((data[i + 4] + data[i + 5] + data[i + 6]) / 3) - ((data[i - 4] + data[i - 3] + data[i - 2]) / 3);
      const gy = ((data[i + width * 4] + data[i + width * 4 + 1] + data[i + width * 4 + 2]) / 3) - ((data[i - width * 4] + data[i - width * 4 + 1] + data[i - width * 4 + 2]) / 3);
      const v = Math.abs(gx) + Math.abs(gy);
      sum += v; sum2 += v * v; count++;
      if (g > 245) bright++;
    }
  }
  const mean = count ? sum / count : 0;
  const variance = count ? (sum2 / count) - mean * mean : 0;
  const glare = count ? bright / count : 0;
  return {
    width: sourceWidth,
    height: sourceHeight,
    blurVariance: Number(variance.toFixed(1)),
    glareRatio: Number(glare.toFixed(4)),
    ok: sourceWidth >= 1600 && sourceHeight >= 1600 && variance >= 120 && glare < 0.08,
  };
}

export function drawBitmapToCanvas(
  ctx: CanvasRenderingContext2D,
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  max = 800,
) {
  const scale = Math.min(1, max / Math.max(sourceWidth, sourceHeight));
  const w = Math.max(2, Math.round(sourceWidth * scale));
  const h = Math.max(2, Math.round(sourceHeight * scale));
  ctx.canvas.width = w;
  ctx.canvas.height = h;
  ctx.drawImage(source, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}

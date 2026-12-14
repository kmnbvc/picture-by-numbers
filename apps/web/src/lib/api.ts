export const API = process.env.NEXT_PUBLIC_API_BASE || "";

export async function api(path: string, options: RequestInit = {}) {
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
  if (!res.ok) throw new Error(payload?.detail || `${res.status} ${res.statusText}`);
  return payload;
}

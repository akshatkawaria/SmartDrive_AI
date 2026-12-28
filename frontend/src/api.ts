import type { Trip } from "./types";
export function apiUrl(path: string, hostname = location.hostname) {
  const base = hostname === "smartdrive-ai-1.onrender.com"
    ? "https://smartdrive-ai.onrender.com"
    : "";
  return base + path;
}
const request = async <T>(url: string, init?: RequestInit): Promise<T> => {
  const res = await fetch(apiUrl(url), init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(
      (typeof body.detail === "string"
        ? body.detail
        : res.status === 413
          ? "File too large. Check the upload limit."
          : "") || `Request failed (${res.status})`,
    );
  }
  return res.json();
};
export const catalog = () =>
  request<{ trips: { trip_id: string }[] }>("/api/uah/trips");
export const licensed = (id: string) =>
  request<Trip>("/api/analyze/uah/" + encodeURIComponent(id), {
    method: "POST",
  });
export const health = () =>
  request<{ model_available: boolean; model?: string }>("/api/health");
export const demo = (name: string) =>
  request<Trip>(`/api/analyze/demo?name=${encodeURIComponent(name)}`, {
    method: "POST",
  });
export const upload = (path: "upload" | "sensor-record", data: FormData) =>
  request<Trip>(`/api/analyze/${path}`, { method: "POST", body: data });

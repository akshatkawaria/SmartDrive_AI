import type { Trip } from "../types";
import { apiUrl } from "../api.ts";
import type { Fix } from "./device";
export type Prediction = Trip["windows"][number] & { issued_ms: number };
export type Drive = {
  id: string;
  started_ms: number;
  ended_ms: number | null;
  elapsed: number;
  seq: number;
  counts: number[];
  live: Prediction[];
  windows: Prediction[];
  gps: Fix[];
  signals: Trip["signals"];
  summary: (Trip["summary"] & { aggressive_time_share: number }) | null;
  error: string | null;
  warnings: string[];
  next_at: number;
  quality: { valid_fraction: number; segments: number } | null;
};
export type Entry = Pick<
  Drive,
  "id" | "started_ms" | "ended_ms" | "elapsed" | "summary"
>;
export async function request<T>(
  suffix = "",
  body?: unknown,
  method = body ? "POST" : "GET",
): Promise<T> {
  let key = localStorage.getItem("smartdrive-device");
  if (!key) {
    key = Array.from(crypto.getRandomValues(new Uint8Array(32)), (v) =>
      v.toString(16).padStart(2, "0"),
    ).join("");
    localStorage.setItem("smartdrive-device", key);
  }
  const res = await fetch(apiUrl("/api/live/trips" + suffix), {
    method,
    headers: { "X-Drive-Key": key, "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store",
    signal: AbortSignal.timeout(45000),
  });
  if (!res.ok) {
    const reason = await res.json().catch(() => ({}));
    throw new Error(
      typeof reason.detail === "string"
        ? reason.detail
        : method === "GET"
          ? "Could not load saved drives (" + res.status + ")."
        : "Drive data could not be saved (" + res.status + ").",
    );
  }
  return res.json();
}
export const contains = (w: Prediction, t: number) =>
  w.t_start <= t && t < w.t_end;
export const tint = (w: Prediction) =>
  !w.in_training_range
    ? "#999fa8"
    : w.predicted_class === "Aggressive"
      ? "#ff7068"
      : "#6ace90";
export const percent = (p: number) => (p * 100).toFixed(1) + "%";
export const stamp = (ms: number) => new Date(ms).toLocaleTimeString();
export function distance(points: Fix[]) {
  let total = 0,
    links = 0;
  const rad = Math.PI / 180;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1],
      b = points[i];
    if (!linked(a, b)) continue;
    const h =
      Math.sin(((b.lat - a.lat) * rad) / 2) ** 2 +
      Math.cos(a.lat * rad) *
        Math.cos(b.lat * rad) *
        Math.sin(((b.lon - a.lon) * rad) / 2) ** 2;
    total += 12742 * Math.asin(Math.min(1, Math.sqrt(h)));
    links++;
  }
  return links ? total : null;
}
export function linked(a: Fix, b: Fix) {
  return b.t > a.t && b.t - a.t <= 10 && a.accuracy <= 50 && b.accuracy <= 50;
}
export function groups(points: Fix[]) {
  const result: Fix[][] = [];
  points.forEach((p, i) => {
    if (!i || !linked(points[i - 1], p)) result.push([]);
    result[result.length - 1].push(p);
  });
  return result;
}

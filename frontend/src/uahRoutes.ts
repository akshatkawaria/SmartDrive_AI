import type { Trip } from "./types";

export type Routes = Map<number, NonNullable<Trip["route"]>>;
type Entry = { digest: string; firstFixSeconds: number };

export async function readRoutes(file: File, index: Entry[]): Promise<Routes> {
  if (file.size > 3 * 1024 * 1024)
    throw new Error(
      "Select SmartDrive-UAH.json or one RAW_GPS.txt, not the dataset archive.",
    );
  const input = (await file.text()).trim();
  let files: unknown = [input];
  if (input.startsWith("{")) {
    try {
      files = JSON.parse(input).uahGpsFiles;
    } catch {
      throw new Error(
        "The route file is incomplete. Copy it to your phone again.",
      );
    }
  }
  if (!Array.isArray(files) || !files.length || files.length > index.length)
    throw new Error("Choose the SmartDrive route file or a UAH RAW_GPS.txt.");
  const routes: Routes = new Map();
  for (const source of files) {
    if (typeof source !== "string") throw new Error("Invalid UAH file.");
    const text = source.replace(/\r\n?/g, "\n").trim();
    const bytes = await crypto.subtle.digest(
      "SHA-256",
      new TextEncoder().encode(text),
    );
    const digest = Array.from(new Uint8Array(bytes), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
    const id = index.findIndex((entry) => entry.digest === digest);
    if (id < 0 || routes.has(id))
      throw new Error(
        "No unique match. Choose an original RAW_GPS.txt from a Normal or Aggressive UAH trip.",
      );
    // Same display columns and fix filtering as src.data_loader.load_uah_gps.
    const points = text
      .split("\n")
      .map((line) => {
        const [t, speed_kmh, lat, lon] = line.trim().split(/\s+/).map(Number);
        return { t, speed_kmh, lat, lon };
      })
      .filter(
        ({ t, speed_kmh, lat, lon }) =>
          [t, speed_kmh, lat, lon].every(Number.isFinite) &&
          Math.abs(lat) > 1e-6 &&
          Math.abs(lon) > 1e-6,
      )
      .filter((p, i, all) => !i || p.t > all[i - 1].t);
    if (points.length < 2) throw new Error("No usable route in this file.");
    const origin = points[0].t - index[id].firstFixSeconds;
    routes.set(
      id,
      points.map((p) => ({ ...p, t: Math.round((p.t - origin) * 1e6) / 1e6 })),
    );
  }
  return routes;
}

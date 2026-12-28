// Local-only builder. The key and link must never go in frontend/ or Git.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { createHash, randomBytes, createCipheriv } from "node:crypto";
const path = "data/raw/uah_driveset/";
if (existsSync("frontend/public/uah-demo.bin") || existsSync(path + "SmartDrive-Private-Link.txt")) {
  throw Error("Demo already provisioned. Keep its matching encrypted file and private link together.");
}
const src = JSON.parse(readFileSync(path + "SmartDrive-UAH.json")).uahGpsFiles;
const manifest = JSON.parse(readFileSync("frontend/src/uah-route-index.json"));
if (src.length !== 28 || manifest.length !== 28) throw Error("Missing trips");
const diagrams = src.map((text, id) => {
  if (createHash("sha256").update(text).digest("hex") !== manifest[id].digest)
    throw Error("Unmatched trip");
  const data = text
    .split("\n")
    .map((r) => r.trim().split(/\s+/).slice(0, 4).map(Number))
    .filter(
      ([t, s, a, b]) =>
        [t, s, a, b].every(Number.isFinite) &&
        Math.abs(a) > 1e-6 &&
        Math.abs(b) > 1e-6,
    )
    .filter((p, i, a) => !i || p[0] > a[i - 1][0]);
  const lat = data.map((p) => p[2]),
    lon = data.map((p) => p[3]),
    south = Math.min(...lat),
    west = Math.min(...lon);
  const cos = Math.cos((south * Math.PI) / 180),
    dx = (Math.max(...lon) - west) * cos,
    dy = Math.max(...lat) - south;
  const scale = Math.min(580 / (dx || 1e-8), 175 / (dy || 1e-8));
  // Keep only positions on the small replay canvas. Break the line at missing fixes.
  return data
    .map(([t, , a, b], j) => ({
      t: Math.round((t - data[0][0] + manifest[id].firstFixSeconds) * 10) / 10,
      x: Math.round(300 + ((b - west) * cos - dx / 2) * scale),
      y: Math.round(100 + (dy / 2 - a + south) * scale),
      start: j === 0 || t - data[j - 1][0] > 2,
    }))
    .filter(
      (p, i, a) =>
        p.start || i === a.length - 1 || a[i + 1].start || i % 4 === 0,
    );
});
const key = randomBytes(32),
  iv = randomBytes(12);
const cipher = createCipheriv("aes-256-gcm", key, iv);
const file = Buffer.concat([
  iv,
  cipher.update(JSON.stringify(diagrams)),
  cipher.final(),
  cipher.getAuthTag(),
]);
const url =
  "https://smartdrive-ai-1.onrender.com/#demo=" + key.toString("base64url");
writeFileSync(path + "SmartDrive-Private-Link.txt", url, { flag: "wx" });
mkdirSync("frontend/public", { recursive: true });
writeFileSync("frontend/public/uah-demo.bin", file, { flag: "wx" });
console.log(diagrams.length, "route diagrams");

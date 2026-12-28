import type { Trip } from "./types";

export const demoMode = location.hash.startsWith("#demo=");

export async function loadDiagrams(): Promise<NonNullable<Trip["diagram"]>[]> {
  const encoded = location.hash.slice(6);
  if (!/^[A-Za-z0-9_-]{43}$/.test(encoded)) throw Error("Invalid demo link");
  const bytes = Uint8Array.from(
    atob(encoded.replace(/-/g, "+").replace(/_/g, "/")),
    (c) => c.charCodeAt(0),
  );
  const key = await crypto.subtle.importKey("raw", bytes, "AES-GCM", false, [
    "decrypt",
  ]);
  const response = await fetch("/uah-demo.bin", {
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw Error("Cannot load route diagrams");
  const body = new Uint8Array(await response.arrayBuffer());
  const decoded = await crypto.subtle.decrypt(
    { name: "AES-GCM", iv: body.slice(0, 12) },
    key,
    body.slice(12),
  );
  return JSON.parse(new TextDecoder().decode(decoded));
}

import assert from "node:assert/strict";
import test from "node:test";
import { apiUrl } from "../src/api.ts";
test("Live Drive uses the Render web service and keeps local requests same-origin", () => {
  for (const suffix of ["", "/id", "/id/batches", "/id/end"]) {
    const path = "/api/live/trips" + suffix;
    assert.equal(apiUrl(path, "smartdrive-ai-1.onrender.com"), "https://smartdrive-ai.onrender.com" + path);
    assert.equal(apiUrl(path, "localhost"), path);
  }
});
import { readRoutes } from "../src/uahRoutes.ts";
import { createHash } from "node:crypto";

test("local UAH routes match by content and keep the original clock offset", async () => {
  const gps = "5 0 0 0\n6 50 1 2\n7 52 1 3";
  const index = [{ digest: "other" }, {
    digest: createHash("sha256").update(gps).digest("hex"), firstFixSeconds: 15.4
  }];
  const file = (s) => new File([s], "test");
  for (const source of [gps.replaceAll("\n", "\r\n"), JSON.stringify({uahGpsFiles: [gps]})]) {
    const result = await readRoutes(file(source), index);
    assert.deepEqual(result.get(1).map(p => p.t), [15.4,16.4]);
    assert.equal(result.get(1)[1].speed_kmh, 52);
  }
  await assert.rejects(readRoutes(file(gps + "0"), index), /No unique match/);
  await assert.rejects(readRoutes(file("{"), index), /incomplete/);
});
import { motionClock } from "../src/live/clock.ts";
test("phone clocks retain shared motion timing without inflating duration", () => {
  const start = 1760000000000;
  for (const first of [5100, start + 100, 86400100]) {
    const read = motionClock(start, start - 5000);
    assert.equal(read(first, start + 100), 0.1);
    assert.equal(read(first + 50, start + 320), 0.15);
    assert.equal(read(first - 5, start + 330), 0.095);
    assert.equal(read(first + 86400000, start + 330), null);
  }
});
import { contains, distance, groups, tint } from "../src/live/model.ts";
test("GPS points can belong to both windows, never to an exclusive end", () => {
  const windows = [
    { t_start: 0, t_end: 60 },
    { t_start: 30, t_end: 90 },
  ];
  assert.equal(windows.filter((w) => contains(w, 40)).length, 2);
  assert.deepEqual(
    windows.filter((w) => contains(w, 60)),
    [windows[1]],
  );
  assert.equal(windows.filter((w) => contains(w, 90)).length, 0);
});
test("distance excludes missing or inaccurate GPS stretches", () => {
  const p = { lat: 0, lon: 0, t: 0, accuracy: 5 };
  const q = { ...p, lon: 0.001, t: 5 };
  assert.equal(distance([]), null);
  assert.ok(Math.abs(distance([p, q]) - 0.111195) < 0.00001);
  assert.equal(distance([p, { ...q, t: 15 }]), null);
  assert.equal(groups([p, q, { ...p, t: 20 }]).length, 2);
  assert.equal(distance([p, { ...q, accuracy: 100 }]), null);
});
test("a range warning always produces neutral timeline bars", () => {
  const normal = { predicted_class: "Normal", in_training_range: true };
  const aggressive = { ...normal, predicted_class: "Aggressive" };
  assert.notEqual(tint(normal), tint(aggressive));
  assert.equal(
    tint({ ...normal, in_training_range: false }),
    tint({ ...aggressive, in_training_range: false }),
  );
});

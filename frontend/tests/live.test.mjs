import assert from "node:assert/strict";
import test from "node:test";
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

// Browser API fixtures only. No network or real device data is used here.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.window = Object.assign(new EventTarget(), { setInterval });
globalThis.document = new EventTarget();
globalThis.isSecureContext = true;
let watches = 0;
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: {
    geolocation: {
      watchPosition() {
        watches++;
        return 1;
      },
      clearWatch() {
        watches--;
      },
    },
  },
});
const { collect, support, allowMotion } = await import("../src/live/device.ts");
const { Recorder } = await import("../src/live/recorder.ts");
const now = () => performance.timeOrigin + performance.now();

test("Safari prompts synchronously and denial does not start GPS", async () => {
  let prompted = false;
  window.DeviceMotionEvent = {
    requestPermission() {
      prompted = true;
      return Promise.resolve("denied");
    },
  };
  assert.equal(support(), "");
  let state;
  const recorder = new Recorder((s) => {
    state = s;
  });
  const pending = recorder.start();
  assert.equal(prompted, true);
  await pending;
  assert.equal(state.phase, "idle");
  assert.match(state.message, /denied/);
  assert.equal(watches, 0);
});

test("cancelling a pending iPhone permission prompt prevents late collection", async () => {
  let grant;
  window.DeviceMotionEvent = {
    requestPermission: () =>
      new Promise((resolve) => {
        grant = resolve;
      }),
  };
  const recorder = new Recorder(() => {});
  const pending = recorder.start();
  recorder.finish();
  grant("granted");
  await pending;
  assert.equal(watches, 0);
});

test("WebKit keeps gravity, aligns sensor times, converts degrees and ignores incomplete axes", async () => {
  window.DeviceMotionEvent = { requestPermission: async () => "granted" };
  assert.equal(await allowMotion(), true);
  const device = collect(now() - 100, () => {});
  const send = (accelerationIncludingGravity, rotationRate) =>
    window.dispatchEvent(
      Object.assign(new Event("devicemotion"), {
        accelerationIncludingGravity,
        rotationRate,
        acceleration: { x: 0, y: 0, z: 0 },
      }),
    );
  send(null, { alpha: 1, beta: null, gamma: 0 });
  assert.deepEqual(device.queue.acc, []);
  assert.deepEqual(device.queue.gyro, []);
  send({ x: 0, y: 0, z: -9.81 }, { alpha: 90, beta: -180, gamma: 0 });
  const { acc, gyro } = device.queue;
  assert.equal(acc[0].z, -9.81);
  assert.deepEqual(gyro[0], { t: acc[0].t, x: Math.PI / 2, y: -Math.PI, z: 0 });
  device.stop();
  send({ x: 1, y: 2, z: 3 }, { alpha: 1, beta: 2, gamma: 3 });
  assert.equal(acc.length, 1);
  assert.equal(gyro.length, 1);
  assert.equal(watches, 0);
});

test("Android uses native sensors without a second permission prompt or unit conversion", async () => {
  const sensors = [];
  window.DeviceMotionEvent = { requestPermission: async () => "denied" };
  window.Accelerometer = window.Gyroscope = class extends EventTarget {
    start() {
      sensors.push(this);
    }
    stop() {
      this.stopped = true;
    }
  };
  assert.equal(await allowMotion(), true);
  const device = collect(now() - 100, () => {});
  assert.equal(sensors.length, 2);
  Object.assign(sensors[1], { x: 1, y: 2, z: 3, timestamp: performance.now() });
  sensors[1].dispatchEvent(new Event("reading"));
  assert.equal(device.queue.gyro[0].y, 2);
  device.stop();
  assert.ok(sensors.every((s) => s.stopped));
  assert.equal(watches, 0);
});

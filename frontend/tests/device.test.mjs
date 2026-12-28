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

test("app switches preserve one trip, save queued readings and renew the wake lock", async (t) => {
  const locks = [], urls = [];
  let state, tick, late;
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  globalThis.location = { hostname: "localhost" };
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true, value: { getItem: () => "fixture" },
  });
  t.mock.method(window, "setInterval", (fn) => { tick = fn; return 0; });
  t.mock.method(globalThis, "fetch", async (url, options) => {
    urls.push(url);
    const { seq = 0, elapsed = 0 } = JSON.parse(options.body);
    return Response.json({ id: "one", seq, elapsed, gps: [] });
  });
  navigator.wakeLock = {
    async request() {
      const lock = Object.assign(new EventTarget(), {
        async release() {
          this.released = true;
          this.dispatchEvent(new Event("release"));
        },
      });
      locks.push(lock);
      if (locks.length === 3) throw new Error("Power saving");
      if (locks.length === 4) await new Promise((resolve) => { late = resolve; });
      return lock;
    },
  };
  window.Accelerometer = window.Gyroscope = class extends EventTarget {
    start() {}
    stop() {}
  };
  const recorder = new Recorder((s) => { state = s; });
  t.after(() => {
    recorder.dispose();
    delete navigator.wakeLock;
    delete globalThis.location;
    delete globalThis.localStorage;
  });
  await recorder.start();
  recorder.started -= 1000;
  const q = recorder.device.queue;
  for (let i = 0; i < 12; i++) {
    q.acc.push({ t: i / 20 });
    q.gyro.push({ t: i / 20 });
  }
  q.gps.push({ t: 0.5 });
  tick();
  await settle();
  assert.equal(state.awake, true);
  q.acc.push({ t: 0.9 });
  const visible = (show) => {
    document.hidden = !show;
    document.dispatchEvent(new Event("visibilitychange"));
    window.dispatchEvent(new Event(show ? "pageshow" : "pagehide"));
  };
  visible(false);
  await settle();
  assert.equal(locks[0].released, true);
  assert.equal(state.drive.seq, 2);
  assert.equal(watches, 1);
  recorder.started -= 15000;
  visible(true);
  await settle();
  assert.equal(state.resumed, true);
  assert.equal(state.awake, true);
  assert.equal(state.status[0], "Interrupted");
  assert.equal(state.drive.seq, 2);
  q.acc.push({ t: 16 });
  tick();
  await settle();
  assert.equal(state.status[0], "Receiving");
  assert.equal(state.drive.seq, 3);
  visible(false);
  visible(true);
  await settle();
  assert.equal(state.awake, false);
  assert.equal(state.phase, "recording");
  assert.ok(!urls.some((url) => url.endsWith("/end")));
  window.dispatchEvent(new Event("pagehide"));
  window.dispatchEvent(new Event("pageshow"));
  recorder.finish();
  late();
  await settle();
  assert.equal(locks[3].released, true);
  assert.equal(watches, 0);
  assert.equal(state.phase, "idle");
  assert.equal(urls.filter((url) => url.endsWith("/trips")).length, 1);
  assert.equal(urls.filter((url) => url.endsWith("/one/end")).length, 1);
});

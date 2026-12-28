import { motionClock } from "./clock.ts";
export type Axis = { t: number; x: number; y: number; z: number };
export type Fix = { t: number; lat: number; lon: number; accuracy: number };
export type Batch = { acc: Axis[]; gyro: Axis[]; gps: Fix[] };
export function empty(): Batch {
  return { acc: [], gyro: [], gps: [] };
}
type Sensor = EventTarget & {
  x: number | null;
  y: number | null;
  z: number | null;
  timestamp: number | null;
  start(): void;
  stop(): void;
};
type SensorClass = new (options: {
  frequency: number;
  referenceFrame: "device";
}) => Sensor;
const hardware = window as Window & {
  Accelerometer?: SensorClass;
  Gyroscope?: SensorClass;
  DeviceMotionEvent?: { requestPermission?: () => Promise<string> };
};
export const usesMotionEvents = () =>
  !(hardware.Accelerometer && hardware.Gyroscope);

// Safari must see requestPermission directly in the Start Drive click handler.
export async function allowMotion() {
  const motion = hardware.DeviceMotionEvent;
  if (!usesMotionEvents() || !motion?.requestPermission) return true;
  return (await motion.requestPermission()) === "granted";
}

export function support() {
  if (!isSecureContext)
    return "Open SmartDrive over HTTPS to use motion and location.";
  if (!navigator.geolocation) return "Location is unavailable in this browser.";
  if (usesMotionEvents() && !hardware.DeviceMotionEvent)
    return "Motion sensors are unavailable here. Open the link in Safari on iPhone or Chrome on Android.";
  return "";
}
export function collect(start: number, onStatus: (s: string[]) => void) {
  const motionTime = motionClock(start, performance.timeOrigin);
  const queue = empty(),
    sensors: Sensor[] = [];
  const status = ["Waiting", "Waiting", "Waiting"];
  let watch: number | undefined,
    stopped = false;
  const update = (i: number, value: string) => {
    if (!stopped && status[i] !== value) {
      status[i] = value;
      onStatus([...status]);
    }
  };
  function receive(
    i: number,
    t: number,
    x: number | null,
    y: number | null,
    z: number | null,
    scale = 1,
  ) {
    if (
      stopped ||
      x === null ||
      y === null ||
      z === null ||
      ![t, x, y, z].every(Number.isFinite)
    )
      return;
    const list = i === 0 ? queue.acc : queue.gyro;
    if (list.length && list[list.length - 1].t >= t) return;
    list.push({ t, x: x * scale, y: y * scale, z: z * scale });
    update(i, "Receiving");
  }
  function onMotion(event: DeviceMotionEvent) {
    if (stopped || !Number.isFinite(event.timeStamp)) return;
    const t = motionTime(
      event.timeStamp,
      performance.timeOrigin + performance.now(),
    );
    if (t === null) return;
    const a = event.accelerationIncludingGravity;
    const r = event.rotationRate;
    if (a) receive(0, t, a.x, a.y, a.z);
    // WebKit's DeviceMotionClientIOS supplies X/Y/Z as alpha/beta/gamma in °/s.
    if (r) receive(1, t, r.alpha, r.beta, r.gamma, Math.PI / 180);
  }
  const stop = () => {
    stopped = true;
    window.removeEventListener("devicemotion", onMotion);
    sensors.forEach((s) => s.stop());
    if (watch !== undefined) navigator.geolocation.clearWatch(watch);
  };
  try {
    if (usesMotionEvents()) {
      window.addEventListener("devicemotion", onMotion);
    } else {
      for (const [i, Class] of [
        hardware.Accelerometer!,
        hardware.Gyroscope!,
      ].entries()) {
        const sensor = new Class({ frequency: 20, referenceFrame: "device" });
        sensors.push(sensor);
        sensor.addEventListener("error", () =>
          update(i, "Blocked or unavailable"),
        );
        sensor.addEventListener("reading", () => {
          const { x, y, z, timestamp } = sensor;
          if (stopped || timestamp === null || !Number.isFinite(timestamp))
            return;
          const t = motionTime(
            timestamp,
            performance.timeOrigin + performance.now(),
          );
          if (t === null) return;
          receive(i, t, x, y, z);
        });
        sensor.start();
      }
    }
    watch = navigator.geolocation.watchPosition(
      ({ coords, timestamp }) => {
        const t = (timestamp - start) / 1000;
        if (
          stopped ||
          !Number.isFinite(t) ||
          t < 0 ||
          t > 3660 ||
          timestamp > performance.timeOrigin + performance.now() + 1000 ||
          !Number.isFinite(coords.accuracy)
        )
          return;
        queue.gps.push({
          t,
          lat: coords.latitude,
          lon: coords.longitude,
          accuracy: coords.accuracy,
        });
        update(2, "Receiving");
      },
      (e) =>
        update(2, e.code === 1 ? "Permission denied" : "Location unavailable"),
      { enableHighAccuracy: true, maximumAge: 0, timeout: 15000 },
    );
  } catch (e) {
    stop();
    throw e;
  }
  return { queue, stop };
}

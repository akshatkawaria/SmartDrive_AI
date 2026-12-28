import { motionClock } from "./clock";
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
};
export function support() {
  if (!isSecureContext)
    return "Use HTTPS or Android USB forwarding to localhost.";
  if (!navigator.geolocation) return "Location is unavailable in this browser.";
  if (!hardware.Accelerometer || !hardware.Gyroscope)
    return "Use Android Chrome with an accelerometer and gyroscope. This browser cannot access both.";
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
  const stop = () => {
    stopped = true;
    sensors.forEach((s) => s.stop());
    if (watch !== undefined) navigator.geolocation.clearWatch(watch);
  };
  try {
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
        if (
          stopped ||
          x === null ||
          y === null ||
          z === null ||
          timestamp === null ||
          ![x, y, z, timestamp].every(Number.isFinite)
        )
          return;
        const t = motionTime(timestamp, performance.timeOrigin + performance.now());
        if (t === null) return;
        const list = i === 0 ? queue.acc : queue.gyro;
        if (list.length && list[list.length - 1].t >= t) return;
        list.push({ t, x, y, z });
        update(i, "Receiving");
      });
      sensor.start();
    }
    watch = navigator.geolocation.watchPosition(
      ({ coords, timestamp }) => {
        const t = (timestamp - start) / 1000;
        if (stopped || !Number.isFinite(t) || t < 0 || t > 3660 ||
            timestamp > performance.timeOrigin + performance.now() + 1000 ||
            !Number.isFinite(coords.accuracy)) return;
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

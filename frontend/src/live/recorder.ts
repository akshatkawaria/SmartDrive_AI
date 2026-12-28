import {
  allowMotion,
  collect,
  empty,
  type Batch,
  type Axis,
  type Fix,
} from "./device.ts";
import { request, type Drive } from "./model.ts";
export type Phase = "checking" | "recording" | "saving" | "retry" | "idle";
export type Snapshot = {
  awake: boolean;
  resumed: boolean;
  elapsed: number;
  status: string[];
  raw: Batch;
  phase: Phase;
  drive?: Drive;
  message: string;
  points: Fix[];
};
export const initial = (): Snapshot => ({
  awake: false,
  resumed: false,
  elapsed: 0,
  status: ["Not checked", "Not checked", "Not checked"],
  raw: empty(),
  phase: "idle",
  message: "",
  points: [],
});
export const failure = (e: unknown) =>
  e instanceof Error ? e.message : "Check the connection.";
const now = () => performance.timeOrigin + performance.now();
function recent(old: Axis[], list: Axis[]) {
  return list.length ? [...old, ...list.slice(-100)].slice(-100) : old;
}
export class Recorder {
  private started = Math.round(now());
  private state = initial();
  private device?: ReturnType<typeof collect>;
  private timer = 0;
  private sending = false;
  private accepting = false;
  private pending?: Batch & { seq: number; elapsed: number };
  private lastSent = 0;
  private last = [-1, -1, -1];
  private screen?: WakeLockSentinel;
  private requesting = false;
  private retryWakeAt = 0;
  private away = false;
  private closed = false;

  private publish: (s: Snapshot) => void;
  constructor(publish: (s: Snapshot) => void) {
    this.publish = publish;
  }
  private emit() {
    if (!this.closed)
      this.publish({ ...this.state, status: [...this.state.status] });
  }
  async start() {
    const s = this.state;
    s.phase = "checking";
    s.status = ["Waiting", "Waiting", "Waiting"];
    this.emit();
    document.addEventListener("visibilitychange", this.visibility);
    window.addEventListener("pagehide", this.hide);
    window.addEventListener("pageshow", this.show);
    try {
      const granted = await allowMotion();
      if (this.closed || s.phase !== "checking") return;
      if (!granted) {
        s.status = ["Permission denied", "Permission denied", "Not checked"];
        return this.abort(
          "Motion access denied. Allow Motion & Orientation for this site and tap Start Drive again.",
        );
      }
      this.started = Math.round(now());
      this.device = collect(this.started, (status) => {
        s.status = status;
      });
      this.timer = window.setInterval(() => this.tick(), 500);
      this.emit();
    } catch (e) {
      if (this.closed || s.phase !== "checking") return;
      this.abort("Cannot start sensors. " + failure(e));
    }
  }
  private visibility = () => {
    if (document.hidden) this.hide();
    else this.show();
  };
  private hide = () => {
    if (this.away) return;
    this.away = true;
    this.releaseScreen();
    // Keep subscriptions and the original sample clock across app switches.
    if (this.state.phase === "recording") {
      this.tick();
      void this.flush();
    }
  };
  private show = () => {
    if (document.hidden || !this.away) return;
    this.away = false;
    if (this.state.phase !== "recording") return;
    this.state.resumed = true;
    this.retryWakeAt = 0;
    this.tick();
  };
  private releaseScreen() {
    const lock = this.screen;
    this.screen = undefined;
    this.state.awake = false;
    void lock?.release().catch(() => {});
  }
  private canWake() {
    return !this.closed && !this.away && !document.hidden &&
      this.state.phase === "recording";
  }
  private async keepAwake() {
    if (!this.canWake() || !navigator.wakeLock || this.screen ||
        this.requesting || now() < this.retryWakeAt) return;
    this.requesting = true;
    try {
      const lock = await navigator.wakeLock.request("screen");
      if (!this.canWake() || lock.released) {
        this.retryWakeAt = now() + 30000;
        await lock.release();
        return;
      }
      this.screen = lock;
      this.state.awake = true;
      lock.addEventListener("release", () => {
        if (this.screen !== lock) return;
        this.screen = undefined;
        this.state.awake = false;
        this.retryWakeAt = now() + 30000;
        this.emit();
      }, { once: true });
      this.emit();
    } catch {
      // Low power mode or browser policy can deny a screen lock.
      this.retryWakeAt = now() + 30000;
    } finally {
      this.requesting = false;
    }
  }
  private halt() {
    clearInterval(this.timer);
    this.device?.stop();
    this.releaseScreen();
    document.removeEventListener("visibilitychange", this.visibility);
    window.removeEventListener("pagehide", this.hide);
    window.removeEventListener("pageshow", this.show);
  }
  dispose() {
    this.closed = true;
    this.halt();
  }
  private abort(message: string) {
    this.halt();
    this.state.phase = "idle";
    this.state.message = message;
    this.emit();
  }
  private tick() {
    const s = this.state,
      q = this.device!.queue;
    s.elapsed = (now() - this.started) / 1000;
    const added = [q.acc, q.gyro, q.gps].map((a, i) =>
      a.filter((v) => v.t > this.last[i]),
    );
    added.forEach((a, i) => {
      if (a.length) this.last[i] = a[a.length - 1].t;
    });
    s.raw = {
      acc: recent(s.raw.acc, added[0] as Axis[]),
      gyro: recent(s.raw.gyro, added[1] as Axis[]),
      gps: [],
    };

    if (added[2].length) s.points = [...s.points, ...(added[2] as Fix[])];
    if (s.phase === "checking") {
      if (this.accepting) {
        this.emit();
        return;
      }
      const bad = s.status.findIndex(
        (x) => x.includes("Blocked") || x.includes("denied"),
      );
      if (bad >= 0)
        return this.abort(
          ["Accelerometer", "Gyroscope", "GPS"][bad] +
            " unavailable. Check site permissions.",
        );
      const ready = [q.acc, q.gyro].every(
        (a) =>
          a.length >= 12 && (a.length - 1) / (a[a.length - 1].t - a[0].t) >= 8,
      );
      if (
        !ready ||
        !s.points.length ||
        this.last.some((t) => s.elapsed - t > 5)
      ) {
        if (s.elapsed > 25) {
          if (!ready) {
            const missing = !q.acc.length
              ? "acceleration including gravity"
              : !q.gyro.length
                ? "rotation rate"
                : "motion readings at about 10 Hz";
            return this.abort(
              "Missing " +
                missing +
                ". Allow motion access and open the link directly in Safari on iPhone or Chrome on Android.",
            );
          }
          return this.abort(
            "Waiting for fresh GPS and motion readings timed out. Check location access and try outdoors.",
          );
        }
        this.emit();
        return;
      }
      if (!this.accepting) {
        this.accepting = true;
        request<Drive>("", { started_ms: this.started })
          .then((d) => {
            if (this.closed || s.phase !== "checking") {
              void request("/" + d.id, undefined, "DELETE").catch(() => {});
              return;
            }
            s.drive = d;
            s.phase = "recording";
            s.elapsed = (now() - this.started) / 1000;
            this.emit();
            void this.keepAwake();
            void this.flush();
          })
          .catch((e) => this.abort(failure(e)));
      }
    } else {
      s.status = this.last.map((v, i) =>
        s.elapsed - v > (i === 2 ? 10 : 2) ? "Interrupted" : "Receiving",
      );
      if (s.elapsed >= 3600)
        return this.finish("One-hour recording limit reached.");
      void this.keepAwake();
      if (s.elapsed - this.lastSent >= 2) void this.flush();
    }
    this.emit();
  }
  finish(message = "") {
    const s = this.state;
    if (s.phase === "checking")
      return this.abort(message || "Check cancelled.");
    if (!s.drive || s.phase === "saving") return;
    if (s.phase === "recording") {
      this.halt();
      s.elapsed = Math.min(3660, (now() - this.started) / 1000);
      s.status = ["Stopped", "Stopped", "Stopped"];
    }
    s.phase = "saving";
    s.message = message;
    this.emit();
    void this.flush();
  }
  private async flush() {
    const s = this.state,
      q = this.device!.queue;
    if (this.sending || !s.drive) return;
    this.sending = true;
    const url = "/" + s.drive.id;
    try {
      while (!this.closed) {
        if (!this.pending && (q.acc.length || q.gyro.length || q.gps.length)) {
          const chunk = {
            acc: q.acc.splice(0, 1000),
            gyro: q.gyro.splice(0, 1000),
            gps: q.gps.splice(0, 100),
          };
          const more = q.acc.length || q.gyro.length || q.gps.length;
          const elapsed = more
            ? Math.max(
                s.drive!.elapsed,
                ...[...chunk.acc, ...chunk.gyro, ...chunk.gps].map((v) => v.t),
              )
            : s.elapsed;
          this.pending = {
            ...chunk,
            seq: s.drive!.seq + 1,
            elapsed: Math.max(
              elapsed,
              ...[...chunk.acc, ...chunk.gyro, ...chunk.gps].map((v) => v.t),
            ),
          };
        }
        if (this.pending) {
          const reply: Partial<Drive> = await request<Partial<Drive>>(
            url + "/batches",
            this.pending,
          );
          this.lastSent = this.pending.elapsed;
          this.pending = undefined;
          s.drive = { ...s.drive!, ...reply };
          if (s.phase === "recording") {
            s.message = "";
            break;
          }
          continue;
        }
        if (s.phase === "saving") {
          const result = await request<Drive>(url + "/end", {
            elapsed: Math.max(s.elapsed, s.drive!.elapsed),
          });
          s.drive = result;
          s.points = result.gps;
          s.phase = "idle";
        }
        break;
      }
    } catch (e) {
      s.message = "Not yet saved. " + failure(e);
      if (s.phase === "saving") s.phase = "retry";
    } finally {
      this.sending = false;
      this.emit();
    }
  }
}

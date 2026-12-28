import { useEffect, useRef, useState } from "react";
import { clock } from "../Replay";
import { support, usesMotionEvents, type Axis } from "./device";
import { initial, Recorder, failure } from "./recorder";
import { request, type Drive, type Entry } from "./model";
import Timeline from "./Timeline";
import "./live.css";

function Wave({
  name,
  data,
  unit,
}: {
  name: string;
  data: Axis[];
  unit: string;
}) {
  const keys = ["x", "y", "z"] as const;
  const last = data[data.length - 1];
  if (!last) return <span>Waiting for {name}</span>;
  const peak = Math.max(
    0.001,
    ...data.flatMap((p) => keys.map((k) => Math.abs(p[k]))),
  );
  return (
    <article>
      <h3>
        {name} · {unit}
      </h3>
      <div className="flex flex-wrap gap-3 measured">
        {keys.map((k, i) => (
          <span key={k} style={{ color: ["#81baff", "#7cd6b4", "#f7b76a"][i] }}>
            {k.toUpperCase()} {last[k].toFixed(2)}
          </span>
        ))}
      </div>
      <svg viewBox="0 0 320 84" aria-label={name + " recent readings"}>
        {keys.map((k, i) => (
          <polyline
            key={k}
            points={data
              .map((p) => [320 - (last.t - p.t) * 64, 42 - (p[k] / peak) * 38])
              .join(" ")}
            fill="none"
            stroke={["#81baff", "#7cd6b4", "#f7b76a"][i]}
            strokeWidth="1.5"
          />
        ))}
      </svg>
    </article>
  );
}
export default function LiveDrive({ lock }: { lock: (busy: boolean) => void }) {
  const [s, update] = useState(initial);
  const [history, list] = useState<Entry[]>([]);
  const [error, warn] = useState("");
  const [busy, wait] = useState(false);
  const recorder = useRef<Recorder>();
  const active = s.phase !== "idle";
  const d = s.drive;
  const unavailable = support();
  const [permissions, describe] = useState([
    "Not checked",
    "Not checked",
    "Not checked",
  ]);
  useEffect(() => {
    if (!navigator.permissions) return;
    Promise.all(
      ["accelerometer", "gyroscope", "geolocation"].map(async (name) => {
        if (usesMotionEvents() && name !== "geolocation") return "Check on start";
        try {
          return (
            await navigator.permissions.query({ name: name as PermissionName })
          ).state;
        } catch {
          return "Check on start";
        }
      }),
    ).then(describe);
  }, [active]);
  useEffect(() => () => recorder.current?.dispose(), []);
  useEffect(() => {
    lock(active);
    if (!active)
      request<Entry[]>()
        .then(list)
        .catch((e) => warn(failure(e)));
    else {
      const protect = (e: BeforeUnloadEvent) => {
        e.preventDefault();
        e.returnValue = "";
      };
      window.addEventListener("beforeunload", protect);
      return () => window.removeEventListener("beforeunload", protect);
    }
  }, [active, lock]);
  function start() {
    warn("");
    recorder.current = new Recorder(update);
    recorder.current.start();
  }
  async function open(item: Entry) {
    wait(true);
    warn("");
    try {
      const result = await request<Drive>("/" + item.id);
      if (
        !result.ended_ms &&
        !confirm("Finish this interrupted drive using only its saved readings?")
      )
        return;
      const drive = result.ended_ms
        ? result
        : await request<Drive>("/" + item.id + "/end", {
            elapsed: result.elapsed,
          });
      update({
        ...initial(),
        drive,
        elapsed: drive.elapsed,
        points: drive.gps,
      });
      list(await request<Entry[]>());
      window.scrollTo(0, 0);
    } catch (e) {
      warn(failure(e));
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <div className="section-head">
        <h1>Live Drive</h1>
        {active && (
          <button
            className="primary"
            disabled={s.phase === "saving"}
            onClick={() => recorder.current?.finish()}
          >
            {s.phase === "checking"
              ? "Cancel"
              : s.phase === "retry"
                ? "Retry save"
                : s.phase === "saving"
                  ? "Saving…"
                  : "End Drive"}
          </button>
        )}
        {d?.ended_ms && (
          <button className="secondary" onClick={() => update(initial())}>
            Back to drives
          </button>
        )}
      </div>
      <p className="lead">
        {active
          ? s.phase === "checking"
            ? "Checking phone sensors and GPS…"
            : s.phase === "recording"
              ? s.awake
                ? "Recording · Keeping screen awake"
                : "Recording · Keep screen on"
              : "Collection stopped"
          : d?.ended_ms
            ? "Saved report · " + new Date(d.started_ms).toLocaleString()
            : "Record a drive with your phone and review each minute."}{" "}
        {(active || d) && <b className="measured">{clock(s.elapsed)}</b>}
      </p>
      {s.phase === "recording" && s.resumed && (
        <p role="status">Same drive. Your phone may have paused sensors while away.</p>
      )}
      {(s.message || error) && (
        <div role="alert" className="warning">
          {s.message || error}
        </div>
      )}
      {!d && !active && (
        <section className="actionPanel">
          <div>
            <h2>Before you start</h2>
            <p>
              Park first. Secure the phone in a fixed mount. Keep the screen on
              and this tab visible. Let a passenger use the controls.
            </p>
            <p>
              Allow motion and location. The first prediction needs 60
              continuous seconds, then updates every 30 seconds.
            </p>
            {!unavailable && usesMotionEvents() && (
              <p>On iPhone, open in Safari and tap Allow for Motion &amp; Orientation and location.</p>
            )}
            <small>
              Readings and GPS are saved on this server. OpenStreetMap receives
              tile requests for the area shown.
            </small>
            {unavailable && <div className="warning">{unavailable}</div>}
          </div>
          <button
            className="primary"
            disabled={!!unavailable || busy}
            onClick={start}
          >
            Start Drive
          </button>
        </section>
      )}
      {!d?.ended_ms && (
        <div className="drive-status">
          {["Accelerometer", "Gyroscope", "GPS"].map((label, i) => (
            <span className="chip" key={label}>
              {label} ·{" "}
              {s.status[i] === "Not checked" ? permissions[i] : s.status[i]}
            </span>
          ))}
          <span className="chip">Collection · {s.phase}</span>
        </div>
      )}
      {d && (
        <Timeline
          key={d.id + (d.ended_ms ? "done" : "live")}
          drive={d}
          elapsed={s.elapsed}
          points={s.points}
          interrupted={s.status.slice(0, 2).includes("Interrupted")}
        />
      )}
      {active && (
        <div className="drive-grid mt-4">
          <Wave name="Acceleration" unit="m/s²" data={s.raw.acc} />
          <Wave name="Rotation" unit="rad/s" data={s.raw.gyro} />
        </div>
      )}
      {!active && !d && (
        <>
          <h2 className="section-title">Saved drives</h2>
          <small>This browser · 30-day retention · One hour per drive</small>
          {!history.length && <p>No saved drives yet.</p>}
          {history.map((item) => (
            <div key={item.id} className="latest">
              <button
                disabled={busy}
                className="text-btn"
                onClick={() => open(item)}
              >
                {new Date(item.started_ms).toLocaleString()} ·{" "}
                {clock(item.elapsed)} ·{" "}
                {item.ended_ms
                  ? item.summary?.overall_prediction || "No verdict"
                  : "Interrupted · Finish report"}
              </button>
              <button
                className="secondary"
                disabled={busy}
                onClick={async () => {
                  if (
                    confirm(
                      "Delete this drive, including its sensor readings and GPS history?",
                    )
                  )
                    try {
                      await request("/" + item.id, undefined, "DELETE");
                      list(history.filter((x) => x.id !== item.id));
                    } catch (e) {
                      warn(failure(e));
                    }
                }}
              >
                Delete
              </button>
            </div>
          ))}
        </>
      )}
    </>
  );
}

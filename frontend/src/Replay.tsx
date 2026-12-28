import SensorLab from "./SensorLab";
import { WindowView } from "./WindowView";
import { useEffect, useState } from "react";
import { Pause, Play } from "lucide-react";
import type { Trip } from "./types";
export function clock(t: number) {
  return Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
}
function Route({ route, time }: { route: Trip["route"]; time: number }) {
  if (!route || route.length < 2) return null;
  const lat = route.map((p) => p.lat),
    lon = route.map((p) => p.lon),
    south = Math.min(...lat),
    west = Math.min(...lon);
  const cos = Math.cos((south * Math.PI) / 180),
    dx = (Math.max(...lon) - west) * cos,
    dy = Math.max(...lat) - south,
    scale = Math.min(580 / (dx || 1e-8), 175 / (dy || 1e-8));
  const points = route.map((p, j) => {
    const x = 300 + ((p.lon - west) * cos - dx / 2) * scale;
    const y = 100 + (dy / 2 - p.lat + south) * scale;
    const start = j === 0 || p.t - route[j - 1].t > 2;
    return { start, x, y, t: p.t };
  });
  return <Trace data={points} route={route} time={time} />;
}
function Trace({
  data,
  route,
  time,
}: {
  data: NonNullable<Trip["diagram"]>;
  route?: Trip["route"];
  time: number;
}) {
  const points = data.map(({ start, x, y }) => `${start ? "M" : "L"}${x} ${y}`);
  const i = data.filter((p) => p.t <= time).length - 1;
  const current =
    i >= 0 &&
    (time - data[i].t < 2 || (!route && data[i + 1] && !data[i + 1].start));
  return (
    <figure>
      <svg
        className="mx-auto w-full max-w-xl"
        viewBox="0 0 600 200"
        aria-label="GPS route, north up"
      >
        <path
          fill="none"
          stroke="#597285"
          strokeWidth="3"
          d={points.join(" ")}
        />
        <path
          fill="none"
          stroke="#b1d5f3"
          strokeWidth="3"
          d={points.slice(0, i + 1).join(" ")}
        />
        {current && (
          <circle
            cx={data[i].x}
            cy={data[i].y}
            r="6"
            fill="white"
            stroke="#3371aa"
            strokeWidth="3"
          />
        )}
      </svg>
      <figcaption>
        {route ? "GPS · display only" : "Simplified GPS route · display only"}
        {current
          ? route
            ? " · " + Math.round(route[i].speed_kmh) + " km/h"
            : ""
          : i < 0
            ? " · First fix at " + clock(Math.ceil(data[0].t))
            : " · No current fix"}
      </figcaption>
    </figure>
  );
}
export default function Replay({ trip }: { trip: Trip }) {
  const [time, set] = useState(0),
    [playing, play] = useState(false);
  const end = Math.max(
    trip.summary.trip_duration_s,
    trip.intervals[trip.intervals.length - 1].end,
  );
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => set((t) => Math.min(end, t + 0.5)), 50);
    return () => clearInterval(id);
  }, [playing, end]);
  useEffect(() => {
    if (time >= end) play(false);
  }, [time, end]);
  function seek(t: number) {
    play(false);
    set(t);
  }
  const current = trip.intervals.find((s) => time >= s.start && time < s.end);
  const episodes = trip.intervals.filter((s) => s.aggressive);
  return (
    <section className="info-section">
      <div className="section-head">
        <h2>Trip replay</h2>
        <span className="key">
          <i /> Normal <i /> Aggressive
        </span>
      </div>
      {trip.diagram?.length ? (
        <Trace data={trip.diagram} time={time} />
      ) : trip.route && trip.route.length > 1 ? (
        <Route route={trip.route} time={time} />
      ) : (
        <small>Time replay · No GPS route available</small>
      )}
      <div className="timeline">
        {trip.intervals.map((s) => (
          <div
            key={s.start}
            className={"segment " + (s.aggressive ? "aggressive-seg" : "")}
            style={{
              left: (s.start / end) * 100 + "%",
              width: ((s.end - s.start) / end) * 100 + "%",
            }}
          />
        ))}
        <strong style={{ left: (time / end) * 100 + "%" }} />
      </div>
      <input
        className="w-full accent-blue-300"
        aria-label="Replay position"
        type="range"
        min={0}
        max={end}
        step=".1"
        value={time}
        onChange={(e) => {
          play(false);
          set(+e.target.value);
        }}
      />
      <div className="flex flex-wrap items-center gap-4 text-sm my-3">
        <button
          className="secondary"
          onClick={() => {
            if (time >= end) set(0);
            play(!playing);
          }}
        >
          {playing ? <Pause size={14} /> : <Play size={14} />}
          {playing ? "Pause" : "Play"} · 10×
        </button>
        <span className="tabular-nums">
          {clock(time)} / {clock(end)} · {Math.floor((time / end) * 100)}%
        </span>
        <b
          className={
            current ? (current.aggressive ? "aggressive" : "normal") : ""
          }
        >
          {time >= end
            ? "Finished"
            : current
              ? current.aggressive
                ? "Aggressive"
                : "Normal"
              : "No coverage"}
        </b>
      </div>
      <WindowView trip={trip} time={time} />
      {trip.signals.length > 0 && (
        <SensorLab trip={trip} time={time} end={end} />
      )}
      {trip.provenance.saved_replay ? (
        <small>
          {trip.diagram
            ? "The marker follows sampled positions. GPS does not affect the predictions."
            : trip.route?.length
              ? "GPS from this device. The route does not affect the saved predictions."
              : "For route replay, add your GPS file under Analyse Trip → UAH-DriveSet."}
        </small>
      ) : (
        <details>
          <summary>Marked moments</summary>
          <p>
            Motion markers show sensor changes, not confirmed driving events.
          </p>
          <div className="max-h-48 overflow-auto">
            {episodes.map((s) => (
              <button
                className="block aggressive"
                key={s.start}
                onClick={() => seek(s.start)}
              >
                {clock(s.start)} – {clock(s.end)} · Aggressive
              </button>
            ))}
            {trip.events.map((e, i) => (
              <button
                className="block text-sm py-1"
                key={i}
                onClick={() => seek(e.t)}
              >
                {clock(e.t)} ·{" "}
                {e.kind === "Turn" ? "Rotation above threshold" : e.kind}
              </button>
            ))}
          </div>
        </details>
      )}
      <details>
        <summary>All prediction windows</summary>
        <div className="max-h-52 overflow-auto text-sm">
          {trip.windows.map((w) => (
            <button
              className="block py-1"
              key={w.t_start}
              onClick={() => seek(w.t_start)}
            >
              {clock(w.t_start)} – {clock(w.t_end)} · {w.predicted_class} ·{" "}
              {(100 * w.prob_aggressive).toFixed(1)}% aggressive{" "}
              {w.in_training_range ? "" : " · Outside training range"}
            </button>
          ))}
        </div>
      </details>
    </section>
  );
}

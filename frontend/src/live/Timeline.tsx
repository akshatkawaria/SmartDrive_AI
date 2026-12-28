import { useState, useCallback, useEffect, useRef } from "react";
import { clock } from "../Replay";
import {
  contains,
  distance,
  percent,
  stamp,
  tint,
  type Drive,
  type Prediction,
} from "./model";
import type { Fix } from "./device";
import DriveMap from "./DriveMap";
import SensorLab from "../SensorLab";

function label(w: Prediction) {
  return clock(w.t_start) + "–" + clock(w.t_end);
}
function verdict(w: Prediction) {
  return w.predicted_class + " · " + percent(w.prob_aggressive) + " aggressive";
}
export default function Timeline({
  drive: d,
  points,
  elapsed,
  interrupted,
}: {
  drive: Drive;
  points: Fix[];
  elapsed: number;
  interrupted: boolean;
}) {
  const done = !!d.ended_ms;
  const [original, showOriginal] = useState(false);
  const [index, select] = useState<number>();
  const [picked, pick] = useState<number>();
  const windows = done && !original ? d.windows : d.live;
  const last = windows[windows.length - 1];
  const track = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!done && index === undefined && track.current)
      track.current.scrollLeft = track.current.scrollWidth;
  }, [windows.length, done, index]);
  const selected = index === undefined ? undefined : windows[index];
  const choose = (i?: number) => {
    pick(undefined);
    select(i);
  };
  const mapPick = useCallback((t: number) => {
    pick(t);
    select(undefined);
  }, []);
  const at =
    picked === undefined ? [] : windows.filter((w) => contains(w, picked));
  const km = distance(points);
  const fix = points[points.length - 1];
  const reportTime = d.ended_ms
    ? stamp(d.started_ms) + " – " + stamp(d.ended_ms)
    : null;
  const stale = last && elapsed - last.t_end > 35;
  const status =
    interrupted || d.error
      ? "SENSOR ERROR"
      : !last || stale
        ? "COLLECTING DATA"
        : !last.in_training_range
          ? "LOW CONFIDENCE"
          : last.predicted_class.toUpperCase();
  const s = d.summary;
  const heading = done
    ? s
      ? s.overall_prediction + " driving"
      : "No verdict"
    : status;
  return (
    <>
      <div className="drive-grid">
        <section className="info-section">
          <h2>GPS route</h2>
          {reportTime && <small>{reportTime}</small>}
          <DriveMap
            recording={!done}
            points={points}
            selected={selected}
            onPick={mapPick}
          />
          <p>
            {km === null
              ? "Distance unavailable"
              : km.toFixed(2) + " km · recorded distance"}
            {fix ? " · Last fix ±" + Math.round(fix.accuracy) + " m" : ""}
          </p>
          {(!fix || elapsed - fix.t > 10) && (
            <small>No recent GPS fix. Distance may be incomplete.</small>
          )}
          {picked !== undefined && (
            <div>
              At {clock(picked)}{" "}
              {at.length
                ? at.map((w) => (
                    <button
                      key={w.t_start}
                      className="text-btn"
                      onClick={() => choose(windows.indexOf(w))}
                    >
                      {label(w)} · {verdict(w)}
                    </button>
                  ))
                : " · No prediction here"}
            </div>
          )}
        </section>
        <section className="info-section">
          <small>
            {done
              ? "Final trip prediction"
              : "Live estimate · Latest complete minute"}
          </small>
          <h2
            style={{
              color: heading.toLowerCase().startsWith("normal")
                ? "var(--green)"
                : heading.toLowerCase().startsWith("aggressive")
                  ? "#ff7068"
                  : "var(--ink)",
            }}
          >
            {heading}
          </h2>
          {done && s ? (
            <>
              <p>
                {s.n_windows} windows · {s.window_counts.Normal} normal ·{" "}
                {s.window_counts.Aggressive} aggressive
              </p>
              <p>
                Time analysed · {clock(s.analysed_duration_s)} of{" "}
                {clock(elapsed)}
              </p>
              <p>
                {percent(1 - s.aggressive_time_share)} normal ·{" "}
                {percent(s.aggressive_time_share)} aggressive
              </p>
              <small>
                Overlapping time counts once. This is not accident probability.
              </small>
            </>
          ) : (
            !done && (
              <>
                {last && (
                  <p>
                    {label(last)} · {verdict(last)}
                    <br />
                    Issued {stamp(last.issued_ms)}
                  </p>
                )}
                <p>
                  {interrupted
                    ? "Waiting for sensors"
                    : "Next check in " +
                      Math.max(0, Math.ceil(d.next_at - elapsed)) +
                      " s"}
                </p>
                {(!last || stale) && (
                  <small>
                    Waiting for a continuous minute of usable readings.
                  </small>
                )}
                {last && !last.in_training_range && (
                  <p className="warning">
                    Outside training range. Treat the model estimate as
                    unreliable.
                  </p>
                )}
              </>
            )
          )}
          {d.error && <p className="warning">{d.error}</p>}
          {d.warnings.map((w) => (
            <p key={w} className="warning">
              {w}
            </p>
          ))}
          <p>Validated on motorway and secondary roads only.</p>
          {d.quality && (
            <small>
              Usable sensor grid · {percent(d.quality.valid_fraction)} ·{" "}
              {d.quality.segments} continuous sections
            </small>
          )}
          <div>
            <small>
              {d.counts[0]} acceleration readings · {d.counts[1]} rotation
              readings · {d.counts[2]} GPS fixes saved
            </small>
          </div>
        </section>
      </div>
      <section className="info-section">
        <div className="section-head">
          <h2>Classification timeline</h2>
          {done && (
            <button
              className="secondary"
              onClick={() => {
                choose();
                showOriginal(!original);
              }}
            >
              {original ? "View final windows" : "View original live estimates"}
            </button>
          )}
        </div>
        <p>
          {done && !original ? "Final" : "Provisional"} · Each bar describes a
          full minute. Overlapping bars do not pinpoint when behaviour changed.
        </p>
        <small>
          Green · Normal　 Red · Aggressive　 Grey · Outside training range　
          Gaps · Unclassified
        </small>
        {!windows.length ? (
          <p>No complete predictions yet.</p>
        ) : (
          <>
            <div ref={track} className="window-scroll">
              <div
                style={{
                  width: Math.max(100, elapsed * 2) + "px",
                  minWidth: "100%",
                  position: "relative",
                  height: 82,
                }}
              >
                {windows.map((w, i) => (
                  <button
                    key={w.t_start}
                    title={label(w) + " " + verdict(w)}
                    aria-pressed={index === i}
                    onClick={() => choose(i)}
                    className="drive-bar"
                    style={{
                      top: (i % 2) * 40 + 2,
                      left: (w.t_start / elapsed) * 100 + "%",
                      width: ((w.t_end - w.t_start) / elapsed) * 100 + "%",
                      background: tint(w),
                    }}
                  >
                    {label(w)}
                  </button>
                ))}
              </div>
            </div>
            {selected && (
              <div className="actionPanel">
                <div>
                  <b>
                    {label(selected)} · {verdict(selected)}
                  </b>
                  <p>
                    {stamp(d.started_ms + 1000 * selected.t_start)} –{" "}
                    {stamp(d.started_ms + 1000 * selected.t_end)} ·{" "}
                    {selected.in_training_range
                      ? "Within training range"
                      : "Outside training range"}{" "}
                    · Issued {stamp(selected.issued_ms)}
                  </p>
                </div>
                <button className="secondary" onClick={() => choose()}>
                  Full route
                </button>
              </div>
            )}
            <details open={!done}>
              <summary>Prediction history · newest first</summary>
              <div className="max-h-52 overflow-auto">
                {windows
                  .map((w, i) => (
                    <button
                      className="drive-event"
                      key={w.t_start}
                      onClick={() => choose(i)}
                    >
                      <span>
                        {stamp(w.issued_ms)} · {label(w)}
                      </span>
                      <span style={{ color: tint(w) }}>
                        {verdict(w)}
                        {!w.in_training_range ? " · Unreliable" : ""}
                      </span>
                    </button>
                  ))
                  .reverse()}
              </div>
            </details>
          </>
        )}
        {d.signals.length > 0 && (
          <SensorLab
            trip={{ signals: d.signals, provenance: { axes: "phone" } }}
            time={
              selected
                ? (selected.t_start + selected.t_end) / 2
                : d.signals[d.signals.length - 1].t
            }
            end={elapsed}
            live
          />
        )}
      </section>
    </>
  );
}

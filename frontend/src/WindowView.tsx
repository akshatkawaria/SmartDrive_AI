import type { Trip } from "./types";
import { useState } from "react";
export function WindowView({ trip, time }: { trip: Trip; time: number }) {
  const active = trip.windows.filter(
    (w) => time >= w.t_start && time < w.t_end,
  );
  const mean =
    active.reduce((a, w) => a + w.prob_aggressive, 0) / active.length;
  return (
    <div className="windowView">
      <div className="traceTitle">
        Active windows{" "}
        <b>
          {active.length
            ? (mean * 100).toFixed(1) + "% aggressive"
            : "No coverage"}
        </b>
      </div>
      {active.map((w) => (
        <div key={w.t_start} className="windowRow">
          <span>
            {Math.round(w.t_start)}–{Math.round(w.t_end)} s<br />
            {w.predicted_class}
          </span>
          <div>
            <i
              style={{
                width: w.prob_aggressive * 100 + "%",
                background:
                  w.predicted_class === "Normal" ? "#70c6a3" : "#efac65",
              }}
            />
          </div>
          <span>{(w.prob_aggressive * 100).toFixed(1)}%</span>
        </div>
      ))}
      <small>
        {active.length === 0 ? (
          "Grey means no prediction."
        ) : (
          <>
            {active.some((w) => w.in_training_range === false) ? (
              <span className="aggressive">
                Outside training range · Treat with caution.
              </span>
            ) : active.every((w) => w.in_training_range === true) ? (
              "Within training range."
            ) : (
              "Range unknown."
            )}
            {active.length === 2 ? " Replay averages both windows." : ""}
          </>
        )}
      </small>
    </div>
  );
}
export function WindowLab() {
  const [second, set] = useState(45);
  const starts = [0, 30, 60];
  const active = starts.filter((x) => x <= second && second < x + 60);
  return (
    <div className="windowView">
      <div className="traceTitle">
        Explore a two-minute example <b>{second} s</b>
      </div>
      <div className="overlaps">
        {starts.map((start, i) => (
          <div
            key={start}
            style={{ marginLeft: start / 1.2 + "%" }}
            className={active.includes(start) ? "covering" : ""}
          >
            Window {i + 1}
          </div>
        ))}
        <i style={{ left: second / 1.2 + "%" }} />
      </div>
      <input
        aria-label="Example time in seconds"
        type="range"
        min="0"
        max="119"
        value={second}
        onChange={(e) => set(+e.target.value)}
      />
      <p>
        At {second} seconds,{" "}
        {active.length === 2
          ? "two windows share this reading. Their probabilities are averaged for replay."
          : "one window covers this reading."}{" "}
        Each window lasts 60 seconds and the next starts 30 seconds later.
      </p>
    </div>
  );
}

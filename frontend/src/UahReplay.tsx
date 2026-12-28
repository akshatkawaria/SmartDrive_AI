import { useState } from "react";
import replays from "./uah-replays.json";
import type { Trip } from "./types";

export default function UahReplay({ open }: { open: (trip: Trip) => void }) {
  const [index, select] = useState(0);
  const { instruction, summary, windows, intervals } = replays[index];
  const title = (i: number) => `UAH-DriveSet · Trip ${i + 1}`;
  return (
    <>
      <h2>UAH-DriveSet prediction replay</h2>
      <p>
        Explore 28 saved trips from the model’s training drivers. The dataset
        licence keeps GPS and sensor recordings off this site.
      </p>
      <label className="field-label" htmlFor="uahReplay">TRIP AND DRIVER INSTRUCTION</label>
      <select id="uahReplay" value={index} onChange={(e) => select(Number(e.target.value))}>
        {replays.map((r, i) => (
          <option key={i} value={i}>
            {title(i)} · {r.instruction} · {r.summary.n_windows} windows
          </option>
        ))}
      </select>
      <button
        className="primary full"
        onClick={() => open({
          trip_id: crypto.randomUUID(),
          name: title(index) + " · Saved predictions",
          prediction: summary.overall_prediction,
          summary, windows, intervals,
          events: [], signals: [],
          warnings: summary.notes,
          risk_note: "Share of analysed time classified as aggressive.",
          provenance: {
            source: "Saved UAH-DriveSet predictions",
            instructed_behaviour: instruction,
            gps_used_for_model: false,
            saved_replay: true,
          },
        })}
      >
        View trip replay
      </button>
      <small>For scores on unseen drivers, see Model &amp; Project.</small>
    </>
  );
}

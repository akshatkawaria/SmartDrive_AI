import { useEffect, useState } from "react";
import { demoMode, loadDiagrams } from "./privateDemo";
import replays from "./uah-replays.json";
import type { Trip } from "./types";
import routeIndex from "./uah-route-index.json";
import { readRoutes, type Routes } from "./uahRoutes";

export default function UahReplay({
  open,
  routes,
  setRoutes,
}: {
  open: (trip: Trip) => void;
  routes: Routes;
  setRoutes: (routes: Routes) => void;
}) {
  const [index, select] = useState(() => routes.keys().next().value ?? 0);
  const [loading, setLoading] = useState(demoMode);
  const [diagrams, setDiagrams] = useState<Trip["diagram"][]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!demoMode) return;
    let active = true;
    loadDiagrams()
      .then((data) => {
        if (active) setDiagrams(data);
      })
      .catch(() => {
        if (active)
          setError("Could not unlock routes. Reopen your private demo link.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);
  const diagram = diagrams[index];
  const route = routes.get(index);
  async function load(file: File) {
    setLoading(true);
    setError("");
    try {
      const matches = await readRoutes(file, routeIndex);
      setRoutes(new Map([...routes, ...matches]));
      if (!matches.has(index)) select(matches.keys().next().value ?? 0);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not read this route.");
    } finally {
      setLoading(false);
    }
  }
  const { instruction, summary, windows, intervals } = replays[index];
  const title = (i: number) => `UAH-DriveSet · Trip ${i + 1}`;
  return (
    <>
      <h2>UAH-DriveSet prediction replay</h2>
      {demoMode ? (
        <p>
          {loading
            ? "Opening routes…"
            : diagram
              ? "28 GPS route diagrams · Saved model predictions"
              : "Time replay available"}
        </p>
      ) : (
        <>
          <p>
            Explore 28 trips from the model’s training drivers. Add GPS to see
            the route.
          </p>
          <label className="secondary cursor-pointer">
            {loading ? "Reading routes…" : "Add GPS from this device"}
            <input
              type="file"
              className="sr-only"
              disabled={loading}
              accept=".json,.txt,application/json,text/plain"
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = "";
                if (file) void load(file);
              }}
            />
          </label>
          <small className="block mt-2" aria-live="polite">
            {routes.size
              ? `${routes.size} of 28 routes ready. `
              : "Choose SmartDrive-UAH.json or one RAW_GPS.txt. "}
            GPS stays in this tab until you refresh.
          </small>
        </>
      )}
      {error && <p role="alert">{error}</p>}
      <label className="field-label" htmlFor="uahReplay">
        TRIP AND DRIVER INSTRUCTION
      </label>
      <select
        id="uahReplay"
        value={index}
        onChange={(e) => select(Number(e.target.value))}
      >
        {replays.map((r, i) => (
          <option key={i} value={i}>
            {title(i)} · {r.instruction} ·{" "}
            {routes.has(i) || diagrams[i]
              ? "GPS"
              : r.summary.n_windows + " windows"}
          </option>
        ))}
      </select>
      <button
        className="primary full"
        disabled={loading}
        onClick={() =>
          open({
            trip_id: crypto.randomUUID(),
            name: title(index) + " · Saved predictions",
            prediction: summary.overall_prediction,
            summary,
            windows,
            intervals,
            events: [],
            signals: [],
            route,
            diagram,
            warnings: summary.notes,
            risk_note: "Share of analysed time classified as aggressive.",
            provenance: {
              source: "Saved UAH-DriveSet predictions",
              instructed_behaviour: instruction,
              gps_used_for_model: false,
              saved_replay: true,
            },
          })
        }
      >
        {route || diagram ? "View GPS replay" : "View trip replay"}
      </button>
      <small>For scores on unseen drivers, see Model &amp; Project.</small>
    </>
  );
}

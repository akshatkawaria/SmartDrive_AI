import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Trip } from "./types";

const views = [
  [
    "Horizontal acceleration",
    "m/s²",
    "Movement along the road or sideways.",
    ["a_h"],
  ],
  ["Vertical acceleration", "m/s²", "Up-and-down movement.", ["a_v"]],
  [
    "Horizontal jerk",
    "m/s³",
    "How quickly horizontal acceleration changes.",
    ["jerk_h"],
  ],
  [
    "Yaw rate",
    "rad/s",
    "How fast the phone rotates around the vertical axis.",
    ["yaw_rate"],
  ],
  [
    "Total rotation",
    "rad/s",
    "Rotation speed across all three axes.",
    ["w_mag"],
  ],
  [
    "Accelerometer · X, Y, Z",
    "m/s²",
    "Movement along each phone axis after removing gravity.",
    ["ax", "ay", "az"],
  ],
  [
    "Gyroscope · X, Y, Z",
    "rad/s",
    "Rotation around each phone axis.",
    ["gx", "gy", "gz"],
  ],
] as const;
const colors = ["#81baff", "#7cd6b4", "#f7b76a"];
const tick = { fill: "var(--muted)", fontSize: 11 };
export default function SensorLab({
  trip,
  time,
  end,
  live = false,
}: {
  trip: Pick<Trip, "signals" | "provenance">;
  live?: boolean;
  time: number;
  end: number;
}) {
  const [open, toggle] = useState(false);
  const [index, select] = useState(0);
  const [, unit, description, keys] = views[index];
  const samples = useMemo(() => {
    const rows = [];
    for (const [i, sample] of trip.signals.entries()) {
      const previous = trip.signals[i - 1];
      if (previous && previous.segment !== sample.segment)
        rows.push({ t: (previous.t + sample.t) / 2 });
      rows.push(sample);
    }
    return rows;
  }, [trip.signals]);
  return (
    <details onToggle={(e) => toggle(e.currentTarget.open)}>
      <summary>Sensor Analysis Lab</summary>
      {open && (
        <>
          <p>
            {live
              ? "Processed samples through the last check. Select a minute to mark its midpoint."
              : "Follow the cursor as the trip plays, or drag the replay slider."}
          </p>
          <select
            aria-label="Sensor signal"
            value={index}
            onChange={(e) => select(Number(e.target.value))}
          >
            {views.map(([label], i) => (
              <option key={label} value={i}>
                {label}
              </option>
            ))}
          </select>
          <p>
            {description} <small>{unit}</small>
          </p>
          {keys.length === 3 && (
            <div className="flex gap-4">
              {keys.map((key, i) => (
                <span key={key} style={{ color: colors[i] }}>
                  {key[1].toUpperCase()}
                </span>
              ))}
            </div>
          )}
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={samples} margin={{ right: 12, top: 8 }}>
              <CartesianGrid vertical={false} stroke="var(--rule)" />
              <XAxis
                dataKey="t"
                type="number"
                domain={[0, end]}
                tick={tick}
                tickFormatter={(v) => Math.round(v) + "s"}
                allowDataOverflow
              />
              <YAxis
                width={48}
                tick={tick}
                tickFormatter={(v) => String(+v.toFixed(3))}
              />
              <Tooltip
                labelFormatter={(v) => Number(v).toFixed(1) + " s"}
                formatter={(v) => Number(v).toFixed(3) + " " + unit}
                contentStyle={{
                  background: "var(--rail)",
                  borderColor: "var(--rule)",
                }}
              />
              {keys.map((key, i) => (
                <Line
                  key={key}
                  dataKey={key}
                  name={
                    keys.length === 3 ? key[1].toUpperCase() : views[index][0]
                  }
                  stroke={colors[i]}
                  dot={false}
                  isAnimationActive={false}
                  strokeWidth={1.5}
                />
              ))}
              <ReferenceLine x={time} stroke="var(--ink)" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
          <small>
            Sampled, filtered readings.{" "}
            {trip.provenance.axes === "reconstructed"
              ? "UAH axes are reconstructed from motion and phone orientation."
              : ""}
          </small>
        </>
      )}
    </details>
  );
}

import { memo, useEffect, useState } from "react";
import {
  Pause,
  Play,
  RotateCcw,
  MoveRight,
  CornerUpRight,
  OctagonPause,
} from "lucide-react";

const modes = [
  {
    title: "Cruise",
    icon: MoveRight,
    caption: "Steady speed",
    body: "On a straight road at constant speed, horizontal acceleration stays near zero. The phone still senses gravity.",
  },
  {
    title: "Turn",
    icon: CornerUpRight,
    caption: "Changing direction",
    body: "Speed stays constant through the bends. The gyroscope senses rotation, while the accelerometer picks up sideways force.",
  },
  {
    title: "Brake",
    icon: OctagonPause,
    caption: "Slowing down",
    body: "Braking creates horizontal acceleration opposite the direction of travel. A sudden change in acceleration produces a spike in jerk.",
  },
];
// Illustrative road in viewBox units. Parameterize by distance so cruise speed is constant.
function road(bends: boolean) {
  const points = Array.from({ length: 801 }, (_, i) => {
    const x = i - 80,
      u = (x - 320) / 86;
    return { x, y: bends ? 183 - 101 * Math.tanh(u) : 154, d: 0 };
  });
  for (let i = 1; i < points.length; i++)
    points[i].d =
      points[i - 1].d + Math.hypot(1, points[i].y - points[i - 1].y);
  const length = points[663].d - points[137].d;
  function at(t: number) {
    const d = points[137].d + t * length;
    const i = points.findIndex((p) => p.d >= d),
      a = points[i - 1],
      b = points[i];
    const f = (d - a.d) / (b.d - a.d);
    return {
      x: a.x + f,
      y: a.y + f * (b.y - a.y),
      angle: bends
        ? Math.atan(-101 / 86 / Math.cosh((a.x + f - 320) / 86) ** 2)
        : 0,
    };
  }
  return {
    path:
      "M" +
      points
        .filter((_, i) => i % 4 === 0)
        .map((p) => [p.x, p.y])
        .join(" "),
    at,
    length,
  };
}
const roads = [road(false), road(true)];
function sample(mode: number, t: number) {
  const r = roads[Number(mode === 1)];
  // Smooth deceleration between 30% and 70% of the example.
  const phase = Math.max(0, Math.min(1, (t - 0.3) / 0.4));
  const slow = mode === 2;
  const fraction = slow
    ? 1.6 * t -
      1.2 *
        (0.2 * (phase - Math.sin(Math.PI * phase) / Math.PI) +
          Math.max(0, t - 0.7))
    : t;
  const pose = r.at(fraction);
  const yaw =
    (r.at(fraction + 0.005).angle - r.at(fraction - 0.005).angle) / 0.08;
  const accel = slow
    ? Math.abs(((12 * 0.6 * Math.PI) / 3.2) * Math.sin(phase * Math.PI))
    : 12 * Math.abs(yaw);
  return { ...pose, accel, yaw };
}
const curves = modes.map((_, mode) =>
  Array.from({ length: 101 }, (_, i) =>
    [3 + i * 2.94, 52 - sample(mode, i / 100).accel * 6.2].join(","),
  ).join(" "),
);
const Landscape = memo(function Landscape({ turn }: { turn: boolean }) {
  const path = roads[Number(turn)].path;
  return (
    <>
      <defs>
        <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
          <path d="M32 0H0V32" stroke="#91c6ba" opacity=".09" fill="none" />
        </pattern>
        <g id="pine">
          <ellipse cx="4" cy="6" rx="9" ry="8" fill="#0c242b" opacity=".52" />
          <path fill="#205050" d="M0 -12L8 -4 10 4 1 10 -9 5 -8 -5Z" />
          <path fill="#347065" d="M0 -12L1 1 -9 5 -8 -5Z" />
          <path fill="#4b8977" d="M0 -12L8 -4 1 1Z" />
          <path fill="#2b625b" d="M0 -7L6 3 -5 4Z" />
        </g>
        <path id="asphalt" d={path} />
      </defs>
      <rect width="640" height="365" fill="#173a40" />
      {Array.from({ length: 18 }, (_, i) => (
        <path
          key={i}
          d="M-50 23 Q80 170 215 61 T480 -32 T720 10"
          transform={"translate(0 " + (i * 14 - 95) + ")"}
          stroke="#51978e"
          strokeWidth="1"
          opacity=".22"
          fill="none"
        />
      ))}
      <path
        d="M-10 209Q92 147 221 218T454 163L690 169V390H-10Z"
        fill="#204846"
      />
      <path
        d="M300 380Q400 345 470 251T675 199V390"
        fill="#296078"
        stroke="#59887e"
        strokeWidth="9"
      />
      {Array.from({ length: 8 }, (_, i) => (
        <path
          key={i}
          d="M300 380Q400 345 470 251T675 199"
          transform={"translate(0 " + (i * 12 + 11) + ")"}
          stroke="#81bfd2"
          opacity=".24"
          fill="none"
        />
      ))}
      <rect width="640" height="365" fill="url(#grid)" />
      {Array.from({ length: 240 }, (_, i) => {
        const x = ((i * 173.41) % 664) - 12,
          y = (i * i * 7.13) % 379;
        if (x > 400 && y > Math.max(178, 302 - (x - 430) * 0.9)) return null;
        return (
          <use
            key={i}
            href="#pine"
            transform={
              "translate(" +
              x +
              " " +
              y +
              ") scale(" +
              (0.48 + (i % 13) * 0.06) +
              ")"
            }
          />
        );
      })}
      {[
        ["#112d32", 91],
        ["#70837f", 80],
        ["#192833", 75],
        ["#344450", 70],
        ["#ced7d6", 63],
        ["#303e49", 60],
      ].map(([color, width]) => (
        <use
          key={color}
          href="#asphalt"
          stroke={String(color)}
          strokeWidth={width}
          fill="none"
        />
      ))}
      <use
        href="#asphalt"
        fill="none"
        stroke="#f1dfac"
        strokeWidth="2"
        strokeDasharray="15 13"
      />
    </>
  );
});
function Vehicle({
  x,
  y,
  angle,
  accel,
}: {
  x: number;
  y: number;
  angle: number;
  accel: number;
}) {
  return (
    <g
      transform={
        "translate(" +
        x +
        " " +
        y +
        ") rotate(" +
        (angle * 180) / Math.PI +
        ") translate(0 15)"
      }
    >
      <ellipse rx="36" ry="16" fill="#08141e" opacity=".48" />
      <path
        d="M-28 -10Q-24 -14 13 -12Q28 -12 29 -6V6Q28 12 13 12Q-24 14 -28 10Z"
        fill="#e4eef5"
        stroke="#c0d0df"
        strokeWidth="2"
      />
      <path d="M-20 -9H10Q19 0 10 9H-20Q-24 0 -20 -9" fill="#122a40" />
      <path d="M-10 -7H5Q9 0 5 7H-10Z" fill="#b9d3ec" />
      <path d="M7 -8L11 -8Q17 0 11 8H7Z" fill="#42708b" />
      <path
        d="M-26 -10V-4 M-26 4V10"
        stroke={accel > 1 ? "#ff684a" : "#bb3735"}
        strokeWidth="4"
      />
      <path d="M26 -10V-5 M26 5V10" stroke="white" strokeWidth="4" />
    </g>
  );
}
export default function MotionLab() {
  const [mode, change] = useState(1),
    [t, seek] = useState(0.36),
    [playing, play] = useState(
      () => !matchMedia("(prefers-reduced-motion: reduce)").matches,
    );
  useEffect(() => {
    if (!playing) return;
    let last = performance.now(),
      frame = 0;
    function tick(now: number) {
      const elapsed = Math.min(80, now - last);
      if (elapsed >= 30) {
        seek((p) => (p + elapsed / 8000) % 1);
        last = now;
      }
      frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing]);
  const p = sample(mode, t);
  return (
    <section className="lab">
      <div className="scene">
        <svg
          viewBox="0 0 640 365"
          role="img"
          aria-label={"Illustrated driving simulation: " + modes[mode].title}
        >
          <Landscape turn={mode === 1} />
          <Vehicle {...p} accel={mode === 2 ? p.accel : 0} />
        </svg>
        <span className="simLabel">Interactive simulation</span>
        <div className="transport">
          <button
            aria-label={playing ? "Pause simulation" : "Play simulation"}
            onClick={() => play(!playing)}
          >
            {playing ? <Pause /> : <Play />}
          </button>
          <input
            type="range"
            aria-label="Simulation time"
            min="0"
            max="1"
            step=".001"
            value={t}
            onChange={(e) => {
              play(false);
              seek(+e.target.value);
            }}
          />
          <button aria-label="Restart simulation" onClick={() => seek(0)}>
            <RotateCcw />
          </button>
        </div>
      </div>
      <div className="lesson">
        <div className="choices">
          {modes.map(({ title, icon: Icon }, i) => (
            <button
              key={title}
              aria-pressed={mode === i}
              onClick={() => {
                change(i);
                seek(0.36);
              }}
            >
              <Icon size={16} />
              {title}
            </button>
          ))}
        </div>
        <h2>{modes[mode].caption}</h2>
        <p>{modes[mode].body}</p>
        <div className="traceTitle">
          Horizontal acceleration <b>{p.accel.toFixed(1)} m/s²</b>
        </div>
        <svg
          viewBox="0 0 300 58"
          aria-label="Illustrative horizontal acceleration over time"
        >
          {[6, 29, 52].map((y) => (
            <path
              key={y}
              d={"M0 " + y + "h300"}
              stroke="#324859"
              strokeDasharray="3 3"
            />
          ))}
          <polyline
            points={curves[mode]}
            fill="none"
            stroke="#77bbff"
            strokeWidth="2.5"
          />
          <path stroke="#93aabe" d={"M" + (3 + t * 294) + " 1v56"} />
          <circle cx={3 + t * 294} cy={52 - p.accel * 6.2} r="4" fill="white" />
        </svg>
        <small>Illustrative signals only · No model prediction</small>
      </div>
    </section>
  );
}

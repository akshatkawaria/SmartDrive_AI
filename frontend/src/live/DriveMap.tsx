import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useEffect, useRef, useState } from "react";
import type { Fix } from "./device";
import { contains, groups, tint, type Prediction } from "./model";

export default function DriveMap({
  points,
  selected,
  recording,
  onPick,
}: {
  points: Fix[];
  selected?: Prediction;
  recording: boolean;
  onPick: (t: number) => void;
}) {
  const node = useRef<HTMLDivElement>(null),
    map = useRef<L.Map>();
  const [offline, setOffline] = useState(false);
  const hasPoints = !!points.length;
  useEffect(() => {
    if (!hasPoints || !node.current) return;
    const m = L.map(node.current, { scrollWheelZoom: false });
    map.current = m;
    const layer = L.tileLayer(
      "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      {
        maxZoom: 19,
        attribution:
          '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      },
    ).addTo(m);
    layer.on("tileerror", () => setOffline(true));
    const resize = new ResizeObserver(() => m.invalidateSize());
    resize.observe(node.current);
    return () => {
      resize.disconnect();
      m.remove();
      map.current = undefined;
    };
  }, [hasPoints]);
  const focused = selected
    ? points.filter((p) => contains(selected, p.t))
    : points;
  useEffect(() => {
    const m = map.current;
    if (!m || !points.length) return;
    const layer = L.layerGroup().addTo(m);
    function draw(list: Fix[], color: string, weight: number) {
      for (const run of groups(list)) {
        const coords = run.map((p) => L.latLng(p.lat, p.lon));
        const line =
          run.length === 1
            ? L.circleMarker(coords[0], { radius: 3, color })
            : L.polyline(coords, { color, weight });
        line.addTo(layer).on("click", (e: L.LeafletMouseEvent) => {
          let best = 0;
          for (let i = 1; i < coords.length; i++)
            if (
              e.latlng.distanceTo(coords[i]) < e.latlng.distanceTo(coords[best])
            )
              best = i;
          onPick(run[best].t);
        });
      }
    }
    draw(points, selected ? "#526679" : "#206cd6", 6);
    if (selected) draw(focused, tint(selected), 8);
    const last = points[points.length - 1];
    L.circleMarker([last.lat, last.lon], {
      color: "white",
      fillColor: "#0f65c6",
      fillOpacity: 1,
      radius: 7,
      interactive: false,
    }).addTo(layer);
    if (recording && !selected) {
      if (!m.getZoom()) m.setView([last.lat, last.lon], 16);
      else m.panTo([last.lat, last.lon], { animate: false });
    } else
      m.fitBounds(
        (focused.length ? focused : points).map(
          (p) => [p.lat, p.lon] as L.LatLngTuple,
        ),
        { maxZoom: 17, padding: [25, 25], animate: false },
      );
    return () => {
      layer.remove();
    };
  }, [points, selected, recording, onPick]);
  if (!hasPoints) return <p>No GPS fixes available.</p>;
  return (
    <>
      <div className="drive-map" ref={node} aria-label="GPS route" />
      <small>
        {offline ? "Map tiles unavailable. " : ""}
        {selected
          ? focused.length < 2
            ? "Insufficient GPS coverage in this window."
            : "Highlighted GPS fixes in the selected minute."
          : "Tap the route to inspect a recorded time."}
      </small>
    </>
  );
}

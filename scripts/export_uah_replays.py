"""Run python -m scripts.export_uah_replays with the licensed data installed."""
import json
from pathlib import Path

from backend.app.replay import intervals
from src import config, data_loader, predict

OUTPUT = Path(__file__).resolve().parents[1] / "frontend/src/uah-replays.json"


def export():
    bundle = predict.load_bundle()
    replays = []
    for row in data_loader.list_uah_trips().itertuples():
        if row.behaviour not in ("NORMAL", "AGGRESSIVE"):
            continue
        raw = data_loader.load_uah_trip(row.path)
        frame = data_loader.uah_to_canonical(raw)
        result = predict.predict_trip(
            frame[[config.TIME_COL, *config.SENSOR_COLS]], bundle, accel="raw"
        )
        # Explicit allowlist. Never export file names, routes, features or sensor samples.
        summary = {k: result.summary[k] for k in (
            "overall_prediction", "mean_prob_aggressive", "n_windows", "window_counts",
            "trip_duration_s", "analysed_duration_s", "risk_index", "risk_band",
            "share_windows_outside_training_range", "notes",
        )}
        windows = result.windows[[
            "t_start", "t_end", "prob_aggressive", "predicted_class",
            "confidence", "in_training_range",
        ]].to_dict("records")
        replays.append(dict(
            instruction=row.behaviour.title(), summary=summary, windows=windows,
            intervals=intervals(result.windows),
        ))
    if len(replays) != 28:
        raise ValueError("Expected the complete 28-trip study. Keeping existing replays.")
    OUTPUT.write_text("[\n" + ",\n".join(json.dumps(r, allow_nan=False, separators=(",", ":"))
                      for r in replays) + "\n]\n", encoding="utf-8")


if __name__ == "__main__":
    export()

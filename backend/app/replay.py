import numpy as np
import pandas as pd
from src import motion, risk, config


def intervals(windows):
    """Merge adjacent samples of the existing time coverage calculation, keeping gaps."""
    samples = risk.coverage_timeline(windows)
    split = samples.aggressive.ne(samples.aggressive.shift()) | samples.t.diff().gt(1.5/config.TARGET_HZ)
    return [dict(start=float(group.t.iloc[0]), end=float(group.t.iloc[-1]+1/config.TARGET_HZ),
                 aggressive=bool(group.aggressive.iloc[0]))
            for _, group in samples.groupby(split.cumsum())]


def detect_events(result) -> pd.DataFrame:
    """Signal events for markers: threshold rules on the model's own motion signals, using the thresholds
    of the model's features (motion.FIRM_ACC, motion.TURN_RATE), plus windows outside the training range.
    These are descriptive markers, NOT model predictions."""
    sig, win = result.signals, result.windows
    rows = []
    t = sig.t.to_numpy()
    for col, thr, kind, use_abs in [("a_h", motion.FIRM_ACC, "Strong horizontal force", False),
                                    ("yaw_rate", motion.TURN_RATE, "Turn", True)]:
        x = sig[col].to_numpy()
        x = np.abs(x) if use_abs else x
        above = np.nan_to_num(x) > thr
        edges = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if (t[b - 1] - t[a]) >= (0.3 if kind != "Turn" else 1.5):
                k = a + int(np.argmax(x[a:b]))
                rows.append(dict(t=float(t[k]), kind=kind, value=float(sig[col].iloc[k]), t0=float(t[a]), t1=float(t[b - 1])))
    if "in_training_range" in win:
        for w in win[~win.in_training_range.astype(bool)].itertuples():
            rows.append(dict(t=float((w.t_start + w.t_end) / 2), kind="Outside training range",
                             value=float(w.n_features_out_of_range), t0=float(w.t_start), t1=float(w.t_end)))
    return pd.DataFrame(rows, columns=["t", "kind", "value", "t0", "t1"]).sort_values("t").reset_index(drop=True)



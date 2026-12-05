"""Experimental trip-level driving risk index.

The original proposal, R = 100·(N_A + 2·N_R)/(2N), counts *windows*. With 50 % overlap
every second is covered by about two windows, and counting windows double-counts time.
Its "risky" class also does not exist in our binary labelled data. The index is therefore
computed on **time coverage**:

1. Each grid sample receives the mean P(aggressive) of all windows covering it.
2. A sample counts as aggressive when that mean probability is >= 0.5.
3. R = 100 · (aggressive covered time) / (total covered time).

R is in [0, 100]. Proposed bands: 0–25 Low, 25–50 Moderate, 50–75 High, 75–100 Very High.

**Disclaimer:** R summarises the model's window predictions. It is an EXPERIMENTAL
indicator: it is not an accident probability, its bands are presentation choices, and it
has not been validated against crashes, insurance claims or expert ratings. The validated
outputs are the window probabilities and the trip-level verdict (see reports/v2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def band(score: float) -> str:
    for upper, name in config.RISK_BANDS:
        if score <= upper:
            return name
    return config.RISK_BANDS[-1][1]


def coverage_timeline(windows: pd.DataFrame, fs: float = config.TARGET_HZ) -> pd.DataFrame:
    """Per-sample mean aggressive probability from overlapping windows.

    ``windows`` needs ``row_start``, ``row_end`` (positions in the processed signal),
    ``t_start`` and ``prob_aggressive``. Returns one row per covered sample.
    """
    if len(windows) == 0:
        return pd.DataFrame(columns=["row", "t", "prob_aggressive", "n_windows", "aggressive"])
    n = int(windows["row_end"].max())
    total = np.zeros(n)
    count = np.zeros(n)
    t = np.full(n, np.nan)
    for r0, r1, ts, p in windows[["row_start", "row_end", "t_start", "prob_aggressive"]].itertuples(index=False):
        r0, r1 = int(r0), int(r1)
        total[r0:r1] += p
        count[r0:r1] += 1
        t[r0:r1] = ts + np.arange(r1 - r0) / fs
    covered = count > 0
    rows = np.flatnonzero(covered)
    prob = total[covered] / count[covered]
    return pd.DataFrame({"row": rows, "t": t[covered], "prob_aggressive": prob,
                         "n_windows": count[covered].astype(int), "aggressive": prob >= 0.5})


def risk_index(windows: pd.DataFrame, fs: float = config.TARGET_HZ) -> dict:
    tl = coverage_timeline(windows, fs)
    if tl.empty:
        return dict(score=float("nan"), band="Unavailable", covered_s=0.0, aggressive_s=0.0,
                    naive_window_score=float("nan"))
    covered_s = len(tl) / fs
    aggressive_s = float(tl["aggressive"].sum()) / fs
    score = 100.0 * aggressive_s / covered_s
    naive = 100.0 * float((windows["prob_aggressive"] >= 0.5).mean())
    return dict(score=round(score, 1), band=band(score), covered_s=round(covered_s, 1),
                aggressive_s=round(aggressive_s, 1), naive_window_score=round(naive, 1))

"""Sliding-window segmentation.

Windows are cut **inside** contiguous groups only. For training, a group is a labelled
segment (``segment_uid``) inside one gap-free ``segment``, so:

* no window crosses a gap in the data;
* no window mixes two labels (mixed windows cannot occur, so none need to be dropped);
* every window inherits the label of its segment, with its provenance recorded.

For inference, the group is the gap-free ``segment``. The window label is ground truth
only in the training data; on uploaded trips every label is a *prediction*.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


@dataclass(frozen=True)
class WindowConfig:
    window_s: float
    overlap: float = config.WINDOW_OVERLAP
    fs: float = config.TARGET_HZ

    @property
    def size(self) -> int:
        return int(round(self.window_s * self.fs))

    @property
    def step(self) -> int:
        return max(1, int(round(self.size * (1 - self.overlap))))

    def as_dict(self) -> dict:
        return dict(window_s=self.window_s, overlap=self.overlap, fs=self.fs,
                    size=self.size, step=self.step)


def window_bounds(n: int, size: int, step: int) -> list[tuple[int, int]]:
    """[start, end) index pairs of complete windows in a run of length ``n``."""
    if size <= 0 or step <= 0:
        raise ValueError("window size and step must be positive")
    return [(s, s + size) for s in range(0, n - size + 1, step)]


def make_windows(df: pd.DataFrame, wcfg: WindowConfig, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Window index table for ``df`` (which must be on a uniform grid).

    Returns one row per window: ``window_id``, group values, ``row_start``/``row_end``
    (positions in ``df``, end exclusive), ``t_start``, ``t_end``, ``n_samples``, and
    ``label``/``label_provenance`` when ``df`` has them.
    """
    if group_cols is None:
        group_cols = [c for c in ("recording_id", "segment", "segment_uid") if c in df.columns]
    df = df.reset_index(drop=True)
    rows = []
    groups = df.groupby(group_cols, sort=False).indices if group_cols else {(): np.arange(len(df))}
    for key, idx in groups.items():
        idx = np.sort(idx)
        # a group must be contiguous in df; split if it is not (defensive)
        breaks = np.flatnonzero(np.diff(idx) != 1) + 1
        for run in np.split(idx, breaks):
            for s, e in window_bounds(len(run), wcfg.size, wcfg.step):
                r0, r1 = int(run[s]), int(run[e - 1]) + 1
                rec = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
                rec.update(row_start=r0, row_end=r1,
                           t_start=float(df.at[r0, config.TIME_COL]),
                           t_end=float(df.at[r1 - 1, config.TIME_COL] + 1.0 / wcfg.fs),
                           n_samples=r1 - r0)
                if "label" in df.columns:
                    labels = df["label"].iloc[r0:r1]
                    if labels.nunique() != 1:      # cannot happen when grouped by segment_uid
                        continue
                    rec["label"] = int(labels.iloc[0])
                    rec["label_provenance"] = (df["label_provenance"].iloc[r0]
                                               if "label_provenance" in df.columns else "ground truth")
                rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out):
        out.insert(0, "window_id", np.arange(len(out)))
    out.attrs["window_config"] = wcfg.as_dict()
    return out

"""Shared by the State Discovery data-prep scripts: reading raw CSVs, the grid, sd's rules, reports."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABEL_NAMES = {"label", "labels", "state", "activity", "class", "target", "y", "phase", "mode"}
TOLERANCE = 0.05            # sd's sample_rate_interval_tolerance
EMBEDDING_WIDTH = 768       # Omega 1.5, per channel
MAX_EMBEDDINGS_MB = 512     # sd's cap on one session; a session can't raise it
KNN_K = 10                  # sd's neighbours per window: the fit needs more than KNN_K + 1 valid windows


def stem(path: str | Path) -> str:
    name = Path(path).name
    for end in (".gz", ".csv"):
        name = name.removesuffix(end)
    return name


def read_raw(path: str | Path, timestamp_col: str) -> pd.DataFrame:
    """One raw CSV (plain or .gz), sorted by time, its timestamps as epoch seconds in `_t`.

    Timestamps may be text or numbers; epoch seconds, milliseconds, microseconds and
    nanoseconds are told apart by size.
    """
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
    if timestamp_col not in df.columns:
        raise SystemExit(f"{path}: no column {timestamp_col!r}; columns are {list(df.columns)[:12]} (use --timestamp-col)")
    t = df[timestamp_col]
    if pd.api.types.is_numeric_dtype(t):
        size = t.dropna().abs().median()
        t = t / next(d for limit, d in ((1e11, 1), (1e14, 1e3), (1e17, 1e6), (np.inf, 1e9)) if size < limit)
    else:
        parsed = pd.to_datetime(t, errors="coerce", utc=True)
        t = (parsed - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    return df.assign(_t=t.astype(float)).sort_values("_t", kind="stable").reset_index(drop=True)


def pick_channels(df: pd.DataFrame, timestamp_col: str, channels: str | None) -> tuple[list[str], list[str]]:
    """The channels to keep, and the numeric columns left out. Explicit (comma-separated) wins;
    otherwise every numeric column except the timestamp and binary ones (0/1 switches)."""
    numeric = [c for c in df.columns if c not in (timestamp_col, "_t") and pd.api.types.is_numeric_dtype(df[c])]
    if channels:
        keep = [c.strip() for c in channels.split(",") if c.strip()]
        missing = [c for c in keep if c not in df.columns]
        if missing:
            raise SystemExit(f"channels not in the data: {missing}")
        return keep, [c for c in numeric if c not in keep]
    out = [c for c in numeric if set(np.unique(df[c].dropna())) <= {0, 1} or str(c).lower() in LABEL_NAMES]
    return [c for c in numeric if c not in out], out


def grid(df: pd.DataFrame, channels: list[str], step_s: float, max_fill: int) -> pd.DataFrame:
    """Snap rows to an exact step (the mean where rows share a slot). Holes of up to `max_fill`
    slots take the last value; longer ones are gaps and stay gaps. Nothing is interpolated."""
    d = df[["_t", *channels]].replace([np.inf, -np.inf], np.nan).dropna()
    slot = np.rint(d["_t"].to_numpy() / step_s).astype("int64")
    g = d[channels].groupby(slot).mean()
    s = g.index.to_numpy()
    if not len(s):
        return g.assign(timestamp=[])[["timestamp", *channels]]
    hole = np.diff(s, append=s[-1] + 1) - 1
    repeat = np.where(hole <= max_fill, hole, 0) + 1            # each row, then its copies into the hole after it
    out = g.iloc[np.repeat(np.arange(len(s)), repeat)].reset_index(drop=True)
    first = np.cumsum(repeat) - repeat
    slots = np.repeat(s, repeat) + np.arange(repeat.sum()) - np.repeat(first, repeat)
    out.insert(0, "timestamp", np.round(slots * step_s, 6))
    return out


def frozen_mask(g: pd.DataFrame, step_s: float, min_rows: int) -> np.ndarray:
    """Rows in a run of at least `min_rows` rows where no channel changes (never across a gap)."""
    x = g.drop(columns="timestamp")
    same = (x.diff().abs().sum(axis=1) == 0) & (g.timestamp.diff() < 1.5 * step_s)
    run = (~same).cumsum()
    return (same.groupby(run).transform("size") >= min_rows).to_numpy()


def window_ok(t: np.ndarray, window: int) -> np.ndarray:
    """Per window tiled from row 0: does sd's sampling check pass (steps within 5% of their median)?"""
    n = len(t) // window
    dt = np.diff(t[: n * window].reshape(n, window), axis=1)
    mid = np.median(dt, axis=1, keepdims=True)
    return (dt > 0).all(axis=1) & (np.abs(dt - mid) <= TOLERANCE * mid * (1 + 1e-4)).all(axis=1)


class Report:
    """PASS / WARN / FAIL / INFO lines; the exit code is non-zero only on FAIL."""

    def __init__(self, title: str):
        self.rows: list[tuple[str, str, str]] = []
        print(f"=== {title} ===")

    def add(self, level: str, name: str, msg: str) -> None:
        self.rows.append((level, name, msg))
        print(f"  {level:<4}  {name:<30} {msg}")

    def done(self) -> int:
        n = {k: sum(r[0] == k for r in self.rows) for k in ("PASS", "WARN", "FAIL", "INFO")}
        print(f"\nRESULT: {'FAIL' if n['FAIL'] else 'PASS'}  "
              f"({n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL, {n['INFO']} INFO)")
        return 1 if n["FAIL"] else 0

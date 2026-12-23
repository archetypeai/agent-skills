#!/usr/bin/env python3
"""Step 1: check the raw recordings before any prep decision. Read-only.

    python preflight_raw.py --input a.csv.gz b.csv.gz --timestamp-col epoc --step-s 0.02 --channels x,y,z

Each WARN names the prepare.py decision it leads to.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd_prep import LABEL_NAMES, TOLERANCE, Report, pick_channels, read_raw, stem  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", nargs="+", required=True, help="raw CSVs, one recording each, plain or .gz")
    ap.add_argument("--timestamp-col", default="timestamp")
    ap.add_argument("--channels", help="comma-separated; default: every numeric, non-binary column")
    ap.add_argument("--step-s", type=float, required=True, help="the intended sample interval, seconds")
    ap.add_argument("--max-fill-s", type=float, help="holes up to this are jitter (default 5 steps)")
    ap.add_argument("--frozen-min", type=float, default=30, help="report every channel unchanged for this long")
    a = ap.parse_args(argv)
    max_fill_s = a.max_fill_s if a.max_fill_s is not None else 5 * a.step_s

    r = Report(f"raw data: {len(a.input)} recording(s)")
    first, medians = None, {}
    for path in a.input:
        name, df = stem(path), read_raw(path, a.timestamp_col)
        chans, left_out = pick_channels(df, a.timestamp_col, a.channels)
        first = first or chans
        r.add("PASS" if chans and chans == first else "FAIL", f"{name}: channels",
              f"{len(chans)} kept: {', '.join(chans)}" if chans == first else
              f"{chans}, but the first file has {first}: sd needs the same channels in every file")
        if left_out:
            r.add("INFO", f"{name}: left out", f"{', '.join(left_out)} (binary, a label, or not chosen)")
        labels = [c for c in df.columns if str(c).lower() in LABEL_NAMES and c not in chans]
        if labels:
            r.add("INFO", f"{name}: label column", f"{labels}: never sent; prepare.py --label-col keeps it apart")
        t = df["_t"]
        r.add("FAIL" if t.isna().any() else "PASS", f"{name}: timestamps parse", f"{int(t.isna().sum())} bad of {len(df):,}")
        dt = np.diff(t.dropna().to_numpy())
        if not len(dt):
            r.add("FAIL", f"{name}: rows", "fewer than two readable rows")
            continue
        dup = int((dt <= 0).sum())
        r.add("WARN" if dup else "PASS", f"{name}: increasing",
              f"{dup} repeated timestamps -> prepare.py averages rows that share a slot" if dup else "yes")
        near = dt[(dt > 0) & (dt <= max_fill_s)]
        mid = float(np.median(near)) if len(near) else float("nan")
        if not 0.5 <= mid / a.step_s <= 2:
            r.add("FAIL", f"{name}: cadence", f"median step {mid:.4g} s, but --step-s is {a.step_s:g}")
        else:
            off = float(np.mean(np.abs(near - a.step_s) >= 0.99 * TOLERANCE * a.step_s))
            r.add("WARN" if off else "PASS", f"{name}: cadence",
                  f"steps {near.min():.4g} to {near.max():.4g} s, mean {near.mean():.4g}; {off:.0%} are 5% or more off "
                  f"{a.step_s:g} -> prepare.py writes an exact grid" if off else f"steady at {a.step_s:g} s")
        gaps = dt[dt > max_fill_s]
        r.add("WARN" if len(gaps) else "PASS", f"{name}: gaps",
              f"{len(gaps)} longer than {max_fill_s:g} s (longest {gaps.max():,.0f} s) -> kept; each costs a window"
              if len(gaps) else "none")
        x = df[chans].astype(float)
        bad = int((~np.isfinite(x)).any(axis=1).sum())
        r.add("WARN" if bad else "PASS", f"{name}: finite",
              f"{bad:,} rows with a missing or infinite value -> dropped, then filled if the hole is short" if bad else "yes")
        rows = max(2, int(round(a.frozen_min * 60 / a.step_s)))
        same = (x.diff().abs().sum(axis=1) == 0).to_numpy()
        run = np.diff(np.flatnonzero(np.r_[True, ~same, True]))
        n = int((run >= rows).sum())
        r.add("WARN" if n else "PASS", f"{name}: frozen", f"{n} stretch(es) where nothing changes for {a.frozen_min:g} min: "
              "a machine that is off, or a stuck logger? Off is a state; for a logger, prepare.py --cut-frozen-min"
              if n else "none")
        r.add("INFO", f"{name}: length", f"{len(df):,} rows, {(t.max() - t.min()) / 60:,.1f} min")
        medians[name] = x.median()
        spread = x.quantile(.75) - x.quantile(.25)
        medians[name + "\0iqr"] = spread
    names = [k for k in medians if "\0" not in k]
    if len(names) > 1:                              # recordings that differ in level split into states of their own
        far = []
        for c in first:
            levels = [medians[n][c] for n in names if c in medians[n]]
            iqr = max(float(np.median([medians[n + "\0iqr"][c] for n in names if c in medians[n]])), 1e-12)
            if (max(levels) - min(levels)) > 3 * iqr:
                far.append(c)
        r.add("WARN" if far else "PASS", "recordings comparable",
              f"{', '.join(far)}: the median moves between recordings by over 3x its usual spread. Same units and "
              "sensor position? If not, states may follow the recording, not the machine" if far else
              "no channel's level moves far between recordings")
    return r.done()


if __name__ == "__main__":
    raise SystemExit(main())

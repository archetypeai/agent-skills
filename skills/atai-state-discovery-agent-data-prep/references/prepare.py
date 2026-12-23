#!/usr/bin/env python3
"""Step 2: raw recordings -> the CSV files sd reads together, one per recording.

    python prepare.py --input a.csv.gz b.csv.gz --timestamp-col epoc --step-s 0.02 --channels x,y,z \\
        --label-col activity --out prepared

1. An exact grid: each row snapped to a `--step-s` slot (the mean when rows share one). Holes up
   to `--max-fill-s` take the last value; longer ones stay gaps. Nothing is interpolated.
2. Frozen stretches kept, unless `--cut-frozen-min N`: a machine that is off is a state.
3. Recordings stay apart, one file each, with the same channels in the same order and units.
4. `--label-col`, if the data has one, goes to <out>/labels/<file>.csv, never into sd's input:
   `timestamp,label`, a row each time the label changes.
Writes <out>/<name>.csv (timestamp in epoch seconds, then the channels) and prepare_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd_prep import frozen_mask, grid, pick_channels, read_raw, stem  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--timestamp-col", default="timestamp")
    ap.add_argument("--channels", help="comma-separated; default: every numeric, non-binary column")
    ap.add_argument("--step-s", type=float, required=True)
    ap.add_argument("--max-fill-s", type=float, help="default: 5 steps")
    ap.add_argument("--cut-frozen-min", type=float, help="cut stretches where no channel changes for this long")
    ap.add_argument("--label-col", help="keep this column apart, in <out>/labels/")
    ap.add_argument("--out", type=Path, default=Path("prepared"))
    a = ap.parse_args(argv)
    max_fill = int(round((a.max_fill_s if a.max_fill_s is not None else 5 * a.step_s) / a.step_s))
    names = [stem(p) for p in a.input]
    if len(set(names)) != len(names):
        raise SystemExit("two inputs have the same file name: rename one")
    a.out.mkdir(parents=True, exist_ok=True)
    chans, files = None, []
    for path, name in zip(a.input, names):
        df = read_raw(path, a.timestamp_col)
        got, _ = pick_channels(df, a.timestamp_col, a.channels)
        if a.label_col:
            if a.label_col not in df.columns:
                raise SystemExit(f"{path}: no column {a.label_col!r}")
            got = [c for c in got if c != a.label_col]
        chans = chans or got
        if got != chans:
            raise SystemExit(f"{path}: channels {got}, but the first file has {chans}; name them with --channels")
        g = grid(df, chans, a.step_s, max_fill)
        cut = 0
        if a.cut_frozen_min:
            frozen = frozen_mask(g, a.step_s, max(2, int(round(a.cut_frozen_min * 60 / a.step_s))))
            cut, g = int(frozen.sum()), g[~frozen]
        if g.empty:
            raise SystemExit(f"{path}: no usable rows")
        g.to_csv(a.out / f"{name}.csv", index=False, float_format="%.10g" if a.step_s >= 1 else None)
        if a.label_col:
            (a.out / "labels").mkdir(exist_ok=True)
            lab = df.dropna(subset=["_t"])
            at = np.searchsorted(lab["_t"].to_numpy(), g.timestamp.to_numpy(), side="right") - 1
            held = g[["timestamp"]].assign(label=lab[a.label_col].to_numpy()[at.clip(0)])
            held[held.label != held.label.shift()].to_csv(a.out / "labels" / f"{name}.csv", index=False)
        gaps = int((np.diff(g.timestamp) > 1.5 * a.step_s).sum())
        files.append({"file": f"{name}.csv", "raw_rows": len(df), "rows": len(g), "gaps": gaps, "frozen_rows_cut": cut})
        print(f"  {name}.csv: {len(df):,} raw rows -> {len(g):,} at {a.step_s:g} s "
              f"({len(g) * a.step_s / 60:,.1f} min), {gaps} gap(s)" + (f", {cut:,} frozen rows cut" if cut else ""))
    (a.out / "prepare_report.json").write_text(json.dumps(
        {"step_s": a.step_s, "channels": chans, "max_fill_rows": max_fill, "files": files}, indent=1))
    print(f"wrote {len(files)} file(s) and prepare_report.json to {a.out}/" + (
        f"; labels held back in {a.out}/labels/" if a.label_col else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

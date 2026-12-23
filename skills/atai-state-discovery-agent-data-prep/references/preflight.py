#!/usr/bin/env python3
"""Step 3: will sd work on these files, together? Read-only.

    python preflight.py --prepared prepared --window 256

sd reads every file in one session, cuts windows of `window_size` rows from row 0 of each (step =
window), marks a window invalid when its steps vary by over 5% or it holds a missing value, and
fits once on all valid windows. So some checks are per file and some are on the whole session.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd_prep import EMBEDDING_WIDTH, KNN_K, MAX_EMBEDDINGS_MB, Report, window_ok  # noqa: E402

FEW = 200               # fewer valid windows than this: states rest on little
MAX_LOST = 0.25         # over a quarter of the windows invalid: a shorter window, or cleaner files
LONG_FIT = 3_000        # min(windows, channels x 768) above this: the fit takes much longer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prepared", type=Path, default=Path("prepared"))
    ap.add_argument("--window", type=int, required=True, help="window_size in rows (step = window)")
    a = ap.parse_args(argv)
    rep = json.loads((a.prepared / "prepare_report.json").read_text())
    step, chans = rep["step_s"], rep["channels"]
    r = Report(f"prepared files in {a.prepared}/ (window {a.window} rows = {a.window * step:.4g} s)")
    r.add("PASS" if 16 <= a.window <= 1024 else "FAIL", "window size", f"{a.window} rows (Omega takes 16-1,024)")
    total = valid = 0
    lo, hi, starts = [], [], []
    for f in rep["files"]:
        name = f["file"]
        d = pd.read_csv(a.prepared / name)
        ok = list(d.columns) == ["timestamp", *chans]
        r.add("PASS" if ok else "FAIL", f"{name}: columns", f"timestamp + {len(chans)} channels, no label" if ok
              else f"{list(d.columns)}, expected timestamp + {chans}")
        if not ok:
            continue
        x, t = d[chans].to_numpy(dtype=float), d.timestamp.to_numpy(dtype=float)
        r.add("PASS" if np.isfinite(x).all() else "FAIL", f"{name}: finite", f"{len(d):,} rows")
        r.add("PASS" if (np.diff(t) > 0).all() else "FAIL", f"{name}: increasing", "timestamps strictly increasing")
        w = window_ok(t, a.window)
        total, valid = total + len(w), valid + int(w.sum())
        lost = 1 - w.mean() if len(w) else 1.0
        r.add("FAIL" if not len(w) else "WARN" if lost > MAX_LOST else "PASS", f"{name}: windows",
              f"{len(w):,}, {int((~w).sum())} lost to gaps ({lost:.0%})" if len(w) else "shorter than one window")
        lo.append(x.min(0))
        hi.append(x.max(0))
        starts.append(tuple(np.round(t[: len(w) * a.window: a.window], 3)))
    if lo:
        flat = [c for c, m, n in zip(chans, np.min(lo, 0), np.max(hi, 0)) if m == n]
        r.add("FAIL" if flat else "PASS", "session: channels vary", f"constant everywhere: {flat}" if flat else "all")
    same = len(set(starts)) < len(starts)
    r.add("FAIL" if same else "PASS", "session: files told apart",
          "two files have the same window times: sd's outputs don't name their file, so shift one file's clock"
          if same else "by their window times")
    r.add("FAIL" if valid <= KNN_K + 1 else "WARN" if valid < FEW else "PASS", "session: valid windows",
          f"{valid:,} of {total:,}" + ("" if valid >= FEW else f"; sd needs over {KNN_K + 1}, and few windows make "
                                       "weak states: more data or a shorter window"))
    mb = total * len(chans) * EMBEDDING_WIDTH * 4 / 1e6
    r.add("PASS" if mb < MAX_EMBEDDINGS_MB else "FAIL", "session: embeddings",
          f"{mb:,.0f} MB of {MAX_EMBEDDINGS_MB}" + ("" if mb < MAX_EMBEDDINGS_MB else
                                                    ": fewer channels, a longer window, or less data"))
    m = min(valid, len(chans) * EMBEDDING_WIDTH)
    r.add("WARN" if m > LONG_FIT else "PASS", "session: size of the fit",
          f"{m:,} (the smaller of windows and channels x {EMBEDDING_WIDTH})" +
          (": a long run; fewer channels or a longer window shorten it a lot" if m > LONG_FIT else ""))
    return r.done()


if __name__ == "__main__":
    raise SystemExit(main())

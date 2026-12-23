#!/usr/bin/env python3
"""What each state looks like in the data, so a person (or an LLM) can name it. Local; not part of the agent.

    python review.py --out out

sd returns state ids and nothing about them. For each state this prints its share of the windows,
how many visits it has and how long a typical one lasts, its share of each file, the state it most
often moves to, and the three things that set it apart: a channel's level (mean) or spread (std),
its median in the state and elsewhere, and how cleanly it separates the two: the chance that a
window of the state is higher (or lower) than one from outside it, 50% being no difference.
Writes <out>/review/review.md and review.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import features, load, names  # noqa: E402


def separation(f: pd.DataFrame, mine: np.ndarray) -> pd.Series:
    """Per feature, P(a window of the state is higher than one from outside), ties half (the AUROC)."""
    n, m = int(mine.sum()), int((~mine).sum())
    return (f.rank()[mine].sum() - n * (n + 1) / 2) / (n * m)


def review(s: pd.DataFrame, f: pd.DataFrame, top: int = 3) -> dict:
    visit = ((s.state_id != s.state_id.shift()) | (s.file != s.file.shift())).cumsum()
    after = s.state_id.shift(-1).where(s.file == s.file.shift(-1))
    out = {}
    for state, g in s.groupby("state_id"):
        mine = (s.state_id == state).to_numpy()
        moves = after[g.index][lambda q: q.notna() & (q != state)]
        out[state] = {"windows": len(g), "share": round(len(g) / len(s), 3), "visits": int(visit[g.index].nunique()),
                      "median_visit_windows": float(visit[g.index].value_counts().median()),
                      "share_of_file": {n: round(float((q.state_id == state).mean()), 3) for n, q in s.groupby("file")},
                      "often_next": moves.mode()[0] if len(moves) else None, "apart": []}
        if mine.all():
            continue
        p = separation(f, mine)
        for c in (p - .5).abs().sort_values(ascending=False, kind="stable").index[:top]:
            out[state]["apart"].append({"feature": c, "direction": "higher" if p[c] >= .5 else "lower",
                                        "separation": round(float(max(p[c], 1 - p[c])), 3),
                                        "median": float(f"{f[c][mine].median():.3g}"),
                                        "median_elsewhere": float(f"{f[c][~mine].median():.3g}")})
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["windows"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--names", type=Path, help='JSON of names you gave the states, e.g. {"state_0": "idling"}')
    a = ap.parse_args(argv)
    s, x, v = load(a.out)
    rows, given = review(s, features(x, v["data_columns"])), names(a.names)
    lines = [f"{len(s):,} valid windows of {v['window_size']} rows, {len(rows)} states"]
    for state, r in rows.items():
        title = state + (f" ({given[state]})" if state in given else "")
        lines += ["", f"{title}: {r['share']:.0%} of windows, {r['visits']} visits, typically {r['median_visit_windows']:g} "
                  f"window(s)" + (f", then often {r['often_next']}" if r["often_next"] else ""),
                  "  share of each file: " + ", ".join(f"{n} {q:.0%}" for n, q in r["share_of_file"].items())]
        lines += [f"  {d['feature']} {d['direction']}: {d['median']:g} against {d['median_elsewhere']:g} elsewhere "
                  f"(separates {d['separation']:.0%})" for d in r["apart"]]
        only = [n for n, q in r["share_of_file"].items() if q]
        if len(only) == 1 and len(r["share_of_file"]) > 1:
            lines.append(f"  only in {only[0]}: the machine, or the way that recording was made?")
    print("\n".join(lines))
    path = a.out / "review"
    path.mkdir(parents=True, exist_ok=True)
    (path / "review.md").write_text("# States\n\n```\n" + "\n".join(lines) + "\n```\n")
    (path / "review.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {path}/review.md, review.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

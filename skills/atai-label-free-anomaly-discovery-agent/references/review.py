#!/usr/bin/env python3
"""Turn od's scores into episodes a person can read. Not part of the agent: local post-processing.

    python review.py --out out
    python review.py --out out --top 10
    python review.py --out out --episodes-per-week 1    # a review budget, and the contamination to pin it

od returns a score and a label per window. For each file discover.py ran, this script
1. merges od's flagged windows (labelled `anomaly`) into episodes when one ends where the
   next begins, ranked by their highest score;
2. describes each episode from the input file: for every channel, how far the episode's
   typical level (mean) and spread (std) sit from the file's usual window, as a robust z
   (median and interquartile range over the file's valid windows), and shows the few that
   stand out most. A description of the data, not od's reasoning;
3. when the output has od's sensor_score_<channel> columns (discover.py with
   `attribution: true`), adds od's own split: each channel's share of the episode's score
   above 1, summed over its windows, and whether its top channel is the description's.
With --episodes-per-week, the list is cut to what that budget allows over each file's span
(to 0.1, then down), and it prints the `contamination` that would make od itself label to the
budget on these files: pass it to discover.py --values for the next files, and check it.
No label is read. Writes <out>/review/review.md and review.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def episodes(o: pd.DataFrame, max_gap_s: float) -> list[list[int]]:
    """Indices of flagged windows, grouped when one starts within `max_gap_s` of the previous one's end."""
    out, cur = [], []
    for i in np.flatnonzero((o.predicted_label == "anomaly").to_numpy()):
        if cur and o.start_timestamp[i] - o.finish_timestamp[cur[-1]] > max_gap_s:
            out.append(cur)
            cur = []
        cur.append(int(i))
    return out + ([cur] if cur else [])


def window_features(d: pd.DataFrame, chans: list[str], window: int, step: int, n: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        w = d.iloc[i * step:i * step + window]
        rows.append({f"{c} level": w[c].mean() for c in chans} | {f"{c} spread": w[c].std() for c in chans})
    return pd.DataFrame(rows)


def robust_z(feats: pd.DataFrame, valid: np.ndarray, idx: list[int]) -> pd.Series:
    base = feats[valid]
    iqr = (base.quantile(.75) - base.quantile(.25)).replace(0, np.nan)
    return ((feats.loc[idx].median() - base.median()) / iqr).dropna()


def attribution_shares(o: pd.DataFrame, idx: list[int], chans: list[str]) -> pd.Series:
    """od's sensor scores over an episode, as each channel's share of its score above 1, largest first."""
    a = o.loc[idx, [f"sensor_score_{c}" for c in chans]].sum()
    a.index = chans
    return (a / a.sum()).sort_values(ascending=False)


def top_agrees(share: pd.Series, channel: str, tol: float = 0.005) -> bool:
    """Whether `channel` has od's largest share, ties included (within half a point, as the
    shares are shown): near-copies of one sensor (TP3 and Reservoirs) split it evenly, and
    either can be listed first."""
    return bool(channel in share and share[channel] >= share.iloc[0] - tol)


def bar(o: pd.DataFrame, c: float) -> float:
    """The score od labels above at contamination c: the (1 - c) quantile of the file's valid scores."""
    return float(np.percentile(o.anomaly_score.dropna().to_numpy(dtype=float), 100 * (1 - c)))


def count_at(o: pd.DataFrame, c: float, max_gap_s: float) -> int:
    """Episodes od would give at contamination c."""
    lab = np.where(o.anomaly_score.to_numpy(dtype=float) > bar(o, c), "anomaly", "normal")
    return len(episodes(o.assign(predicted_label=lab), max_gap_s))


def allowed(budget: float, weeks: float) -> int:
    """Episodes a budget allows over `weeks`, rounded down after rounding to 0.1 (data rarely fills a span)."""
    return int(round(budget * weeks, 1))


def contamination_for(runs: list[tuple[pd.DataFrame, float]], limit: int) -> tuple[float | None, int]:
    """The largest share, in steps of 0.1%, before the first that gives more than `limit` episodes in all."""
    chosen, n_chosen = None, 0
    for c in np.round(np.arange(0.001, 0.5, 0.001), 3):
        n = sum(count_at(o, float(c), dt) for o, dt in runs)
        if n > limit:
            break
        chosen, n_chosen = float(c), n
    return chosen, n_chosen


def when(ts: float) -> str:
    return pd.Timestamp(ts, unit="s").strftime("%Y-%m-%d %H:%M")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--top", type=int, default=5, help="episodes shown per file")
    ap.add_argument("--show", type=int, default=3, help="features shown per episode")
    ap.add_argument("--episodes-per-week", type=float, metavar="N",
                    help="a review budget: keep the top N-a-week episodes (replaces --top)")
    a = ap.parse_args(argv)
    runs, span, limit = [], 0.0, 0
    st = json.loads((a.out / "discover_state.json").read_text())
    v = st["values"]
    ts_col, chans, window, step = v["timestamp_column"], v["data_columns"], v["window_size"], v["step_size"]
    md, js = ["# Episodes flagged by the Label-Free Anomaly Discovery agent", "",
              "Post-processing of the agent's output (not part of the agent).", ""], {}
    for src, run in st["runs"].items():
        o = pd.read_csv(run["output"])
        d = pd.read_csv(src).rename(columns={ts_col: "timestamp"})
        dt = float(np.median(np.diff(d.timestamp.to_numpy())))
        valid = ~o.invalid.astype(str).str.lower().eq("true").to_numpy()
        feats = window_features(d, chans, window, step, len(o))
        eps = sorted(episodes(o, dt), key=lambda e: -o.anomaly_score[e].max())
        name = Path(src).name
        weeks = float(o.finish_timestamp.max() - o.start_timestamp.min() + dt) / (7 * 86400)
        runs.append((o, dt))
        span += weeks
        limit += allowed(a.episodes_per_week, weeks) if a.episodes_per_week is not None else 0
        keep = a.top if a.episodes_per_week is None else allowed(a.episodes_per_week, weeks)
        head = (f"{name}: {int(valid.sum())} windows scored; {int((o.predicted_label == 'anomaly').sum())} "
                f"flagged in {len(eps)} episodes")
        if a.episodes_per_week is not None:
            head += f"; budget {a.episodes_per_week:g} a week over {weeks:.1f} weeks: {min(keep, len(eps))} to review"
        print(f"=== {head}")
        attr = [f"sensor_score_{c}" for c in chans]
        has_attr = all(c in o for c in attr)
        md += [f"## {head}", "", "| # | from | to | windows | peak score | what stands out (robust z vs the usual window) |"
               + (" od's attribution (share of score above 1) |" if has_attr else ""),
               "|---|---|---|---|---|---|" + ("---|" if has_attr else "")]
        js[name] = []
        for k, e in enumerate(eps, 1):
            z = robust_z(feats, valid, e)
            top = z.reindex(z.abs().sort_values(ascending=False).index)[:a.show]
            stand = ", ".join(f"{f} {x:+.0f}" for f, x in top.items())
            row = {"rank": k, "start": when(o.start_timestamp[e[0]]), "end": when(o.finish_timestamp[e[-1]]),
                   "start_epoch": float(o.start_timestamp[e[0]]), "end_epoch": float(o.finish_timestamp[e[-1]]),
                   "windows": len(e), "peak": round(float(o.anomaly_score[e].max()), 3), "stands_out": stand,
                   "reviewed": k <= keep}
            line, cell = f"  {k}. {row['start']} -> {row['end']}  {len(e):3d} windows  peak {row['peak']:.2f}  {stand}", ""
            if has_attr:
                share = attribution_shares(o, e, chans)
                said = ", ".join(f"{c} {x:.0%}" for c, x in share[:a.show].items())
                row |= {"attribution": {c: round(float(x), 3) for c, x in share.items()},
                        "top_agrees": top_agrees(share, top.index[0].rsplit(" ", 1)[0])}
                line += f"\n       od: {said}" + ("" if row["top_agrees"] else "  (top differs)")
                cell = f" {said} |"
            js[name].append(row)
            if k <= keep:
                print(line)
                md.append(f"| {k} | {row['start']} | {row['end']} | {len(e)} | {row['peak']:.2f} | {stand} |{cell}")
        if len(eps) > keep:
            print(f"  ... {len(eps) - keep} more in review.json")
        md.append("")
    if a.episodes_per_week is not None and span:
        c, n = contamination_for(runs, limit)
        if c is None:
            print(f"\nno contamination keeps od under {a.episodes_per_week:g} episodes a week on these files")
        else:
            print(f"\nto have od label to this budget: contamination {c:g} (the top {c:.1%} of each file's windows) "
                  f"gives {n} episode{'s' if n != 1 else ''} here, of the {limit} the budget allows;\n  pin it for the next files with "
                  f"discover.py --values '{{\"contamination\": {c:g}}}' and a new --out and --key, then check it")
    (a.out / "review").mkdir(parents=True, exist_ok=True)
    (a.out / "review" / "review.md").write_text("\n".join(md) + "\n")
    (a.out / "review" / "review.json").write_text(json.dumps(js, indent=1))
    print(f"wrote {a.out}/review/review.md and review.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

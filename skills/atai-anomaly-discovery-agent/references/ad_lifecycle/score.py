#!/usr/bin/env python3
"""Path 2, step 5: score the delivery against the held-back labels. Offline, no API key.

Each output window is paired with the held-back label of its last row (the sidecar row
whose timestamp equals `finish_timestamp`); windows the platform marked invalid (across a
boundary between joined recordings) are left out and counted. Then, at two thresholds —
the trial's own (what the agent's labels used) and one set to a --far false-alarm rate on
the calibration file's scores (known-normal data, delivered for this) — it reports:

  per incident type (the sidecar's `type`, else each recording):
    window detection   the share of post-onset windows over the threshold
    detected           recordings with a sustained crossing: --sustain consecutive windows
                       over the threshold at or after onset (one spike does not count), all
                       within one gap-free piece of the recording
    delay              operating hours from onset to that first sustained crossing, a gap
                       counted as one sample (as serve.py counts it)
    AUROC              the type's anomaly windows against every normal window: threshold-free
  overall:
    the false-alarm rate on normal windows, and the mean window detection over types

The calibrated threshold means --far only on data like the calibration file (validation's
normal-only recordings). If the delivery's own normal windows cross it far more often, the
calibration file is not typical of the delivery's normal operation, and a note says so.

With operating_point.py's state (step 2), it scores once, at the agent's own threshold and
step 2's windows in a row, and then checks the budget: the false alarms the delivery's normal
windows would have rung, a week (or a day), against the one step 2 was set for.

    python score.py --roles roles --out out
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_manifest  # noqa: E402


def pair(roles, out, f, subdir="delivery"):
    """The output (<out>/<subdir>/<file>) joined to its sidecar on the window's last row, invalid windows dropped.
    Each window also gets its last row's gap-free `piece` and `op_ms`, operating time since the
    file's first row with a gap counted as one sample: found in the samples' timestamps, so a
    window dropped for another reason doesn't split a piece."""
    o = pd.read_csv(os.path.join(out, subdir, os.path.basename(f["file"])))
    s = pd.read_csv(os.path.join(roles, f["labels"]), dtype={"type": str}).fillna({"type": ""})
    o["ms"] = (o.finish_timestamp * 1000).round().astype(np.int64)
    s["ms"] = (s.timestamp * 1000).round().astype(np.int64)
    dt = np.diff(s.ms.to_numpy())
    interval = np.median(dt) if len(dt) else 0
    gap = dt > 1.05 * interval
    s["piece"] = np.r_[0, np.cumsum(gap)]
    s["op_ms"] = np.r_[0, np.cumsum(np.where(gap, interval, dt))].astype(np.int64)
    invalid = o.invalid.astype(str).str.lower() == "true"
    j = o[~invalid].merge(s[["ms", "label", "recording", "type", "piece", "op_ms"]], on="ms", how="left")
    return j, int(invalid.sum()), int(j.label.isna().sum())


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def sustained(over, n, pieces=None):
    """Index of the first window that completes n consecutive crossings, or None. With
    `pieces`, the count restarts where the piece changes: no run spans a gap."""
    run = 0
    for i, v in enumerate(over):
        if pieces is not None and i and pieces[i] != pieces[i - 1]:
            run = 0
        run = run + 1 if v else 0
        if run >= n:
            return i
    return None


def evaluate(windows, threshold, sustain, step_ms):
    normal = windows[windows.label == "normal"]
    rows = {}
    for (rec, typ), g in windows[windows.label.notna()].groupby(["recording", "type"], sort=False):
        if not (g.label == "anomaly").any():
            continue
        g = g.sort_values("ms")
        if "op_ms" not in g:                                  # no sidecar timing: one gap-free piece
            g = g.assign(piece=0, op_ms=g.ms)
        onset = g.ms[g.label == "anomaly"].min()
        post = g[g.ms >= onset]
        hit = sustained((post.anomaly_score > threshold).to_numpy(), sustain, post.piece.to_numpy())
        delay = (post.op_ms.iloc[hit] - post.op_ms.iloc[0]) / 3.6e6 if hit is not None else None
        r = rows.setdefault(typ or rec, {"windows": 0, "flagged": 0, "recordings": 0, "detected": 0, "delays": [],
                                         "scores": []})
        r["windows"] += len(post)
        r["flagged"] += int((post.anomaly_score > threshold).sum())
        r["recordings"] += 1
        r["detected"] += hit is not None
        if delay is not None:
            r["delays"].append(float(delay))
        r["scores"].append(post.anomaly_score.to_numpy())
    out = {}
    for k, r in rows.items():
        out[k] = {"window_detection": r["flagged"] / r["windows"], "detected": r["detected"],
                  "recordings": r["recordings"],
                  "median_delay_h": float(np.median(r["delays"])) if r["delays"] else None,
                  "auroc": auroc(np.concatenate(r["scores"]), normal.anomaly_score.to_numpy())}
    fa = int((normal.anomaly_score > threshold).sum())
    return {"threshold": threshold, "by_type": out,
            "false_alarm_rate": fa / max(len(normal), 1), "false_alarms": fa, "normal_windows": len(normal),
            "mean_window_detection": float(np.mean([v["window_detection"] for v in out.values()])) if out else None,
            "macro_auroc": float(np.nanmean([v["auroc"] for v in out.values()])) if out else None}


def pct(rate):
    """A rate as a percentage, without rounding a small one away: 0.01 -> 1%, 0.005 -> 0.5%."""
    return f"{rate * 100:g}%"


def calibration_note(calibrated, far, factor=2, min_alarms=10):
    """A note when the delivery's normal windows cross the calibrated threshold well over --far
    (factor times, and at least min_alarms windows), else None."""
    rate = calibrated["false_alarm_rate"]
    if rate <= factor * far or calibrated["false_alarms"] < min_alarms:
        return None
    return (f"note: the delivery's normal windows cross the calibrated threshold {rate:.2%} of the time, "
            f"not the {pct(far)} it was set for. The calibration file (validation's normal-only recordings) is "
            f"not typical of the delivery's normal operation: check that it covers every operating condition "
            f"the delivery has. Until it does, the calibrated threshold is not a {pct(far)} operating point.")


def show(name, r):
    print(f"\n=== {name}: threshold {r['threshold']:.3f}, {SUSTAIN} windows in a row ===")
    print(f"  {'type':<14} {'window det':>10} {'detected':>9} {'delay h':>8} {'AUROC':>7}")
    for k, v in sorted(r["by_type"].items()):
        d = "—" if v["median_delay_h"] is None else f"{v['median_delay_h']:.2f}"
        print(f"  {k:<14} {v['window_detection']:>10.1%} {v['detected']:>4}/{v['recordings']:<4} {d:>8} {v['auroc']:>7.3f}")
    print(f"  false alarms on normal windows: {r['false_alarm_rate']:.2%} ({r['false_alarms']:,} / {r['normal_windows']:,})")
    if r["mean_window_detection"] is None:
        print("  mean window detection —   macro AUROC —   (no incident in the delivery)")
    else:
        print(f"  mean window detection {r['mean_window_detection']:.1%}   macro AUROC {r['macro_auroc']:.3f}")


SUSTAIN = 3


def main(argv=None):
    global SUSTAIN
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--roles", default="roles")
    ap.add_argument("--out", default="out")
    ap.add_argument("--far", type=float, default=0.01, help="target false-alarm rate for the calibrated threshold")
    ap.add_argument("--windows-in-a-row", "--sustain", dest="sustain", type=int,
                    help="alarm rule applied to the agent's labels, not an agent setting: windows in a row "
                         "that make a detection (default: step 2's, else 3)")
    a = ap.parse_args(argv)
    m = load_manifest(a.roles)
    test = json.load(open(os.path.join(a.out, "test_state.json")))
    trial_thr = float(test["blueprint"]["values"]["threshold"])
    op_file = os.path.join(a.out, "operating_point_state.json")
    op = json.load(open(op_file)) if os.path.exists(op_file) else {}
    a.sustain = a.sustain or op.get("sustain", 3)
    SUSTAIN = a.sustain
    scored, calib, invalid, unmatched = [], [], 0, 0
    for f in m["delivery"]:
        if f.get("calibration") and op.get("blueprint"):
            continue                                  # step 2 ran it; it is not delivered again
        j, inv, um = pair(a.roles, a.out, f)
        invalid, unmatched = invalid + inv, unmatched + um
        (calib if f.get("calibration") else scored).append(j)
    windows = pd.concat(scored, ignore_index=True)
    print(f"delivery: {len(scored)} files, {len(windows):,} windows scored; left out: {invalid:,} invalid, "
          f"{unmatched:,} with no label at finish time")
    results = {"trial": evaluate(windows, trial_thr, a.sustain, m["step_ms"])}
    if op.get("blueprint"):
        show("the agent's own threshold", results["trial"])
        from operating_point import PER, alarms, days
        normal = windows[windows.label == "normal"]
        stride_ms = int(test["blueprint"]["values"]["step_size"]) * m["step_ms"]   # step_ms is the sample period
        n, d = alarms(normal, trial_thr, a.sustain), days(normal, stride_ms)
        results["trial"].update(false_alarm_events=n, normal_days=d)
        if op.get("budget") is not None:
            unit, rate = op["budget_unit"], n / max(d, 1e-9) * PER[op["budget_unit"]]
            held = rate <= op["budget"] + 1e-9
            print(f"\nbudget: {n} false alarm(s) in {d:.1f} days of normal running = {rate:.2f} a {unit}, against "
                  f"{op['budget']:g} a {unit} set on the calibration file: "
                  + ("held" if held else "NOT held: set it on more normal running, or ask for less"))
            results["trial"].update(budget=op["budget"], budget_unit=unit, budget_held=held)
        json.dump(results, open(os.path.join(a.out, "delivery", "scores.json"), "w"), indent=1, default=float)
        return 0
    if calib:
        c = pd.concat(calib, ignore_index=True).anomaly_score.to_numpy()
        thr = float(np.quantile(c, 1 - a.far))
        print(f"calibration: {len(c):,} known-normal windows; {(c > trial_thr).mean():.2%} over the trial's "
              f"threshold; threshold for {pct(a.far)} false alarms = {thr:.3f}")
        results["calibrated"] = evaluate(windows, thr, a.sustain, m["step_ms"])
    show("the trial's threshold", results["trial"])
    if "calibrated" in results:
        show(f"calibrated to {pct(a.far)} false alarms on known-normal data", results["calibrated"])
        results["calibrated"]["target_false_alarm_rate"] = a.far
        if note := calibration_note(results["calibrated"], a.far):
            print("\n" + note)
            results["calibrated"]["note"] = note
    json.dump(results, open(os.path.join(a.out, "delivery", "scores.json"), "w"), indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())

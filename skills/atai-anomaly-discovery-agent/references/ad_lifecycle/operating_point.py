#!/usr/bin/env python3
"""Path 2, step 2: promote the best trial, score known-normal data, and set the operating point
for a false-alarm budget, pinned in the agent.

    python operating_point.py --roles roles --out out --name ad-sample --false-alarms-per-week 1 --windows-in-a-row 3
    python operating_point.py ... --false-alarms-per-day 0.5      # the same budget, counted a day
    python operating_point.py ... --threshold 1.200                # set the threshold yourself

1. Promote the best completed trial across optimize.py's runs (or --trial), as
   promote_and_test.py did, and run it in batch on the role files' calibration file: known-normal
   recordings the detector was not fitted on (validation's normal-only recordings). Its scores are
   what normal running looks like to this detector.
2. Choose, offline, from those scores alone: an alarm is --windows-in-a-row windows in a row over
   the threshold, within one gap-free piece of a recording, and the threshold is the most sensitive
   at which the calibration file would have rung at most the budget. The scan walks down from the
   highest score and stops at the first threshold that breaks the budget: far enough down, the runs
   over a threshold merge into one long alarm per recording, which counts once, so "the lowest that
   fits" would flag almost every window. The windows in a row are an alarm rule, not an AD agent
   setting: the agent labels each window on its own, and whatever reads its labels counts them.
3. Pin it. `predicted_label` comes from the blueprint's threshold unless a session sets its own in
   `values`, and an eval and a package take none. So that the test, the delivery and every later
   session share one threshold, a new blueprint is created from the promoted one's document with
   the chosen threshold, on the same detector: the scores are the same, only the labels move. The
   free trial can't create blueprints: there a 1-trial optimization pins every value of the trial
   with the threshold, on the same files, and its trial is promoted (a refit, the same scores).
4. Check: run the new blueprint on the calibration file and compare with the calibration run: the same
   scores, and every label `anomaly` exactly when the score is over the threshold.

A budget set on a short normal period holds only where the threshold sits in its far tail: on the
TEP sample's full quickstart, 1 a week held on the delivery and 0.5 a day did not. score.py checks
it on the delivery. Every id goes to <out>/operating_point_state.json, so a rerun resumes; to set
another operating point, move it, test_state.json and deliver_state.json aside and rerun steps 2-5
(this, test, deliver, score).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atai_api import (agents, check_auth, deploy, deployment, deployment_ready, derive_blueprint,  # noqa: E402
                       list_trials, load_dotenv, open_session, patient, ready_package, report_anomaly, root, same_deployment,
                       upload_all, upload_file, wait)
from common import base_blueprint, base_values, cache_path, example, load_manifest, log, role_paths, stamp  # noqa: E402
from deliver import TRIAL, download, poll, trial_max_windows  # noqa: E402
from promote_and_test import best, promote  # noqa: E402
from score import pair  # noqa: E402

PER = {"week": 7, "day": 1}   # days in each budget unit
DAY_MS = 86_400_000


def alarms(windows, threshold, sustain):
    """How many alarms these normal windows would ring: runs of `sustain` windows over the
    threshold, counted once each, never across a gap (a recording's gap-free piece) or a
    window the platform left out."""
    n = 0
    for _, g in windows.sort_values("ms").groupby(["recording", "piece"], sort=False):
        run = 0
        for over in (g.anomaly_score > threshold).to_numpy():
            run = run + 1 if over else 0
            n += run == sustain
    return n


def days(windows, stride_ms):
    """Normal running the windows cover: one stride (step_size samples) each."""
    return len(windows) * stride_ms / DAY_MS


def lowest_threshold(windows, budget, sustain, stride_ms, unit="week"):
    """(threshold, alarms allowed, days): the most sensitive threshold at which `windows` ring at
    most `budget` false alarms a `unit`. Candidates are the scores, rounded to 3 decimals; the
    walk goes down from the highest and stops at the first that breaks the budget."""
    d = days(windows, stride_ms)
    allowed = math.floor(budget * d / PER[unit] + 1e-9)
    chosen = None
    for t in np.unique(np.round(windows.anomaly_score.to_numpy(), 3))[::-1]:
        if alarms(windows, t, sustain) > allowed:
            break
        chosen = float(t)
    return (chosen if chosen is not None else float(np.round(windows.anomaly_score.max(), 3))), allowed, d


def choose(windows, sustain, stride_ms, budget=None, unit="week", threshold=None):
    """The threshold for the budget (or the one given), with the table and arithmetic printed."""
    d = days(windows, stride_ms)
    head = (f"\ncalibration: {len(windows):,} known-normal windows over {d:.1f} days; an alarm is {sustain} "
            f"windows in a row over the threshold")
    if threshold is None:
        threshold, allowed, d = lowest_threshold(windows, budget, sustain, stride_ms, unit)
        print(f"{head}; at most {budget:g} false alarm(s) a {unit} = {allowed} in {d:.1f} days")
        if allowed < 1:
            log(f"{budget:g} a {unit} allows no alarm in {d:.1f} days: set to ring none on the calibration file")
        mark = "   <- chosen"
    else:
        print(f"{head}; your threshold {threshold:g}")
        mark = "   <- yours"
    s = windows.anomaly_score.to_numpy()
    print(f"  {'threshold':>10}{'window rate':>12}{'alarms':>8}{'per ' + unit:>9}")
    for t in sorted({*np.quantile(s, [0.90, 0.95, 0.98, 0.99]).round(3), threshold}):
        n = alarms(windows, t, sustain)
        print(f"  {t:>10.3f}{(s > t).mean():>12.2%}{n:>8}{n / d * PER[unit]:>9.2f}" + (mark if t == threshold else ""))
    rung = alarms(windows, threshold, sustain)
    if mark == "   <- chosen":
        span = d / PER[unit]
        print(f"\nbudget -> threshold: {budget:g} false alarm(s) a {unit} over the calibration file's {span:.1f} "
              f"{unit}s = {budget * span:.1f}, so at most {allowed} alarm(s);\n"
              f"  the lowest threshold at which it rings no more than {allowed} is {threshold:g} (it rings {rung});\n"
              f"  pinned as the blueprint's values.threshold = {threshold:g}")
    else:
        print(f"\nthreshold: {threshold:g}, set by you (the calibration file would ring {rung} alarm(s) at it); "
              f"pinned as the blueprint's values.threshold = {threshold:g}")
    return threshold


def batch_run(run, blueprint_id, label, src, dst, ts_col, save, name):
    """One batch session of `blueprint_id` over `src`, downloaded to `dst` (resume: kept ids)."""
    if os.path.exists(dst):
        return dst
    if "deployment" not in run:
        ready_package(run, blueprint_id, f"{name} {label}", save, log)
        run["deployment"] = deploy(run["package"], "batch")["id"]
        save()
        log(f"{label}: batch deployment {run['deployment']}")
        deployment_ready(run["deployment"])
    if "session" not in run:
        fid = upload_file(src, f"{name}-{os.path.basename(src)[:-4]}-{label}-{stamp()}.csv")["file_id"]
        run["session"] = open_session(run["deployment"], fid)["id"]
        save()
        log(f"{label}: session {run['session']} on {os.path.basename(src)}")
    status = poll(run["session"])
    if not download(run["session"], dst, src, ts_col):
        run.pop("session")
        save()
        sys.exit(f"{label}: session ended {status} with no complete output: rerun to retry")
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--roles", default="roles")
    ap.add_argument("--out", default="out")
    ap.add_argument("--name", default="ad")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--false-alarms-per-week", dest="per_week", type=float, metavar="N",
                     help="choose the threshold: at most N false alarms a week on normal running (default 1)")
    how.add_argument("--false-alarms-per-day", dest="per_day", type=float, metavar="N",
                     help="the same, counted a day")
    how.add_argument("--threshold", type=float, metavar="X", help="set the threshold yourself")
    ap.add_argument("--windows-in-a-row", dest="sustain", type=int, default=3, metavar="N",
                    help="alarm rule, not an AD agent setting: windows labelled anomaly in a row that ring an "
                         "alarm (default 3). Applied where the labels are read")
    ap.add_argument("--trial", help="promote this trial instead of the best")
    ap.add_argument("--no-check", action="store_true", help="promote only; no check run")
    a = ap.parse_args(argv)
    load_dotenv()
    check_auth(log)
    m = load_manifest(a.roles)
    cal = [f for f in m["delivery"] if f.get("calibration")]
    if not cal:
        sys.exit(f"{a.roles}/manifest.json has no calibration file: build the role files with "
                 f"atai-anomaly-discovery-agent-data-prep, which writes one")
    cal = cal[0]
    src = os.path.join(a.roles, cal["file"])
    sf = os.path.join(a.out, "operating_point_state.json")
    state = json.load(open(sf)) if os.path.exists(sf) else {}
    if not same_deployment(state):
        sys.exit(f"{sf} is from {state['endpoint']}, a different deployment from {root()}: move it aside")
    state["endpoint"] = root()

    def save():
        json.dump(state, open(sf, "w"), indent=1)

    # 1. promote the best trial, score the calibration file
    if "source" not in state:
        run, trial = best(a.out)
        if a.trial:
            trial = next(t for t in list_trials(run["optimization"]) if t["id"] == a.trial)
        state["source"] = promote(run, trial, a.name)
        state["source"]["optimization"] = run["optimization"]
        save()
        log(f"promoted {trial['id']} -> {state['source']['key']} ({state['source']['id']})")
    src_bp = state["source"]
    v = src_bp["values"]
    if deployment(root()) == TRIAL:
        with open(src) as fh:
            rows = sum(1 for _ in fh) - 1
        if (rows - v["window_size"]) // v["step_size"] + 1 > trial_max_windows(len(m["channels"])):
            log(f"{cal['file']} is long for one free-trial session (2-hour cap); if it stops, use a shorter calibration file")
    cdir = os.path.join(a.out, "calibration")
    os.makedirs(cdir, exist_ok=True)
    base = os.path.basename(cal["file"])
    batch_run(state.setdefault("calibration_run", {}), src_bp["id"], "calibration", src,
              os.path.join(cdir, base), m["timestamp_column"], save, a.name)
    windows, invalid, unmatched = pair(a.roles, a.out, cal, subdir="calibration")
    windows = windows[windows.label == "normal"]
    log(f"calibration: {len(windows):,} known-normal windows scored ({invalid} invalid, across gaps); "
        f"{(windows.anomaly_score > v['threshold']).mean():.2%} over the trial's {v['threshold']}")

    # 2. choose
    unit, budget = ("day", a.per_day) if a.per_day is not None else ("week", a.per_week or 1.0)
    stride_ms = v["step_size"] * m["step_ms"]              # the manifest's step_ms is the sample period
    threshold = choose(windows, a.sustain, stride_ms, None if a.threshold is not None else budget, unit, a.threshold)
    chosen = {"threshold": threshold, "sustain": a.sustain, "budget_unit": unit,
              "budget": None if a.threshold is not None else budget}
    if any(k in state and state[k] != val for k, val in chosen.items()):
        sys.exit(f"{sf} is for threshold {state['threshold']}, {state['sustain']} in a row: to set another, move it, "
                 f"test_state.json and deliver_state.json in {a.out}/ aside, then rerun steps 2-5")
    state.update(chosen)
    save()

    # 3. pin it: the promoted document at the threshold, or a 1-trial refit where creating is refused
    if "blueprint" not in state and "optimization" not in state:
        made = derive_blueprint(src_bp["id"], {"threshold": threshold}, f"{src_bp['key']}-t{threshold:g}".replace(".", "p"),
                                f"{a.name} threshold {threshold:g}", log)
        if made:
            state["blueprint"] = {**src_bp, **made, "values": {**v, "threshold": threshold}}
            save()
    if "blueprint" not in state and "optimization" not in state:
        lib, val = role_paths(a.roles, m, "library"), role_paths(a.roles, m, "validation")
        ids = upload_all(lib + val, a.roles, cache_path(a.out), prefix=a.name, log=log)
        copy = base_blueprint(a.out, None, f"{a.name}-base", log=log)
        pinned = {k: x for k, x in v.items() if k != "n_neighbors"} | {"threshold": threshold}
        state["optimization"] = patient(
            agents().optimizations.create, copy["id"], objective=None, primary="anomaly.macro_f1",
            name=f"{a.name} operating point {threshold} {stamp()}", max_trials=1,
            overrides={"values": {**base_values(m), **pinned, "output_score": True}},
            search_space={"parameters": {"n_neighbors": {   # the space can't be empty: k, its one value
                "kind": "value", "spec": {"type": "categorical", "values": [v["n_neighbors"]]}}}},
            training_examples=[example(os.path.basename(p), ids[p], training=True) for p in lib],
            validation_examples=[example(os.path.basename(p), ids[p]) for p in val])["id"]
        state["pinned"] = pinned
        save()
        log(f"optimization {state['optimization']}: 1 trial, {src_bp['key']}'s values at threshold {threshold}")
    if "blueprint" not in state:
        opt = wait(agents().optimizations.get, state["optimization"], log=log)
        trial = next((t for t in list_trials(state["optimization"]) if t["status"] == "completed"), None)
        if opt["status"] != "completed" or not trial:
            sys.exit(f"{state['optimization']} is {opt['status']}: no completed trial")
        r = report_anomaly(trial["metrics_report"])
        log(f"{trial['id']}: validation macro-F1 {r['macro_f1']:.4f}, recall {r['recall']:.3f}, "
            f"precision {r['precision']:.3f}")
        state["blueprint"] = promote({"optimization": state["optimization"], "pinned": state["pinned"]}, trial, a.name)
        save()
        log(f"promoted {trial['id']} -> {state['blueprint']['key']} ({state['blueprint']['id']})")
    bp = state["blueprint"]
    print(f"\noperating point: threshold {threshold}, {a.sustain} windows in a row; blueprint {bp['key']} ({bp['id']})")
    print(f"  in the blueprint: values.threshold = {threshold}: every window scored over it is labelled anomaly")
    print(f"  not in the blueprint, not an AD agent setting: {a.sustain} windows in a row, counted where the labels "
          f"are read (score.py and serve.py read it from {os.path.basename(sf)})")
    if a.no_check:
        return 0

    # 4. check
    dst = os.path.join(cdir, base[:-4] + "-check.csv")
    batch_run(state.setdefault("check_run", {}), bp["id"], "check", src, dst, m["timestamp_column"], save, a.name)
    old = pd.read_csv(os.path.join(cdir, base)).set_index("finish_timestamp")
    new = pd.read_csv(dst).set_index("finish_timestamp")
    ok = new.invalid.astype(str).str.lower() != "true"
    diff = (new.anomaly_score[ok] - old.anomaly_score.reindex(new.index)[ok]).abs()
    wrong = int(((new.predicted_label[ok] == "anomaly") != (new.anomaly_score[ok] > threshold)).sum())
    same = "identical to the calibration run's" if diff.max() == 0 else f"within {diff.max():.1e} of the calibration run's"
    print(f"check on {base}: {int(ok.sum()):,} windows; scores {same}; "
          f"{int((new.predicted_label[ok] == 'anomaly').sum())} labelled anomaly; "
          f"{wrong} labels disagree with score > threshold")
    print(f"\nnext: python promote_and_test.py --roles {a.roles} --out {a.out} --name {a.name}")
    return 1 if wrong or set(new.index) != set(old.index) else 0


if __name__ == "__main__":
    sys.exit(main())

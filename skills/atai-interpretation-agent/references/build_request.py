#!/usr/bin/env python3
"""Build one Interpretation Agent request from CSVs and a context file, and check it.

    python build_request.py --window sample_data/ahu1_window.csv \
        --reference normal=sample_data/ahu1_reference.csv \
        --context sample_data/ahu1_context.json --state anomaly \
        --contributing logic__real_value__fan_exahust_air,logic__real_value__fan_fresh_air \
        --id ahu1_ep1 --out out/requests/ahu1_ep1.json

- `--window`: the detection's rows, a timestamp column and one column per channel.
- `--reference STATE=CSV`: an example of a state (repeatable); the one named by
  `--background` (default: the only reference given) is what the window stands out from.
- `--context`: JSON with `sensor_metadata` (per channel: `measures`, `units`, optional
  `placement`, `description`) and `state_definitions` (per state: `definition`, optional `label`).
- Timestamps go out in epoch milliseconds; seconds are converted (`--time-unit`, default auto).

The request is checked against the rules the platform applies (every object refuses unknown
fields; the predicted state, every reference and the background must be defined states; the
background must have a reference; contributing channels must be window channels; confidence
in [0, 1]) before anything is sent. Local, no API key.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

BODY = {"request", "max_wait_time_sec", "max_new_tokens", "temperature"}
DOCUMENT = {"id", "origin", "detection", "context"}
DETECTION = {"predicted_state", "confidence", "window", "evidence_timestamps", "contributing_channels",
             "window_selection"}
CONTEXT = {"sensor_metadata", "state_definitions", "references", "background_state"}
STATE = {"label", "definition"}
CHANNEL = {"measures", "units", "placement", "description"}
RECORDS = {"format", "schema", "timestamps", "data"}
SECONDS_BELOW = 1e11          # an epoch under this is in seconds (1e11 s is the year 5138)


def records(frame: pd.DataFrame, timestamp_col: str = "timestamp", channels: list[str] | None = None,
            time_unit: str = "auto") -> dict:
    """Rows as the platform's columnar records: timestamps in epoch ms, one f32 array per channel."""
    if timestamp_col not in frame:
        raise SystemExit(f"no `{timestamp_col}` column (columns: {', '.join(frame.columns[:8])} …)")
    channels = channels or [c for c in frame.columns if c != timestamp_col]
    missing = [c for c in channels if c not in frame]
    if missing:
        raise SystemExit(f"channels not in the file: {', '.join(missing)}")
    t = frame[timestamp_col].astype(float)
    unit = time_unit if time_unit != "auto" else ("s" if t.abs().max() < SECONDS_BELOW else "ms")
    ms = (t * 1000 if unit == "s" else t).round().astype("int64")
    data = {}
    for c in channels:
        v = frame[c].astype(float)
        if v.isna().any():
            raise SystemExit(f"`{c}` has {int(v.isna().sum())} empty values: fill or drop those rows first")
        data[c] = [round(float(x), 4) for x in v]
    return {"format": "columnar",
            "schema": {"timestamp": {"name": "time", "ty": "epoch_ms"},
                       "variates": [{"name": c, "dtype": "f32"} for c in channels]},
            "timestamps": [int(x) for x in ms], "data": data}


def build(window: dict, context: dict, state: str, references: dict[str, dict] | None = None,
          background: str | None = None, contributing: list[str] | None = None,
          confidence: float | None = None, request_id: str | None = None) -> dict:
    """The body of one POST /agents/sessions/{id}/query."""
    references = references or {}
    if background is None and len(references) == 1:
        background = next(iter(references))
    detection = {"predicted_state": state, "window": window}
    if confidence is not None:
        detection["confidence"] = confidence
    if contributing:
        detection["contributing_channels"] = contributing
    ctx = {k: v for k, v in context.items() if k in ("sensor_metadata", "state_definitions")}
    if references:
        ctx["references"] = references
    if background or context.get("background_state"):
        ctx["background_state"] = background or context["background_state"]
    doc = {"detection": detection, "context": ctx}
    if request_id:
        doc = {"id": request_id, **doc}
    return {"request": doc}


def _extra(obj: dict, allowed: set, where: str) -> list[str]:
    return [f"{where}: unknown field `{k}` (the platform refuses it)" for k in obj if k not in allowed]


def _records(rec, where: str) -> tuple[list[str], list[str]]:
    """Errors in a records object, and its channels."""
    if not isinstance(rec, dict):
        return [f"{where}: not an object"], []
    errs = _extra(rec, RECORDS, where)
    if rec.get("format") != "columnar":
        errs.append(f"{where}: `format` must be \"columnar\"")
    schema = rec.get("schema") or {}
    if (schema.get("timestamp") or {}).get("ty") != "epoch_ms":
        errs.append(f"{where}: `schema.timestamp.ty` must be \"epoch_ms\"")
    chans = [v.get("name") for v in schema.get("variates", [])]
    ts, data = rec.get("timestamps", []), rec.get("data", {})
    if not ts:
        errs.append(f"{where}: no timestamps")
    elif min(ts) < SECONDS_BELOW:
        errs.append(f"{where}: timestamps look like seconds ({ts[0]}); they must be epoch milliseconds")
    elif any(b <= a for a, b in zip(ts, ts[1:])):
        errs.append(f"{where}: timestamps must increase")
    for c in chans:
        vals = data.get(c)
        if vals is None:
            errs.append(f"{where}: no data for `{c}`")
        elif len(vals) != len(ts):
            errs.append(f"{where}: `{c}` has {len(vals)} values for {len(ts)} timestamps")
        elif any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in vals):
            errs.append(f"{where}: `{c}` has an empty or non-finite value")
    errs += [f"{where}: data for `{c}`, which the schema doesn't list" for c in data if c not in chans]
    return errs, chans


def check(body: dict) -> tuple[list[str], list[str]]:
    """(errors the platform would refuse, warnings about what the agent will make of it)."""
    errs, warns = _extra(body, BODY, "body"), []
    doc = body.get("request")
    if not isinstance(doc, dict):
        return errs + ["body: no `request` object"], warns
    errs += _extra(doc, DOCUMENT, "request")
    det, ctx = doc.get("detection") or {}, doc.get("context") or {}
    errs += _extra(det, DETECTION, "detection") + _extra(ctx, CONTEXT, "context")
    defs = ctx.get("state_definitions") or {}
    if not defs:
        errs.append("context: `state_definitions` is required")
    for name, d in defs.items():
        errs += _extra(d, STATE, f"state `{name}`")
        if not d.get("definition"):
            errs.append(f"state `{name}`: `definition` is required")
    state = det.get("predicted_state")
    if not state:
        errs.append("detection: `predicted_state` is required")
    elif state not in defs:
        errs.append(f"detection: predicted state `{state}` is not a defined state ({', '.join(defs)})")
    if "window" not in det:
        errs.append("detection: `window` is required")
        win_chans = []
    else:
        e, win_chans = _records(det["window"], "window")
        errs += e
    conf = det.get("confidence")
    if conf is not None and not 0 <= conf <= 1:
        errs.append(f"detection: confidence {conf} is not within [0, 1]")
    for c in det.get("contributing_channels", []):
        if c not in win_chans:
            errs.append(f"detection: contributing channel `{c}` is not a window channel")
    ts = (det.get("window") or {}).get("timestamps") or []
    for t in det.get("evidence_timestamps", []):
        if ts and not ts[0] <= t <= ts[-1]:
            errs.append(f"detection: evidence timestamp {t} is outside the window")
    refs = ctx.get("references") or {}
    for name, rec in refs.items():
        if name not in defs:
            errs.append(f"references: `{name}` is not a defined state")
        e, ref_chans = _records(rec, f"reference `{name}`")
        errs += e
        lacking = [c for c in win_chans if c not in ref_chans]
        if lacking:
            warns.append(f"reference `{name}` lacks {len(lacking)} window channel(s) ({', '.join(lacking[:3])}…): "
                         "the agent can't compare those")
    bg = ctx.get("background_state")
    if bg is not None:
        if bg not in defs:
            errs.append(f"context: background state `{bg}` is not a defined state")
        elif bg not in refs:
            errs.append(f"context: background state `{bg}` has no reference")
    meta = ctx.get("sensor_metadata") or {}
    for c, m in meta.items():
        errs += _extra(m, CHANNEL, f"sensor_metadata `{c}`")
        errs += [f"sensor_metadata `{c}`: `{k}` is required" for k in ("measures", "units") if not m.get(k)]
    undocumented = [c for c in win_chans if c not in meta]
    if undocumented:
        warns.append(f"{len(undocumented)} window channel(s) have no sensor_metadata ({', '.join(undocumented[:3])}…)")
    if not refs:
        warns.append("no reference: the agent has nothing to measure the window against")
    if not det.get("contributing_channels"):
        warns.append("no contributing_channels: the agent has to find what matters among "
                     f"{len(win_chans)} channels on its own")
    return errs, warns


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window", type=Path, required=True)
    ap.add_argument("--reference", action="append", default=[], metavar="STATE=CSV")
    ap.add_argument("--context", type=Path, required=True)
    ap.add_argument("--state", required=True, help="the predicted state, one of the context's")
    ap.add_argument("--background", help="the state the window stands out from (default: the only reference)")
    ap.add_argument("--contributing", help="comma-separated channels the detection rests on")
    ap.add_argument("--channels", help="comma-separated channels to send (default: every column)")
    ap.add_argument("--confidence", type=float)
    ap.add_argument("--id")
    ap.add_argument("--timestamp-col", default="timestamp")
    ap.add_argument("--time-unit", choices=["auto", "s", "ms"], default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    chans = args.channels.split(",") if args.channels else None
    window = records(pd.read_csv(args.window), args.timestamp_col, chans, args.time_unit)
    refs = {}
    for spec in args.reference:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--reference {spec}: expected STATE=CSV")
        refs[name] = records(pd.read_csv(path), args.timestamp_col, list(window["data"]), args.time_unit)
    body = build(window, json.loads(args.context.read_text()), args.state, refs, args.background,
                 args.contributing.split(",") if args.contributing else None, args.confidence, args.id)
    errs, warns = check(body)
    for w in warns:
        print(f"  note: {w}")
    if errs:
        for e in errs:
            print(f"  ERROR {e}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(body))
    n = len(window["timestamps"])
    print(f"wrote {args.out}: {n} rows x {len(window['data'])} channels, "
          f"{len(refs)} reference(s), {args.out.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Run the State Discovery agent (`sd`) over CSV files: one batch session, all files together.

    python discover.py --files sample_data/*.csv --window 256
    python discover.py --files a.csv b.csv --window 256 --embeddings     # also keep the Omega embeddings
    python discover.py --files a.csv b.csv --window 256 --values '{"merge_threshold": 0.3}' --out out-fine --key sd-fine

Agent Lifecycle 2.0, every object in one project:
  1. project       `--project` (reused if one by that name exists)
  2. blueprint     a copy of `sd` with these values: the timestamp column, the channels (default:
                   every column but the timestamp), window_size, step_size (default: the window),
                   and any `--values` JSON. The rest is sd's default
  3. package       the copy, its encoder resolved once
  4. deployment    kind `batch`
  5. session       ONE over every file: sd fits once on all it is given, so a state id means the
                   same in every file. A session per file would name its own states each time
No label is sent. Ids go to <out>/discover_state.json, so a rerun resumes; other input files get a
new session. sd returns one output per file without naming the file, so each is matched to its
input by its window times. Writes <out>/discover/states.csv:
  file, start_timestamp, finish_timestamp, state_id, invalid
and with --embeddings, <out>/embeddings.npz: 768 numbers per valid window and channel, in the
order of the valid rows of states.csv.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from archetypeai import ApiError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sd_api  # noqa: E402


def log(msg: str) -> None:
    print(f"{datetime.datetime.now():%H:%M:%S} {msg}", flush=True)


def build_values(headers: list[list[str]], timestamp_col: str, channels: str | None, window: int,
                 step: int | None, extra: dict, embeddings: bool = False) -> dict:
    """The copy's `overrides.values`. Every file needs the same channels."""
    chans = [c.strip() for c in channels.split(",")] if channels else [c for c in headers[0] if c != timestamp_col]
    if not channels and any(set(h) != set(headers[0]) for h in headers):
        raise SystemExit("the inputs have different columns: name the shared ones with --channels")
    for h in headers:
        if timestamp_col not in h:
            raise SystemExit(f"no column {timestamp_col!r} in an input (columns: {h[:10]})")
        missing = [c for c in chans if c not in h]
        if missing:
            raise SystemExit(f"channels not in every input: {missing}")
    if not 16 <= window <= 1024:
        raise SystemExit(f"--window {window}: sd's encoder takes 16 to 1,024 samples")
    return {"timestamp_column": timestamp_col, "data_columns": chans, "window_size": window,
            "step_size": step or window, **extra, **({"output_embeddings": True} if embeddings else {})}


def window_starts(path: Path, values: dict) -> np.ndarray:
    """The start time of every window sd cuts from a file."""
    ts = pd.read_csv(path, usecols=[values["timestamp_column"]])[values["timestamp_column"]].to_numpy(dtype=float)
    w, s = values["window_size"], values["step_size"]
    return ts[np.arange((len(ts) - w) // s + 1) * s] if len(ts) >= w else ts[:0]


def same_times(a: np.ndarray, b: np.ndarray) -> bool:
    return len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-3)


def check_inputs(starts: dict[str, np.ndarray]) -> None:
    names = list(starts)
    for i, a in enumerate(names):
        if not len(starts[a]):
            raise SystemExit(f"{a} is shorter than one window")
        for b in names[i + 1:]:
            if same_times(starts[a], starts[b]):
                raise SystemExit(f"{a} and {b} have the same window times, and sd's outputs don't name their file: "
                                 "shift one file's timestamps, e.g. by a day")


def match_outputs(outputs: list[pd.DataFrame], starts: dict[str, np.ndarray]) -> tuple[pd.DataFrame, str]:
    """One table over all files, in input order, and '' or what is missing from it."""
    found = {}
    for o in outputs:
        for name, want in starts.items():
            if name not in found and same_times(o.start_timestamp.to_numpy(dtype=float), want):
                found[name] = o.assign(file=name)
                break
    missing = [n for n in starts if n not in found]
    if missing:
        return pd.DataFrame(), f"no complete output for {', '.join(missing)} ({len(outputs)} outputs so far)"
    return pd.concat([found[n] for n in starts], ignore_index=True), ""


def is_valid(table: pd.DataFrame) -> np.ndarray:
    return ~table.invalid.astype(str).str.lower().eq("true").to_numpy()


def save_embeddings(path: Path, table: pd.DataFrame, channels: list[str]) -> None:
    ok = table[is_valid(table)]
    x = np.stack([np.stack([np.array(json.loads(v), dtype=np.float32) for v in ok[f"embedding_{c}"]])
                  for c in channels], axis=1)
    np.savez_compressed(path, embeddings=x, channels=channels)
    log(f"embeddings {x.shape} -> {path}")


def fingerprint(files: list[Path]) -> list[list[str]]:
    return [[f.name, hashlib.md5(f.read_bytes()).hexdigest()] for f in files]


def setup(st: dict, state_path: Path, project: str, key: str, values: dict) -> None:
    """Project, blueprint copy, package and deployment: made once, reused after."""
    agents = sd_api.agents()
    if st.get("endpoint") and st["endpoint"] != sd_api.root():
        raise SystemExit(f"{state_path} is for {st['endpoint']}; use another --out for {sd_api.root()}")
    if st.get("values") and st["values"] != values:
        raise SystemExit(f"{state_path} was made with other values ({json.dumps(st['values'])[:200]}…); "
                         "use another --out and --key, or delete the old objects with cleanup.py")
    st["endpoint"] = sd_api.root()

    def save():
        state_path.write_text(json.dumps(st, indent=1))
    if "project" not in st:
        st["project"] = sd_api.find_project(project) or sd_api.client().projects.create(project, "State Discovery")["id"]
        save()
    log(f"project    {st['project']} ({project})")
    if "blueprint" not in st:
        if sd_api.find_blueprint(st["project"], key):
            raise SystemExit(f"blueprint key {key!r} already exists in the project; pick another --key")
        st["blueprint"] = agents.blueprints.copy("sd", st["project"], key, overrides={"values": values})["id"]
        st["values"] = values
        save()
    log(f"blueprint  {st['blueprint']} ({key}: a copy of sd, window {values['window_size']}, step {values['step_size']})")
    if "package" not in st:
        st["package"] = agents.packages.create(st["blueprint"], name=key)["id"]
        save()
    sd_api.wait(agents.packages.get, st["package"], {"ready"}, label=f"package    {st['package']}")
    if "deployment" not in st:
        st["deployment"] = agents.deployments.create(st["package"], kind="batch")["id"]
        save()
    sd_api.wait(agents.deployments.get, st["deployment"], {"ready"}, label=f"deployment {st['deployment']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--files", nargs="+", type=Path, required=True, help="prepared CSV files, read together")
    ap.add_argument("--window", type=int, required=True, help="window_size in rows (16-1,024)")
    ap.add_argument("--step", type=int, help="step_size in rows (default: the window, no overlap)")
    ap.add_argument("--timestamp-col", default="timestamp")
    ap.add_argument("--channels", help="comma-separated (default: every column but the timestamp)")
    ap.add_argument("--values", default="{}", help="more sd values as JSON, e.g. '{\"merge_threshold\": 0.3}'")
    ap.add_argument("--embeddings", action="store_true", help="also return the Omega embeddings (for map.py)")
    ap.add_argument("--project", default="State Discovery")
    ap.add_argument("--key", default="sd-discovery", help="the copy's blueprint key, unique in the project")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--timeout-h", type=float, default=3, help="how long to wait for the session")
    ap.add_argument("--rerun", action="store_true", help="a new session even where an output exists")
    a = ap.parse_args(argv)

    for f in a.files:
        if not f.exists():
            raise SystemExit(f"{f} not found")
    if len({f.stem for f in a.files}) != len(a.files):
        raise SystemExit("two input files have the same name: rename one")
    values = build_values([list(pd.read_csv(f, nrows=0).columns) for f in a.files], a.timestamp_col, a.channels,
                          a.window, a.step, json.loads(a.values), a.embeddings)
    starts = {f.stem: window_starts(f, values) for f in a.files}
    check_inputs(starts)
    a.out.mkdir(parents=True, exist_ok=True)
    state_path, out = a.out / "discover_state.json", a.out / "discover" / "states.csv"
    st = json.loads(state_path.read_text()) if state_path.exists() else {}
    setup(st, state_path, a.project, a.key, values)
    run, inputs = st.get("run", {}), fingerprint(a.files)

    def save():
        state_path.write_text(json.dumps(st, indent=1))
    fresh = a.rerun or run.get("inputs") != inputs
    if not fresh and run.get("status") == "completed" and out.exists():
        log(f"{out} already there (--rerun to redo)")
        return 0
    if fresh or run.get("status") in {*sd_api.TERMINAL_BAD, "incomplete"}:
        if run.get("session"):
            sd_api.end_session(run["session"])                 # the one it replaces
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ids = [sd_api.upload(f, f"{a.key}-{f.stem}-{stamp}.csv") for f in a.files]
        run = st["run"] = {"session": sd_api.agents().sessions.create(st["deployment"], source=ids)["id"],
                           "file_ids": ids, "inputs": inputs}
        save()
        log(f"uploaded {len(ids)} file(s), one session over all: {run['session']}")
    t0 = time.time()
    try:
        sd_api.wait(sd_api.agents().sessions.get, run["session"], {"completed"}, every_s=10,
                    timeout_s=int(a.timeout_h * 3600), label=f"session    {run['session']}")
    except SystemExit:                                         # failed: a rerun starts a new one; still going: resumes it
        status = sd_api.status_of(sd_api.agents().sessions.get, run["session"])
        if status is None or status in sd_api.TERMINAL_BAD:
            run["status"] = status or "failed"
            save()
        raise
    for _ in range(40):                                        # a completed session can still be writing its output
        bodies = [b for b in sd_api.download_results(run["session"]) if b.strip()]
        table, problem = match_outputs([pd.read_csv(io.BytesIO(b)) for b in bodies], starts)
        if not problem:
            break
        time.sleep(15)
    run["status"] = "incomplete" if problem else "completed"
    save()
    if problem:
        log(f"output incomplete after 10 min: {problem}; rerun to start a new session")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    if values.get("output_embeddings"):
        save_embeddings(a.out / "embeddings.npz", table, values["data_columns"])
    table[["file", "start_timestamp", "finish_timestamp", "state_id", "invalid"]].to_csv(out, index=False)
    (a.out / "discover" / "inputs.json").write_text(json.dumps(
        {"files": {f.stem: str(f.resolve()) for f in a.files}, "values": values}, indent=1))
    ok = is_valid(table)
    log(f"{len(table)} windows in {len(a.files)} file(s), {int((~ok).sum())} invalid, "
        f"{table.state_id[ok].nunique()} states; {time.time() - t0:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ApiError as e:
        raise SystemExit(f"the platform refused: {e}")

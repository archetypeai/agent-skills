"""Fine-tuning an Omega head and running it, on the official Archetype AI python client
(https://github.com/archetypeai/python-client).

The client has no fine-tuning or batch methods yet, so these calls go through its
requests_get / requests_post, which add the headers and the retries:

    fine-tuning   POST /fine-tuning/jobs (model "omega", method "head"), GET .../{id},
                  .../{id}/logs|checkpoints, POST .../{id}/cancel
    batch         POST /batch/jobs (pipeline_key "machine-state-classification"),
                  GET .../{id}, .../{id}/events|outputs

Reads ATAI_API_KEY and ATAI_API_ENDPOINT from the environment, then from the
nearest .env (the environment wins). The endpoint may be the bare root or end in /api.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from archetypeai import ApiError, ArchetypeAI
from dotenv import find_dotenv, load_dotenv

FT_TERMINAL = {"SUCCEEDED", "COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}
BATCH_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}
PIPELINE = "machine-state-classification"


# ---------------------------------------------------------------- client

def api_base(endpoint: str) -> str:
    """{root}/api for any accepted endpoint form: bare root, /api, or a legacy /vX.Y."""
    e = endpoint.strip().rstrip("/")
    e = re.sub(r"/v[0-9]+(\.[0-9]+)*$", "", e)
    e = re.sub(r"/api$", "", e)
    return e + "/api"


@functools.cache
def client() -> ArchetypeAI:
    load_dotenv(find_dotenv(usecwd=True))
    key, endpoint = os.environ.get("ATAI_API_KEY"), os.environ.get("ATAI_API_ENDPOINT")
    if not key or not endpoint:
        sys.exit("set ATAI_API_KEY and ATAI_API_ENDPOINT (see .env.example)")
    return ArchetypeAI(key, api_endpoint=api_base(endpoint), client="agent_skills")


def get(path: str, params: dict | None = None) -> dict:
    return client().requests_get(client().api_endpoint + path, params=params or {})


def post(path: str, body: dict | None = None) -> dict:
    """POST once: a repeated create would start a second job, so it isn't marked idempotent."""
    return client().requests_post(client().api_endpoint + path,
                                  data_payload=json.dumps(body) if body is not None else b"",
                                  additional_headers={"Content-Type": "application/json"})


def list_all(path: str, get=get, limit: int = 100) -> list:
    """Every item of a cursor-paginated list, oldest first.

    Platform 2.0 lists are {data, has_more, next_cursor}, newest first; the next
    (older) page is `after=<next_cursor>`. `offset` is ignored and there is no total.
    """
    items: list = []
    after = None
    while True:
        page = get(path, {"limit": limit, **({"after": after} if after else {})})
        items.extend(page.get("data") or [])
        after = page.get("next_cursor")
        if not page.get("has_more") or not after:
            break
    return list(reversed(items))


# ---------------------------------------------------------------- files

def upload_name(path: str | Path, prefix: str = "omega") -> str:
    """A content-addressed file name. file_id IS the name, in an org-wide namespace,
    so a fixed name would replace the file an earlier or running job points at."""
    p = Path(path)
    digest = hashlib.sha1(p.read_bytes()).hexdigest()[:8]
    return f"{prefix}_{p.stem}_{digest}{p.suffix}"


def uploaded(name: str) -> bool:
    try:
        return bool(client().files.get_metadata(file_id=name).get("is_valid"))
    except ApiError as e:
        if e.status_code == 404:
            return False
        raise


def upload(path: str | Path, name: str | None = None) -> str:
    """Upload a file under a content-addressed name; return its file_id (= that name).

    A name that is already there has this content, so it is reused. Sending it again would
    replace the stored copy, and a job still in the queue would fail to read it.
    """
    name = name or upload_name(path)
    if uploaded(name):
        return name
    with tempfile.TemporaryDirectory() as d:  # the client names the file after its path
        copy = shutil.copyfile(path, Path(d) / name)
        return client().files.local.upload(str(copy))["file_id"]


def fetch_ref(ref: str) -> str:
    """Download a batch output. A ref is a root path (`/api/files/fil_…/content`):
    strip its /api so it isn't doubled on the endpoint."""
    return client().requests_download(client().api_endpoint + ref_path(ref)).text


def ref_path(ref: str) -> str:
    return re.sub(r"^/(api|v[0-9]+(\.[0-9]+)*)(?=/)", "", ref)


# ---------------------------------------------------------------- data layout

def class_files(root: str | Path, split: str) -> list[tuple[Path, str]]:
    """(csv, class) for <root>/<split>/<class>/*.csv, sorted."""
    d = Path(root) / split
    if not d.is_dir():
        sys.exit(f"missing {d}/<class>/*.csv")
    out = [(p, c.name) for c in sorted(d.iterdir()) if c.is_dir() for p in sorted(c.glob("*.csv"))]
    if not out:
        sys.exit(f"no CSVs under {d}/<class>/")
    return out


def data_columns(csv_path: str | Path, timestamp_column: str = "timestamp") -> list[str]:
    with open(csv_path) as f:
        return [c for c in next(csv.reader(f)) if c != timestamp_column]


# ---------------------------------------------------------------- fine-tuning

def n_shot_file(file_id: str, label: str) -> dict:
    """An Omega training/validation file: one class per file, the class in `label`."""
    return {"type": "n_shot", "file_id": file_id, "label": label, "format": "csv"}


def head_body(train: list[tuple[str, str]], val: list[tuple[str, str]], name: str, columns: list[str],
              *, window: int = 128, step: int = 4, n_epochs=30, batch_size=32, seed=None) -> dict:
    """POST /fine-tuning/jobs body for a head on frozen Omega. `train`/`val` are
    (file_id, class) pairs. The request names no Omega version: the platform uses its
    default and reports it as the job's `base_model_tag`."""
    body = {
        "model": "omega",
        "name": name,
        "method": {"type": "head", "head": {
            "hyperparameters": {"batch_size": batch_size, "n_epochs": n_epochs},
            "reader": {"window_size": window, "step_size": step, "data_columns": columns},
        }},
        "training_files": [n_shot_file(f, c) for f, c in train],
        "validation_files": [n_shot_file(f, c) for f, c in val],
    }
    if seed is not None:
        body["seed"] = seed
    return body


def best_checkpoint(checkpoints: list[dict]) -> dict | None:
    """The head worker saves a checkpoint each time validation macro-F1 improves, so the
    highest step is the best on validation."""
    return max(checkpoints, key=lambda c: c.get("step", 0)) if checkpoints else None


def collapsed(checkpoints: list[dict], n_classes: int) -> bool:
    """True when the only checkpoint scores like a one-class predictor (macro-F1 1/n):
    the head never learned. Typical when there are too few training windows."""
    if len(checkpoints) != 1:
        return False
    f1 = (checkpoints[0].get("metrics") or {}).get("macro_f1")
    one_class = 2 / (n_classes * (n_classes + 1))  # 0.333 for two balanced classes
    return f1 is not None and abs(f1 - one_class) < 0.02


# ---------------------------------------------------------------- batch inference

def inference_body(inference: list[str], n_shots: list[tuple[str, str]], checkpoint_id: str, name: str,
                   columns: list[str], *, window: int = 128, step: int = 1,
                   timestamp_column: str = "timestamp") -> dict:
    """POST /batch/jobs body that classifies `inference` files with a fine-tuned head.

    The head goes on the `worker.fine_tune_checkpoint` input. `worker.n_shots` is a
    REQUIRED input of the pipeline (it is the KNN reference when no checkpoint is
    attached); with a checkpoint the worker ignores it. `window` must equal the
    fine-tune's window: the head only understands embeddings from that window.
    """
    return {
        "name": name,
        "pipeline_type": "batch",
        "pipeline_key": PIPELINE,
        "inputs": {
            "worker.inference": [{"file_id": f} for f in inference],
            "worker.n_shots": [{"file_id": f, "metadata": {"class": c}} for f, c in n_shots],
            "worker.fine_tune_checkpoint": [{"kind": "checkpoint", "checkpoint_id": checkpoint_id,
                                             "metadata": {}}],
        },
        "parameters": {"worker": {"parallelism": 1, "config": {
            "model_type": "omega_1_5_base",
            "reader_config": {"window_size": window, "step_size": step,
                              "timestamp_column": timestamp_column, "data_columns": columns},
            "batch_size": 32,
        }}},
    }


def outputs(job_id: str) -> list[tuple[str, str]]:
    """(input file id, CSV text) for every output of a finished batch job. Each output
    entry names the input it came from (`input_file_id`); its CSV is `timestamp,Prediction`,
    one row per window (the timestamp of the window's last row)."""
    return [(o.get("input_file_id", ""), fetch_ref(o["data"]["ref"]))
            for o in list_all(f"/batch/jobs/{job_id}/outputs")]


def predictions(csv_text: str) -> list[str]:
    """The `Prediction` column of one output CSV."""
    return [row["Prediction"] for row in csv.DictReader(io.StringIO(csv_text))]


def score(pairs: list[tuple[str, str]]) -> dict:
    """Accuracy, confusion matrix and per-class precision/recall/F1 from (actual, predicted)."""
    classes = sorted({a for a, _ in pairs} | {p for _, p in pairs})
    conf = {a: {p: 0 for p in classes} for a in classes}
    for a, p in pairs:
        conf[a][p] += 1
    per = {}
    for c in classes:
        tp = conf[c][c]
        fp = sum(conf[o][c] for o in classes if o != c)
        fn = sum(conf[c][o] for o in classes if o != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
    n = len(pairs)
    correct = sum(conf[c][c] for c in classes)
    return {"n": n, "correct": correct, "accuracy": correct / n if n else 0.0, "confusion": conf,
            "per_class": per, "macro_f1": sum(v["f1"] for v in per.values()) / len(per) if per else 0.0}


# ---------------------------------------------------------------- polling

def watch(path: str, terminal: set[str], interval: int = 30, feed: str = "events") -> dict:
    """Poll a job and print new events until it reaches a terminal status.

    Fine-tuning jobs: pass feed="logs". Their `events` leave out the worker's messages,
    so a failed run shows only "exit=1" there; the reason is in `logs`.
    """
    seen: set = set()
    last = None
    while True:
        try:
            job = get(path)
            events = get(f"{path}/{feed}", {"limit": 100}).get("data") or []
        except ApiError as e:
            if e.status_code is not None and e.status_code < 500:
                raise
            print(f"  (platform unreachable, still watching: {e})", flush=True)
            time.sleep(interval)
            continue
        status = job.get("status")
        if status != last:
            print(f"[{time.strftime('%H:%M:%S')}] status {status}", flush=True)
            last = status
        for e in reversed(events):
            key = e.get("id") or (e.get("created_at"), e.get("message"))
            if key not in seen:
                seen.add(key)
                level = f"{e['level']} " if e.get("level") in ("WARN", "ERROR", "FAILED") else ""
                print(f"  {level}{e.get('event_type') or e.get('type', '')}: {e.get('message') or '-'}", flush=True)
        if status in terminal:
            return job
        time.sleep(interval)


def succeeded(job: dict) -> bool:
    """COMPLETED only says the job ran; `outcome` says whether it worked."""
    return job.get("status") in {"SUCCEEDED", "COMPLETED"} and job.get("outcome") in (None, "SUCCESS")


# ---------------------------------------------------------------- state

STATE = Path("omega-ft-state.json")


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**kv) -> dict:
    s = {**load_state(), **kv}
    STATE.write_text(json.dumps(s, indent=2) + "\n")
    return s

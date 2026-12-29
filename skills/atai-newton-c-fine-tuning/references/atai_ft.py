"""Newton C fine-tuning and batch inference on the official Archetype AI python client
(https://github.com/archetypeai/python-client).

The client has no fine-tuning or batch methods yet, so these calls go through its
requests_get / requests_post, which add the headers and the retries:

    fine-tuning   POST /fine-tuning/jobs, GET .../{id}, .../{id}/logs|checkpoints,
                  POST .../{id}/cancel
    batch         POST /batch/jobs (pipeline_key "activity-detection"),
                  GET .../{id}, .../{id}/events|outputs

Reads ATAI_API_KEY and ATAI_API_ENDPOINT from the environment, then from the
nearest .env (the environment wins). The endpoint may be the bare root or end in /api.
"""
from __future__ import annotations

import functools
import hashlib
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

BASE_VARIANT = "newton/c:2.5.1-8b-base"
FT_TERMINAL = {"SUCCEEDED", "COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}
BATCH_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}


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

def upload_name(path: str | Path, prefix: str = "newton_c") -> str:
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


# ---------------------------------------------------------------- fine-tuning

def fine_tune_body(train_id: str, val_id: str, name: str, *, n_epochs="auto", seed=None) -> dict:
    """POST /fine-tuning/jobs body. `name` and `validation_files` are required (422
    without them). There is no base-model selector: `model: "newton"` is C 2.5.1-8b,
    and a `base_model_tag` in the body is ignored."""
    f = lambda fid: {"type": "plain", "file_id": fid, "format": "jsonl"}  # noqa: E731
    body = {
        "model": "newton",
        "name": name,
        "method": {"type": "lora", "lora": {"hyperparameters": {
            "n_epochs": n_epochs, "batch_size": "auto", "learning_rate_multiplier": "auto"}}},
        "training_files": [f(train_id)],
        "validation_files": [f(val_id)],
    }
    if seed is not None:
        body["seed"] = seed
    return body


def best_checkpoint(checkpoints: list[dict]) -> dict | None:
    """The checkpoint with the lowest validation eval_loss (the val split's job)."""
    scored = [c for c in checkpoints if (c.get("metrics") or {}).get("eval_loss") is not None]
    if scored:
        return min(scored, key=lambda c: c["metrics"]["eval_loss"])
    return checkpoints[-1] if checkpoints else None


# ---------------------------------------------------------------- batch inference

def inference_job_body(file_id: str, name: str, checkpoint_id: str | None = None,
                       variant: str = BASE_VARIANT, max_new_tokens: int = 64) -> dict:
    """POST /batch/jobs body for activity-detection.

    The fine-tuned model is the BASE variant plus the checkpoint on the
    `worker.checkpoint` input port. `config.checkpoint_id` is accepted and silently
    ignored (you get the base model), and a checkpoint as `model_variant` is rejected.
    """
    inputs = {"worker.data": [{"kind": "file", "file_id": file_id}]}
    if checkpoint_id:
        inputs["worker.checkpoint"] = [{"kind": "checkpoint", "checkpoint_id": checkpoint_id}]
    return {
        "name": name,
        "pipeline_type": "batch",
        "pipeline_key": "activity-detection",
        "inputs": inputs,
        "parameters": {"worker": {"parallelism": 1, "config": {
            "model_variant": variant,
            "generation": {"do_sample": False, "max_new_tokens": max_new_tokens},
        }}},
    }


def predictions(job_id: str) -> list[str]:
    """A finished batch job's predictions, ordered by line_index (= input line order)."""
    rows: list[tuple[int, str]] = []
    for out in list_all(f"/batch/jobs/{job_id}/outputs"):
        for line in fetch_ref(out["data"]["ref"]).splitlines():
            if line.strip():
                obj = json.loads(line)
                rows.append((obj.get("line_index", len(rows)), str(obj.get("prediction", ""))))
    return [p for _, p in sorted(rows)]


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

STATE = Path("ft-state.json")


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**kv) -> dict:
    s = {**load_state(), **kv}
    STATE.write_text(json.dumps(s, indent=2) + "\n")
    return s

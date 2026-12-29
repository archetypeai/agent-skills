"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; these tests keep the calls and output schemas in
SKILL.md true for anyone calling the API from another language. Each makes its own project and
deletes everything in it (uploaded files stay, as in cleanup.py):

  batch     Path 1: a copy of `playground-osm-drilling`, a package, a batch deployment, a session, its results
  fit       Path 2: a copy of `osm`, an optimization, promote, the embeddings blueprint, an eval
  serving   the copy of `playground-osm-drilling` served: a window per /query

    ATAI_LIVE=1 pytest skills/atai-operational-state-monitoring-agent/tests/test_http_contract.py -v -s

Credentials as for the scripts (ATAI_API_KEY, ATAI_API_ENDPOINT, or the nearest .env).
Skipped unless ATAI_LIVE=1.
"""
import csv
import io
import json
import os
import sys
import time
import uuid

import numpy as np
import pandas as pd
import pytest
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "references", "osm_lifecycle"))
import atai_api as A  # noqa: E402

SAMPLE = os.path.join(HERE, "..", "references", "sample_data", "drilling_volve_f14.csv")
WINDOW = 40                        # playground-osm-drilling's window and step
STATES = ["drilling", "in_slips", "off_bottom", "reaming", "shut_in", "trip_in_slips"]
ENDED = {"completed", "failed", "cancelled"}
csv.field_size_limit(1 << 31)      # an embedding is one field

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1", reason="live: set ATAI_LIVE=1")


class Api:
    def __init__(self):
        A.load_dotenv()
        self.root, self.base, self.made = A.root(), A.api(), []
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}",
                               "X-Atai-Client": "agent_skills"})

    def call(self, method, path, body=None, ok=(200, 201, 202, 204), **params):
        r = self.s.request(method, self.base + path, json=body, params=params or None, timeout=130)
        assert r.status_code in ok, f"{method} {path}: {r.status_code} {r.text[:300]}"
        return r.json() if r.content else {}

    def make(self, kind, path, body):
        obj = self.call("POST", path, body)
        self.made.append((kind, obj["id"]))
        print(f"{kind} {obj['id']}", flush=True)
        return obj["id"]

    def wait(self, path, want, timeout_s, every_s=5):
        end = time.time() + timeout_s
        while True:
            obj = self.call("GET", path)
            if obj["status"] in want:
                return obj
            assert obj["status"] not in ENDED | {"stopped"}, f"{path}: {obj['status']} {obj.get('error')}"
            assert time.time() < end, f"{path}: still {obj['status']} after {timeout_s} s"
            time.sleep(every_s)

    def upload(self, name, df):
        r = self.s.post(f"{self.base}/files", files={"file": (name, df.to_csv(index=False), "text/csv")}, timeout=300)
        assert r.status_code in (200, 201), f"upload: {r.status_code} {r.text[:300]}"
        assert r.json()["file_id"] == name                      # the file id is the file name
        return {"type": "file", "id": name, "format": "csv"}

    def clean(self):
        """Sessions, evals and optimizations, deployments, packages, blueprints, the project."""
        paths = {"session": "/agents/sessions/", "eval": "/agents/evals/", "optimization": "/agents/optimizations/",
                 "deployment": "/agents/deployments/", "package": "/agents/packages/",
                 "blueprint": "/agents/blueprints/", "project": "/projects/"}
        for kind, path in paths.items():
            for oid in [o for k, o in reversed(self.made) if k == kind]:
                if kind in ("session", "eval", "optimization"):
                    self.call("POST", f"{path}{oid}/cancel", {}, ok=(200, 202, 204, 400, 404, 409))
                    self.settle(path + oid, ENDED)
                if kind == "deployment":
                    self.call("POST", f"{path}{oid}/stop", {}, ok=(200, 202, 204, 404, 409))
                    self.settle(path + oid, {"stopped", "failed"})
                r = self.s.delete(self.base + path + oid, timeout=130)
                if r.status_code not in (200, 204, 404):
                    print(f"left {oid}: {r.status_code} {r.text[:200]}")

    def settle(self, path, want):
        for _ in range(60):
            r = self.s.get(self.base + path, timeout=130)
            if r.status_code == 404 or r.json().get("status") in want:
                return
            time.sleep(2)


@pytest.fixture
def api():
    a = Api()
    a.tag = uuid.uuid4().hex[:6]
    try:
        yield a
    finally:
        a.clean()


def demo(api):
    """A package of a copy of playground-osm-drilling in a new project."""
    project = api.make("project", "/projects", {"name": f"skill osm http contract {api.tag}"})
    copy = {"project_id": project, "blueprint_key": f"osm-http-{api.tag}"}
    blueprint = api.make("blueprint", "/agents/blueprints/playground-osm-drilling/copy", copy)
    api.call("POST", "/agents/blueprints/playground-osm-drilling/copy", copy, ok=(409,))     # the key is taken
    found = api.call("GET", "/agents/blueprints", project_id=project, key=copy["blueprint_key"])["data"]
    assert [b["id"] for b in found] == [blueprint]
    values = api.call("GET", f"/agents/blueprints/{blueprint}")["document"]["values"]
    assert (values["metric"], values["window_size"], values["step_size"]) == ("l1", WINDOW, WINDOW)
    package = api.make("package", "/agents/packages", {"blueprint_ids": [blueprint], "target": {"kind": "platform"},
                                                       "name": f"osm http {api.tag}"})
    pkg = api.wait(f"/agents/packages/{package}", {"ready"}, 600)
    assert [b["blueprint_id"] for b in pkg["blueprints"]] == [blueprint]
    return package


def log(windows, first=0):
    return pd.read_csv(SAMPLE).iloc[first * WINDOW:(first + windows) * WINDOW]


def test_batch(api):
    dpl = api.make("deployment", "/agents/deployments", {"package_id": demo(api), "kind": "batch"})
    api.wait(f"/agents/deployments/{dpl}", {"ready"}, 600)
    df = log(5)
    body = {"deployment_id": dpl, "connectors": {"source": [api.upload(f"osm-http-{api.tag}.csv", df)]}}
    refused = api.call("POST", "/agents/sessions", {**body, "values": {"no_such_value": 1}}, ok=(422,))
    assert refused["errors"][0]["code"] == "invalid_session_values", refused
    ses = api.make("session", "/agents/sessions", body)
    api.wait(f"/agents/sessions/{ses}", {"completed"}, 3 * 3600, 10)
    assert api.call("GET", f"/agents/sessions/{ses}/events")["data"]
    for _ in range(40):                                         # a completed session can still be writing its output
        items = api.call("GET", f"/agents/sessions/{ses}/results")["data"]
        assert len(items) == 1
        ref = items[0]["data"]["ref"]
        assert ref.startswith("/api/files/")                    # a root path, not one under /api
        r = api.s.get(api.root + ref, timeout=300)
        assert r.status_code == 200
        rows = list(csv.DictReader(io.StringIO(r.text)))
        if len(rows) == 5:
            break
        time.sleep(15)
    assert len(rows) == 5
    assert {"finish_timestamp", "start_timestamp", "predicted_state", "invalid"} <= set(rows[0])
    channels = [c for c in df.columns if c != "timestamp"]
    for r in rows:
        assert r["invalid"] == "false" and r["predicted_state"] in STATES
        assert sum(float(r[f"p_{c}"]) for c in STATES) == pytest.approx(1)
        assert float(r[f"p_{r['predicted_state']}"]) == max(float(r[f"p_{c}"]) for c in STATES)
        assert all(len(json.loads(r[f"embedding_{c}"])) == 768 for c in channels)


def series(blocks, seed):
    """Two channels at 1 Hz; `blocks` is [(state, rows)], and "run" sits apart from "idle"."""
    rng, parts = np.random.default_rng(seed), []
    for state, rows in blocks:
        t, on = np.arange(rows), state == "run"
        parts.append(pd.DataFrame({"a": (3 if on else 0) + np.sin(t / (4 if on else 14)) + rng.normal(0, 0.1, rows),
                                   "b": (3 if on else 0) + rng.normal(0, 1 if on else 0.1, rows), "label": state}))
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "timestamp", 1_700_000_000.0 + np.arange(len(df)))
    return df


def test_fit(api):
    project = api.make("project", "/projects", {"name": f"skill osm http fit {api.tag}"})
    base = api.make("blueprint", "/agents/blueprints/osm/copy", {"project_id": project, "blueprint_key": f"osm-fit-{api.tag}"})

    def ex(name, df, gt):
        src = api.upload(f"osm-http-{api.tag}-{name}.csv", df)
        return {"name": name, "inputs": [src], "ground_truth": {"state": gt}}
    scored = {"from": {"column": "label"}, "downsampling": "last_record"}
    one = lambda kind, v: {"kind": kind, "spec": {"type": "categorical", "values": [v]}}  # noqa: E731
    body = {"name": f"osm http {api.tag}", "blueprint_id": base, "objective": "macro_f1",
            "overrides": {"values": {"timestamp_column": "timestamp", "data_columns": ["a", "b"], "states": ["idle", "run"]}},
            "search_space": {"parameters": {"window_size": one("value", 48), "step_size": one("value", 48),
                                            "k_neighbors": one("fitting", 5), "metric": one("fitting", "cosine"),
                                            "weights": one("fitting", "uniform")}},
            "budget": {"max_trials": 1},
            "training_examples": [ex(s, series([(s, 960)], k).drop(columns="label"), {"from": {"constant": s}})
                                  for k, s in enumerate(("idle", "run"))],
            "validation_examples": [ex("val", series([("idle", 480), ("run", 480)], 3), scored)]}
    opt = api.make("optimization", "/agents/optimizations", body)
    api.wait(f"/agents/optimizations/{opt}", {"completed"}, 3 * 3600, 15)
    trial, = api.call("GET", f"/agents/optimizations/{opt}/trials", limit=1000)["data"]
    assert trial["status"] == "completed" and A.trial_setting(trial) == (48, 48, 5, "cosine", "uniform")
    f1, windows = A.report_f1(trial["metrics_report"])
    assert (set(f1), windows) == ({"idle", "run"}, 960 // 48)
    promoted = api.call("POST", f"/agents/optimizations/{opt}/trials/{trial['id']}/promote", {"name": "osm http"})
    api.made.append(("blueprint", promoted["id"]))
    assert promoted["blueprint_key"] == f"osm-fit-{api.tag}-{trial['id']}"          # the platform's key
    source = {k: v for k, v in api.call("GET", f"/agents/blueprints/{promoted['id']}")["document"].items() if k != "blueprint_id"}
    api.call("POST", f"/agents/blueprints/{promoted['id']}/copy", {"project_id": project, "blueprint_key": f"osm-emb-{api.tag}",
             "overrides": {"values": {"output_embeddings": True}}}, ok=(400,))      # a fitted model's values can't change on a copy
    source["values"]["output_embeddings"] = True
    made = api.make("blueprint", "/agents/blueprints", {"blueprint_key": f"osm-emb-{api.tag}", "project_id": project, "document": source})
    doc = api.call("GET", f"/agents/blueprints/{made}")["document"]
    assert doc["values"] == source["values"] and doc["models"] == source["models"]  # the same fitted model
    ev = api.make("eval", "/agents/evals", {"blueprint_id": promoted["id"], "name": "osm http", "emit_predictions": False,
                                             "examples": [ex("test", series([("run", 480), ("idle", 480)], 4), scored)]})
    done = api.wait(f"/agents/evals/{ev}", {"completed"}, 3 * 3600, 15)
    for _ in range(20):                                         # completed can come before the report
        if done.get("metrics_report"):
            break
        time.sleep(15)
        done = api.call("GET", f"/agents/evals/{ev}")
    assert A.report_f1(done["metrics_report"])[1] == 960 // 48
    assert 0 <= done["metrics_report"]["primary"]["value"] <= 1


def test_serving(api):
    dpl = api.make("deployment", "/agents/deployments", {"package_id": demo(api), "kind": "serving"})
    api.wait(f"/agents/deployments/{dpl}", {"ready"}, 1200)
    ses = api.make("session", "/agents/sessions", {"deployment_id": dpl})
    api.wait(f"/agents/sessions/{ses}", {"running"}, 600, 2)
    x = log(3).drop(columns="timestamp").to_numpy().T
    for n in (1, 3):                                            # one window, then three in one query
        answer = api.call("POST", f"/agents/sessions/{ses}/query", {"model": "osm", "query": "", "events": [
            {"type": "data.numeric_array", "event_data": {"contents": x[:, :n * WINDOW].tolist()}}]})
        recs = answer["response"]["data"]
        assert [(r["start_timestamp"], r["finish_timestamp"]) for r in recs] == \
            [(k * WINDOW, (k + 1) * WINDOW - 1) for k in range(n)]
        for r in recs:
            assert r["invalid"] == "false" and r["predicted_state"] in STATES
            assert sum(float(r[f"p_{c}"]) for c in STATES) == pytest.approx(1)
    api.call("POST", f"/agents/sessions/{ses}/cancel", {})
    api.settle(f"/agents/sessions/{ses}", ENDED)
    api.call("POST", f"/agents/sessions/{ses}/query", {"model": "osm", "query": "", "events": []}, ok=(409,))

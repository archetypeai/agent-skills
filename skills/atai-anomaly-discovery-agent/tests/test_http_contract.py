"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; these tests keep the calls and output schemas in
SKILL.md true for anyone calling the API from another language. Each makes its own project and
deletes everything in it (uploaded files stay, as in cleanup.py):

  batch     Path 1: a copy of `playground-ad`, a package, a batch deployment, a session, its results
  fit       Path 2: a copy of `ad`, an optimization, promote, an eval with predictions
  serving   the copy of `playground-ad` served: a window per /query

    ATAI_LIVE=1 pytest skills/atai-anomaly-discovery-agent/tests/test_http_contract.py -v -s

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
sys.path.insert(0, os.path.join(HERE, "..", "references", "ad_lifecycle"))
import atai_api as A  # noqa: E402

SAMPLE = os.path.join(HERE, "..", "references", "sample_data", "bearing_eval_set2_brg1_transition.csv")
WINDOW = 1024                      # playground-ad's window and step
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
    """A package of a copy of playground-ad in a new project."""
    project = api.make("project", "/projects", {"name": f"skill ad http contract {api.tag}"})
    copy = {"project_id": project, "blueprint_key": f"ad-http-{api.tag}"}
    blueprint = api.make("blueprint", "/agents/blueprints/playground-ad/copy", copy)
    api.call("POST", "/agents/blueprints/playground-ad/copy", copy, ok=(409,))      # the key is taken
    found = api.call("GET", "/agents/blueprints", project_id=project, key=copy["blueprint_key"])["data"]
    assert [b["id"] for b in found] == [blueprint]
    values = api.call("GET", f"/agents/blueprints/{blueprint}")["document"]["values"]
    assert (values["threshold"], values["window_size"], values["step_size"]) == (1.762, WINDOW, WINDOW)
    package = api.make("package", "/agents/packages", {"blueprint_ids": [blueprint], "target": {"kind": "platform"},
                                                       "name": f"ad http {api.tag}"})
    pkg = api.wait(f"/agents/packages/{package}", {"ready"}, 600)
    assert [b["blueprint_id"] for b in pkg["blueprints"]] == [blueprint]
    return package


def bearing(windows):
    return pd.read_csv(SAMPLE, nrows=windows * WINDOW)


def test_batch(api):
    dpl = api.make("deployment", "/agents/deployments", {"package_id": demo(api), "kind": "batch"})
    api.wait(f"/agents/deployments/{dpl}", {"ready"}, 600)
    df = bearing(8)
    body = {"deployment_id": dpl, "connectors": {"source": [api.upload(f"ad-http-{api.tag}.csv", df)]}}
    refused = api.call("POST", "/agents/sessions", {**body, "values": {"no_such_value": 1}}, ok=(422,))
    assert refused["errors"][0]["code"] == "invalid_session_values", refused
    ses = api.make("session", "/agents/sessions", body)
    low = api.make("session", "/agents/sessions", {**body, "values": {"threshold": 0.1}})   # for this session alone
    rows = {}
    for s in (ses, low):
        api.wait(f"/agents/sessions/{s}", {"completed"}, 3 * 3600, 10)
        assert api.call("GET", f"/agents/sessions/{s}/events")["data"]
        for _ in range(40):                                     # a completed session can still be writing its output
            items = api.call("GET", f"/agents/sessions/{s}/results")["data"]
            assert len(items) == 1
            ref = items[0]["data"]["ref"]
            assert ref.startswith("/api/files/")                # a root path, not one under /api
            r = api.s.get(api.root + ref, timeout=300)
            assert r.status_code == 200
            rows[s] = list(csv.DictReader(io.StringIO(r.text)))
            if len(rows[s]) == 8:
                break
            time.sleep(15)
        assert len(rows[s]) == 8
    first = rows[ses][0]
    assert {"finish_timestamp", "start_timestamp", "predicted_label", "invalid", "anomaly_score"} <= set(first)
    assert len(json.loads(first["embedding_vibration"])) == 768 and "embedding_vibration_features" in first
    for a, b in zip(rows[ses], rows[low]):
        assert a["invalid"] == b["invalid"] == "false"
        assert a["predicted_label"] == ("anomaly" if float(a["anomaly_score"]) > 1.762 else "normal")
        assert b["predicted_label"] == "anomaly"
        assert abs(float(a["anomaly_score"]) / float(b["anomaly_score"]) - 1) < 1e-4


def series(rows, seed, fault_from=None):
    """Two channels at 1 Hz; from `fault_from` on, one gets noisy and shifts."""
    rng, t = np.random.default_rng(seed), np.arange(rows)
    df = pd.DataFrame({"timestamp": 1_700_000_000.0 + t, "a": np.sin(t / 9) + rng.normal(0, 0.1, rows),
                       "b": np.cos(t / 14) + rng.normal(0, 0.1, rows), "label": "normal"})
    if fault_from is not None:
        df.loc[fault_from:, "a"] += 3 + rng.normal(0, 1.5, rows - fault_from)
        df.loc[fault_from:, "label"] = "anomaly"
    return df


def test_fit(api):
    project = api.make("project", "/projects", {"name": f"skill ad http fit {api.tag}"})
    base = api.make("blueprint", "/agents/blueprints/ad/copy", {"project_id": project, "blueprint_key": f"ad-fit-{api.tag}"})

    def examples(name, gt, n, **kw):
        out = []
        for i in range(n):
            src = api.upload(f"ad-http-{api.tag}-{name}{i}.csv", series(1200, sum(map(ord, name)) * 10 + i, **kw))
            out.append({"name": f"{name}{i}", "inputs": [src],
                        "ground_truth": {"anomaly": {"from": gt, "downsampling": "last_record"}}})
        return out
    body = {"name": f"ad http {api.tag}", "blueprint_id": base, "primary": "anomaly.macro_f1",
            "overrides": {"values": {"timestamp_column": "timestamp", "data_columns": ["a", "b"], "window_size": 48,
                                     "step_size": 24, "metric": "l2", "pca_components": 8, "threshold": 1.5,
                                     "feature_names": ["std", "range", "slope", "median"], "output_score": True}},
            "search_space": {"parameters": {"n_neighbors": {"kind": "value", "spec": {"type": "categorical", "values": [5]}}}},
            "budget": {"max_trials": 1},
            "training_examples": examples("lib", {"constant": "normal"}, 2),
            "validation_examples": examples("val", {"column": "label"}, 1, fault_from=600)}
    opt = api.make("optimization", "/agents/optimizations", body)
    api.wait(f"/agents/optimizations/{opt}", {"completed"}, 3 * 3600, 15)
    trial, = api.call("GET", f"/agents/optimizations/{opt}/trials", limit=1000)["data"]
    assert trial["status"] == "completed" and trial["trial_values"]["values"] == {"n_neighbors": 5}
    assert A.report_anomaly(trial["metrics_report"])["windows"] == (1200 - 48) // 24 + 1
    promoted = api.call("POST", f"/agents/optimizations/{opt}/trials/{trial['id']}/promote", {"name": "ad http"})
    api.made.append(("blueprint", promoted["id"]))
    assert promoted["blueprint_key"] == f"ad-fit-{api.tag}-{trial['id']}"           # the platform's key
    source = {k: v for k, v in api.call("GET", f"/agents/blueprints/{promoted['id']}")["document"].items() if k != "blueprint_id"}
    api.call("POST", f"/agents/blueprints/{promoted['id']}/copy", {"project_id": project, "blueprint_key": f"ad-emb-{api.tag}",
             "overrides": {"values": {"output_embeddings": True}}}, ok=(400,))      # a fitted model's values can't change on a copy
    source["values"]["output_embeddings"] = True
    made = api.make("blueprint", "/agents/blueprints", {"blueprint_key": f"ad-emb-{api.tag}", "project_id": project, "document": source})
    doc = api.call("GET", f"/agents/blueprints/{made}")["document"]
    assert doc["values"] == source["values"] and doc["models"] == source["models"]  # the same fitted model
    ev = api.make("eval", "/agents/evals", {"blueprint_id": promoted["id"], "name": "ad http", "emit_predictions": True,
                                             "examples": examples("test", {"column": "label"}, 1, fault_from=600)})
    done = api.wait(f"/agents/evals/{ev}", {"completed"}, 3 * 3600, 15)
    pred = next(x["id"] for x in done["output_artifacts"] if x.get("metadata", {}).get("kind") == "predictions")
    r = api.s.get(f"{api.base}/files/download/{pred}", timeout=300)
    assert r.status_code == 200
    preds = [json.loads(x) for x in r.text.splitlines() if x.strip()]
    assert len(preds) == (1200 - 48) // 24 + 1
    assert {"example", "expected", "predicted", "outcome", "key"} <= set(preds[0])


def test_serving(api):
    dpl = api.make("deployment", "/agents/deployments", {"package_id": demo(api), "kind": "serving"})
    api.wait(f"/agents/deployments/{dpl}", {"ready"}, 1200)
    ses = api.make("session", "/agents/sessions", {"deployment_id": dpl})
    api.wait(f"/agents/sessions/{ses}", {"running"}, 600, 2)
    x = bearing(3).iloc[:, 1].tolist()
    for n in (1, 3):                                            # one window, then three in one query
        answer = api.call("POST", f"/agents/sessions/{ses}/query", {"model": "ad", "query": "", "events": [
            {"type": "data.numeric_array", "event_data": {"contents": [x[:n * WINDOW]]}}]})
        recs = answer["response"]["data"]
        assert [(r["start_timestamp"], r["finish_timestamp"]) for r in recs] == \
            [(k * WINDOW, (k + 1) * WINDOW - 1) for k in range(n)]
        for r in recs:
            assert r["invalid"] == "false" and r["predicted_label"] in ("normal", "anomaly")
            assert 0.5 < float(r["anomaly_score"]) < 10
    refused = api.call("POST", "/agents/sessions", {"deployment_id": dpl, "values": {"output_embeddings": False}}, ok=(422,))
    assert refused["errors"][0]["code"] == "invalid_session_values"                 # the detector was fitted with it
    low = api.make("session", "/agents/sessions", {"deployment_id": dpl, "values": {"threshold": 0.1}})
    api.wait(f"/agents/sessions/{low}", {"running"}, 600, 2)
    answer = api.call("POST", f"/agents/sessions/{low}/query", {"model": "ad", "query": "", "events": [
        {"type": "data.numeric_array", "event_data": {"contents": [x]}}]})
    assert [r["predicted_label"] for r in answer["response"]["data"]] == ["anomaly"] * 3
    assert [r["anomaly_score"] for r in answer["response"]["data"]] == [r["anomaly_score"] for r in recs]
    api.call("POST", f"/agents/sessions/{ses}/cancel", {})
    api.settle(f"/agents/sessions/{ses}", ENDED)
    api.call("POST", f"/agents/sessions/{ses}/query", {"model": "ad", "query": "", "events": []}, ok=(409,))

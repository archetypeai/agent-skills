"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The script runs on the official python client; these tests keep the calls in SKILL.md true for
anyone calling the API from another language. Each makes its own project and deletes everything
in it (uploaded files stay):

  embed     omega-embed-stats.yaml: create, its refusals, a copy with values, a package, batch, serving
  fit       omega-ad-custom.yaml: an optimization, promote, an eval, on spikes added to the sample

    ATAI_LIVE=1 pytest skills/atai-custom-agent/tests/test_http_contract.py -v -s

Needs a Developer or Admin key (not a free-trial one): ATAI_API_KEY and ATAI_API_ENDPOINT, or a
.env in the current folder or next to custom_agent.py. Skipped unless ATAI_LIVE=1.
"""
import csv
import json
import math
import os
import sys
import time
import uuid

import pytest
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(HERE, "..", "references")
sys.path.insert(0, REFS)
import custom_agent as ca  # noqa: E402

ENDED = {"completed", "failed", "cancelled"}
COLUMNS = ["sensor_a", "sensor_b"]
WINDOW, STEP = 256, 128

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1", reason="live: set ATAI_LIVE=1")


class Api:
    def __init__(self):
        key, endpoint = ca.load_env()[:2]
        self.root, self.base, self.made = endpoint, f"{endpoint}/api", []
        self.tag = uuid.uuid4().hex[:6]
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {key}", "X-Atai-Client": "agent_skills"})

    def call(self, method, path, body=None, ok=(200, 201, 202, 204), **params):
        r = self.s.request(method, self.base + path, json=body, params=params or None, timeout=130)
        assert r.status_code in ok, f"{method} {path}: {r.status_code} {r.text[:300]}"
        return r.json() if r.content else {}

    def make(self, kind, path, body):
        obj = self.call("POST", path, body)
        self.made.append((kind, obj["id"]))
        print(f"{kind} {obj['id']}", flush=True)
        return obj["id"]

    def wait(self, path, want, timeout_s=1800, every_s=5):
        end = time.time() + timeout_s
        while True:
            obj = self.call("GET", path)
            if obj["status"] in want:
                return obj
            assert obj["status"] not in ENDED | {"stopped"}, f"{path}: {obj['status']} {obj.get('error')}"
            assert time.time() < end, f"{path}: still {obj['status']} after {timeout_s} s"
            time.sleep(every_s)

    def upload(self, name, text):
        r = self.s.post(f"{self.base}/files", files={"file": (name, text, "text/csv")}, timeout=300)
        assert r.status_code in (200, 201), f"upload: {r.status_code} {r.text[:300]}"
        assert r.json()["file_id"] == name                      # the file id is the file name
        return {"type": "file", "id": name, "format": "csv"}

    def blueprint(self, name, project, key):
        with open(os.path.join(REFS, "blueprints", name)) as f:
            return {"blueprint_key": key, "project_id": project, "yaml_document": f.read()}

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
    try:
        yield a
    finally:
        a.clean()


def sample():
    with open(os.path.join(REFS, "sample_data", "synthetic_2ch_100hz.csv")) as f:
        return f.read()


def test_embed(api):
    nodes = {n["key"]: n for n in api.call("GET", "/agents/nodes/registry")["nodes"]}
    assert {"OmegaEncoderNode", "ChannelFeaturesNode", "TeeNode", "AnomalyDetectorNode"} <= set(nodes)
    assert set(nodes["OmegaEncoderNode"]) >= {"key", "description", "usage", "contract", "config", "requires_training",
                                             "supports_serving"}

    project = api.make("project", "/projects", {"name": f"skill custom http contract {api.tag}"})
    key = f"custom-http-{api.tag}"
    body = api.blueprint("omega-embed-stats.yaml", project, f"{key}-template")
    doc = body["yaml_document"]
    for wrong, why in ((doc.replace("key: RecordsSink\n    config:\n      format: jsonl", "key: TextSink"), "incompatible contracts"),
                       (doc.replace("from: tee.emb,", "from: tee.feat,"), "already wired")):
        assert wrong != doc
        refused = api.call("POST", "/agents/blueprints", {**body, "yaml_document": wrong}, ok=(400,))
        assert why in json.dumps(refused), refused
    refused = api.call("POST", "/agents/blueprints", {k: v for k, v in body.items() if k != "project_id"}, ok=(400,))
    assert refused["errors"][0]["code"] == "project_required", refused
    template = api.make("blueprint", "/agents/blueprints", body)
    api.call("POST", "/agents/blueprints", body, ok=(409,))                                  # the key is taken

    copy = api.make("blueprint", f"/agents/blueprints/{template}/copy", {
        "project_id": project, "blueprint_key": key,
        "overrides": {"values": {"timestamp_column": "timestamp", "data_columns": COLUMNS}}})
    package = api.make("package", "/agents/packages", {"blueprint_ids": [copy], "target": {"kind": "platform"}, "name": key})
    api.wait(f"/agents/packages/{package}", {"ready"})

    text = sample()
    dpl = api.make("deployment", "/agents/deployments", {"package_id": package, "kind": "batch"})
    api.wait(f"/agents/deployments/{dpl}", {"ready"})
    ses = api.make("session", "/agents/sessions", {"deployment_id": dpl, "connectors": {"source": [api.upload(f"{key}.csv", text)]}})
    job = api.wait(f"/agents/sessions/{ses}", {"completed"}).get("job_id")
    events = api.call("GET", f"/batch/jobs/{job}/events", limit=100)["data"]
    assert events and not [e for e in events if e["level"] == "ERROR"]
    ref = api.call("GET", f"/agents/sessions/{ses}/results")["data"][0]["data"]["ref"]
    assert ref.startswith("/api/files/")                        # a root path, not one under /api
    r = api.s.get(api.root + ref, timeout=300)
    assert r.status_code == 200
    batch = [json.loads(line) for line in r.text.splitlines()]
    assert len(batch) == (2048 - WINDOW) // STEP + 1
    assert [len(batch[0][c]) for c in COLUMNS] == [768, 768] and len(batch[0]["sensor_a_features"]) == 3

    srv = api.make("deployment", "/agents/deployments", {"package_id": package, "kind": "serving"})
    api.wait(f"/agents/deployments/{srv}", {"ready"})
    live = api.make("session", "/agents/sessions", {"deployment_id": srv})
    api.wait(f"/agents/sessions/{live}", {"running"})
    rows = list(csv.DictReader(text.splitlines()))[:WINDOW]
    answer = api.call("POST", f"/agents/sessions/{live}/query", {"query": "", "events": [
        {"type": "data.numeric_array", "event_data": {"contents": [[float(row[c]) for row in rows] for c in COLUMNS]}}]})
    served = answer["response"]["data"]
    assert len(served) == 1
    for c in COLUMNS:
        assert max(abs(x - y) for x, y in zip(served[0][c], batch[0][c])) < 1e-2


def test_fit(api):
    """n_neighbors searched on the sample, with labelled bursts added for validation and test."""
    project = api.make("project", "/projects", {"name": f"skill custom http contract {api.tag}"})
    key = f"custom-http-{api.tag}"
    template = api.make("blueprint", "/agents/blueprints", api.blueprint("omega-ad-custom.yaml", project, key))
    head, *rows = [line.split(",") for line in sample().splitlines()]

    def labelled():
        out = [",".join(head + ["label"])]
        for i, (t, a, b) in enumerate(rows):
            burst = 1024 <= i < 1536
            out.append(f"{t},{float(a) + burst * 5 * math.sin(i):.5f},{b},{'anomaly' if burst else 'normal'}")
        return "\n".join(out) + "\n"

    def example(role, text, source):
        return {"name": role, "inputs": [api.upload(f"{key}-{role}.csv", text)],
                "ground_truth": {"anomaly": {"from": source, "downsampling": "last_record"}}}
    values = {"timestamp_column": "timestamp", "data_columns": COLUMNS, "window_size": 64, "step_size": 16,
              "pca_components": 8, "threshold": 1.5}
    opt = api.make("optimization", "/agents/optimizations", {
        "name": key, "blueprint_id": template, "primary": "anomaly.macro_f1", "overrides": {"values": values},
        "search_space": {"parameters": {"n_neighbors": {"kind": "value", "spec": {"type": "categorical", "values": [5, 10]}}}},
        "budget": {"max_trials": 2}, "training_examples": [example("library", sample(), {"constant": "normal"})],
        "validation_examples": [example("validation", labelled(), {"column": "label"})]})
    api.wait(f"/agents/optimizations/{opt}", {"completed"}, 3600, 10)
    trials = api.call("GET", f"/agents/optimizations/{opt}/trials", limit=100)["data"]
    assert len(trials) == 2 and all(t["status"] == "completed" for t in trials)
    best = max(trials, key=lambda t: t["objective_value"])
    assert best["metrics_report"]["targets"]["anomaly"]["aggregate"]["macro_f1"] == pytest.approx(best["objective_value"])
    promoted = api.make("blueprint", f"/agents/optimizations/{opt}/trials/{best['id']}/promote",
                        {"blueprint_key": f"{key}-best", "name": key})
    doc = api.call("GET", f"/agents/blueprints/{promoted}")["document"]
    assert doc["models"]["detection_head"].startswith("aar_")   # the fitted head, a registry artifact
    ev = api.make("eval", "/agents/evals", {"blueprint_id": promoted, "emit_predictions": True,
                                            "examples": [example("test", labelled(), {"column": "label"})]})
    report = api.wait(f"/agents/evals/{ev}", {"completed"}, 3600, 10)["metrics_report"]
    assert report["targets"]["anomaly"]["aggregate"]["macro_f1"] == pytest.approx(best["objective_value"], abs=0.02)

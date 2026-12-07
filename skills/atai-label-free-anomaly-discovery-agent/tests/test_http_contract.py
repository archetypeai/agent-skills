"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the lifecycle table and the
output schema in SKILL.md true for anyone calling the API from another language. It makes a
project, a copy of `od`, a package, a batch deployment and a session over a slice of the
sample, checks the output, then deletes everything (the uploaded file stays, as in cleanup.py).

    ATAI_LIVE=1 pytest skills/atai-label-free-anomaly-discovery-agent/tests/test_http_contract.py -v -s

Credentials as for the scripts (ATAI_API_KEY, ATAI_API_ENDPOINT, or the nearest .env).
Skipped unless ATAI_LIVE=1.
"""
import io
import os
import sys
import time
import uuid
from pathlib import Path

import pandas as pd
import pytest
import requests

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
sys.path.insert(0, REF)
import od_api  # noqa: E402

SAMPLE = Path(REF) / "sample_data" / "metropt3_2020-07-08_2020-07-16.csv"
WINDOW = 360
ROWS = 60 * WINDOW + 100                   # 60 one-hour windows and a remainder that makes no window

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1",
                                reason="live: set ATAI_LIVE=1 (a batch run of a few minutes)")


class Api:
    def __init__(self):
        self.root = od_api.root()
        self.base = self.root + "/api"
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}",
                               "X-Atai-Client": "agent_skills"})

    def call(self, method, path, body=None, ok=(200, 201, 202, 204)):
        r = self.s.request(method, self.base + path, json=body, timeout=120)
        assert r.status_code in ok, f"{method} {path}: {r.status_code} {r.text[:300]}"
        return r.json() if r.content else {}

    def wait(self, path, want, timeout_s=1200, every_s=5):
        end = time.time() + timeout_s
        while True:
            obj = self.call("GET", path)
            if obj.get("status") in want:
                return obj
            assert obj.get("status") not in {"failed", "error", "cancelled"}, f"{path}: {obj}"
            assert time.time() < end, f"{path}: still {obj.get('status')} after {timeout_s} s"
            time.sleep(every_s)


def test_lifecycle_and_output_as_documented():
    api, made = Api(), []
    tag = uuid.uuid4().hex[:6]
    src = pd.read_csv(SAMPLE, nrows=ROWS)
    values = {"timestamp_column": "timestamp", "data_columns": [c for c in src.columns if c != "timestamp"],
              "window_size": WINDOW, "step_size": WINDOW}
    try:
        # 1 project: POST /projects {name, description}
        project = api.call("POST", "/projects", {"name": f"skill od http contract {tag}",
                                                 "description": "HTTP contract test"})["id"]
        made.append(("project", project))
        # a value od doesn't have is refused: threshold
        r = api.s.post(f"{api.base}/agents/blueprints/od/copy", timeout=120, json={
            "project_id": project, "blueprint_key": f"od-http-bad-{tag}",
            "overrides": {"values": {**values, "threshold": 2.0}}})
        assert r.status_code == 400 and "threshold" in r.text, f"threshold: {r.status_code} {r.text[:300]}"
        # 2 blueprint: POST /agents/blueprints/od/copy {project_id, blueprint_key, overrides: {values}}
        blueprint = api.call("POST", "/agents/blueprints/od/copy", {
            "project_id": project, "blueprint_key": f"od-http-{tag}", "overrides": {"values": values}})["id"]
        made.append(("blueprint", blueprint))
        assert blueprint.startswith("blp_")
        # 3 package: POST /agents/packages {blueprint_ids, target: {kind: platform}, name} -> ready
        package = api.call("POST", "/agents/packages", {"blueprint_ids": [blueprint], "target": {"kind": "platform"},
                                                        "name": f"od-http-{tag}"})["id"]
        made.append(("package", package))
        api.wait(f"/agents/packages/{package}", {"ready"})
        # 4 deployment: POST /agents/deployments {package_id, kind: batch} -> ready
        deployment = api.call("POST", "/agents/deployments", {"package_id": package, "kind": "batch"})["id"]
        made.append(("deployment", deployment))
        api.wait(f"/agents/deployments/{deployment}", {"ready"})
        # 5 upload: POST /files (multipart); the file id is the file name
        name = f"od-http-contract-{tag}.csv"
        buf = io.BytesIO()
        src.to_csv(buf, index=False)
        r = api.s.post(f"{api.base}/files", files={"file": (name, buf.getvalue(), "text/csv")}, timeout=600)
        assert r.status_code in (200, 201), f"upload: {r.status_code} {r.text[:300]}"
        assert r.json()["file_id"] == name
        # 6 session: POST /agents/sessions {deployment_id, connectors: {source: [{type: file, id}]}} -> completed
        session = api.call("POST", "/agents/sessions", {
            "deployment_id": deployment, "connectors": {"source": [{"type": "file", "id": name}]}})["id"]
        made.append(("session", session))
        api.wait(f"/agents/sessions/{session}", {"completed"}, every_s=10)
        # 7 results: data[0].data.ref is a root path, joined to the root (not to /api)
        res = api.call("GET", f"/agents/sessions/{session}/results")["data"]
        ref = (res[0].get("data") or res[0])["ref"]
        assert ref.startswith("/api/files/"), ref
        n = (ROWS - WINDOW) // WINDOW + 1
        for _ in range(40):                     # a completed session can still be writing its output
            r = api.s.get(api.root + ref, timeout=120)
            assert r.status_code == 200, f"result: {r.status_code} {r.text[:300]}"
            out = pd.read_csv(io.BytesIO(r.content))
            if len(out) == n:
                break
            time.sleep(15)

        # the output, as documented
        assert list(out.columns) == ["finish_timestamp", "start_timestamp", "predicted_label", "invalid",
                                     "anomaly_score"]
        assert len(out) == n
        assert float(out.finish_timestamp.iloc[-1]) == float(src.timestamp.iloc[(n - 1) * WINDOW + WINDOW - 1])
        invalid = out.invalid.astype(str).str.lower()
        assert set(invalid) <= {"true", "false"}
        bad = out[invalid == "true"]                      # no score, labelled INVALID_STATE
        assert bad.anomaly_score.isna().all() and set(bad.predicted_label) <= {"INVALID_STATE"}
        valid = out[invalid == "false"]
        assert set(valid.predicted_label) <= {"normal", "anomaly"}
        assert len(valid) and (valid.anomaly_score > 0.5).all()
        assert ((valid.anomaly_score > 1.5) == (valid.predicted_label == "anomaly")).all()   # contamination "auto"
    finally:
        # stop, then delete in the order each frees the next; a 404 means already gone
        ids = dict(made)
        if "session" in ids:
            api.call("POST", f"/agents/sessions/{ids['session']}/cancel", {}, ok=(200, 202, 204, 404, 409))
            api.call("DELETE", f"/agents/sessions/{ids['session']}", ok=(200, 204, 404))
        if "deployment" in ids:
            api.call("POST", f"/agents/deployments/{ids['deployment']}/stop", {}, ok=(200, 202, 204, 404, 409))
            try:
                api.wait(f"/agents/deployments/{ids['deployment']}", {"stopped", "failed"}, timeout_s=600)
            except AssertionError as e:
                print(f"deployment did not stop: {e}")
            api.call("DELETE", f"/agents/deployments/{ids['deployment']}", ok=(200, 204, 404))
        for kind, path in (("package", "/agents/packages/"), ("blueprint", "/agents/blueprints/"),
                           ("project", "/projects/")):
            if kind in ids:
                api.call("DELETE", path + ids[kind], ok=(200, 204, 404))

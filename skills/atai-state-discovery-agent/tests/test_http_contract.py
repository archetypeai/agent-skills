"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the lifecycle table and the
output schema in SKILL.md true for anyone calling the API from another language. It makes a
project, a copy of `sd`, a package, a batch deployment and one session over a slice of both
sample files, checks the output, then deletes everything (the uploaded file stays, as in cleanup.py).

    ATAI_LIVE=1 pytest skills/atai-state-discovery-agent/tests/test_http_contract.py -v -s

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
import sd_api  # noqa: E402

SAMPLES = sorted((Path(REF) / "sample_data").glob("*.csv"))
WINDOW = 256
N = 40                                     # windows per file, and a remainder that makes no window

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1",
                                reason="live: set ATAI_LIVE=1 (a batch run of a few minutes)")


class Api:
    def __init__(self):
        self.root = sd_api.root()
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
    srcs = [pd.read_csv(p, nrows=N * WINDOW + 100) for p in SAMPLES]
    srcs[0] = srcs[0].drop(index=range(300, 400))             # a gap, in the second window
    starts = [d.timestamp.to_numpy()[: (len(d) // WINDOW) * WINDOW: WINDOW] for d in srcs]
    channels = [c for c in srcs[0].columns if c != "timestamp"]
    values = {"timestamp_column": "timestamp", "data_columns": channels, "window_size": WINDOW, "step_size": WINDOW}
    try:
        # 1 project: POST /projects {name, description}
        project = api.call("POST", "/projects", {"name": f"skill sd http contract {tag}",
                                                 "description": "HTTP contract test"})["id"]
        made.append(("project", project))
        # 2 blueprint: POST /agents/blueprints/sd/copy {project_id, blueprint_key, overrides: {values}}
        blueprint = api.call("POST", "/agents/blueprints/sd/copy", {
            "project_id": project, "blueprint_key": f"sd-http-{tag}", "overrides": {"values": values}})["id"]
        made.append(("blueprint", blueprint))
        assert blueprint.startswith("blp_")
        # 3 package: POST /agents/packages {blueprint_ids, target: {kind: platform}, name} -> ready
        package = api.call("POST", "/agents/packages", {"blueprint_ids": [blueprint], "target": {"kind": "platform"},
                                                        "name": f"sd-http-{tag}"})["id"]
        made.append(("package", package))
        api.wait(f"/agents/packages/{package}", {"ready"})
        # 4 deployment: POST /agents/deployments {package_id, kind: batch} -> ready
        deployment = api.call("POST", "/agents/deployments", {"package_id": package, "kind": "batch"})["id"]
        made.append(("deployment", deployment))
        api.wait(f"/agents/deployments/{deployment}", {"ready"})
        # 5 upload: POST /files (multipart), once per file; the file id is the file name
        names = []
        for k, d in enumerate(srcs):
            names.append(f"sd-http-contract-{tag}-{k}.csv")
            r = api.s.post(f"{api.base}/files", files={"file": (names[-1], d.to_csv(index=False).encode(), "text/csv")},
                           timeout=600)
            assert r.status_code in (200, 201), f"upload: {r.status_code} {r.text[:300]}"
            assert r.json()["file_id"] == names[-1]
        # 6 one session over both: {deployment_id, values, connectors: {source: [{type: file, id}, ...]}}
        session = api.call("POST", "/agents/sessions", {
            "deployment_id": deployment, "values": {"n_states": 3},
            "connectors": {"source": [{"type": "file", "id": n} for n in names]}})["id"]
        made.append(("session", session))
        api.wait(f"/agents/sessions/{session}", {"completed"}, every_s=10)
        # 7 results: one item per input file; each data.ref is a root path, joined to the root (not to /api)
        for _ in range(40):                     # a completed session can still be writing its output
            res = api.call("GET", f"/agents/sessions/{session}/results")["data"]
            outs = []
            for item in res:
                ref = (item.get("data") or item)["ref"]
                assert ref.startswith("/api/files/"), ref
                r = api.s.get(api.root + ref, timeout=120)
                assert r.status_code == 200, f"result: {r.status_code} {r.text[:300]}"
                outs.append(pd.read_csv(io.BytesIO(r.content)))
            if sorted(map(len, outs)) == sorted(map(len, starts)):
                break
            time.sleep(15)

        # the output, as documented
        assert len(outs) == 2
        for want in starts:                     # each file's output is found by its window start times
            found = [o for o in outs if len(o) == len(want) and (abs(o.start_timestamp - want) < 1e-3).all()]
            assert len(found) == 1
            assert list(found[0].columns) == ["finish_timestamp", "start_timestamp", "state_id", "invalid"]
        out = pd.concat(outs)
        invalid = out.invalid.astype(str).str.lower().eq("true")
        assert invalid.sum() == 1 and set(out[invalid].state_id) == {"INVALID_STATE"}      # the window with the gap
        assert 1 < out[~invalid].state_id.nunique() <= 3                                   # n_states, set on the session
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

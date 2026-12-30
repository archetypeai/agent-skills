"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the endpoint table, the output
schemas and the verified behaviour in SKILL.md true for anyone calling the API from another
language. It makes a project, a copy of `omega-embeddings` at window 256, a package, a batch
deployment and a session over two segments (results read one page at a time), then a serving
deployment and a session with `values` that answers the same segments, checks both, then
deletes everything (the uploaded files stay, as in cleanup.py).

    ATAI_LIVE=1 pytest skills/atai-omega-encoder-agent/tests/test_http_contract.py -v -s

Credentials as for the scripts (ATAI_API_KEY, ATAI_API_ENDPOINT, or the nearest .env).
Skipped unless ATAI_LIVE=1.
"""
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

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
sys.path.insert(0, REF)
import atai_api as A  # noqa: E402

WINDOW, ROWS, STEP = 256, 1024, 0.01
CHANNELS = ["torque", "force", "accel"]

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1",
                                reason="live: set ATAI_LIVE=1 (a batch run and a serving deployment, a few minutes)")


class Api:
    def __init__(self):
        self.base = A.api_base()
        self.root = self.base.removesuffix("/api")
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}",
                               "X-Atai-Client": "agent_skills"})

    def call(self, method, path, body=None, ok=(200, 201, 202, 204), **params):
        r = self.s.request(method, self.base + path, json=body, params=params or None, timeout=120)
        assert r.status_code in ok, f"{method} {path}: {r.status_code} {r.text[:300]}"
        return r.json() if r.content else {}

    def wait(self, path, want, timeout_s=900, every_s=5):
        end = time.time() + timeout_s
        while True:
            obj = self.call("GET", path)
            if obj.get("status") in want:
                return obj
            assert obj.get("status") not in {"failed", "error", "cancelled", "stopped"}, f"{path}: {obj}"
            assert time.time() < end, f"{path}: still {obj.get('status')} after {timeout_s} s"
            time.sleep(every_s)


def segments(tag):
    """Two segments, a second apart in time (batch windows are matched to files by start)."""
    out = []
    for i in range(2):
        t = np.arange(ROWS)
        rng = np.random.default_rng(i)
        df = pd.DataFrame({"timestamp": np.round(1000.0 + i * 20 + t * STEP, 4),
                           "torque": np.sin(t / (20 + 5 * i)) + rng.normal(0, 0.1, ROWS),
                           "force": np.cos(t / 50) * (1 + i) + rng.normal(0, 0.1, ROWS),
                           "accel": rng.normal(0, 1, ROWS)})
        out.append((f"oe-http-contract-{tag}-{i}.csv", df))
    return out


def test_batch_and_serving_as_documented():
    api, made = Api(), []
    tag = uuid.uuid4().hex[:6]
    segs = segments(tag)
    per = ROWS // WINDOW
    try:
        # project: POST /projects {name}
        project = api.call("POST", "/projects", {"name": f"skill oe http contract {tag}",
                                                 "description": "HTTP contract test"})["id"]
        made.append(("project", project))
        # blueprint copy: POST /agents/blueprints/omega-embeddings/copy {.., overrides: {values: {window_size, step_size}}}
        key = f"oe-http-{tag}"
        blueprint = api.call("POST", "/agents/blueprints/omega-embeddings/copy", {
            "project_id": project, "blueprint_key": key,
            "overrides": {"values": {"window_size": WINDOW, "step_size": WINDOW}}})["id"]
        made.append(("blueprint", blueprint))
        values = api.call("GET", f"/agents/blueprints/{blueprint}")["document"]["values"]
        assert (values["window_size"], values["step_size"]) == (WINDOW, WINDOW)
        # package: POST /agents/packages {blueprint_ids, target: {kind: platform}, name} -> ready
        package = api.call("POST", "/agents/packages", {"blueprint_ids": [blueprint], "target": {"kind": "platform"},
                                                        "name": key})["id"]
        made.append(("package", package))
        api.wait(f"/agents/packages/{package}", {"ready"})
        # batch deployment -> ready
        batch = api.call("POST", "/agents/deployments", {"package_id": package, "kind": "batch"})["id"]
        made.append(("deployment", batch))
        api.wait(f"/agents/deployments/{batch}", {"ready"})
        # upload: POST /files (multipart); the file id is the file name
        for name, df in segs:
            buf = io.BytesIO()
            df.to_csv(buf, index=False)
            r = api.s.post(f"{api.base}/files", files={"file": (name, buf.getvalue(), "text/csv")}, timeout=300)
            assert r.status_code in (200, 201), f"upload: {r.status_code} {r.text[:300]}"
            assert r.json()["file_id"] == name
        source = [{"type": "file", "id": name, "format": "csv"} for name, _ in segs]
        # a session refuses a value the blueprint does not declare: 422
        r = api.s.post(f"{api.base}/agents/sessions", timeout=120, json={
            "deployment_id": batch, "connectors": {"source": source}, "values": {"no_such_value": 1}})
        assert r.status_code == 422 and "invalid_session_values" in r.text, f"undeclared: {r.status_code} {r.text[:300]}"
        # batch session: POST /agents/sessions {deployment_id, connectors: {source: [{type: file, id, format: csv}]}}
        session = api.call("POST", "/agents/sessions", {"deployment_id": batch, "connectors": {"source": source}})["id"]
        made.append(("session", session))
        api.wait(f"/agents/sessions/{session}", {"completed"}, every_s=10)
        # results: paged; one output per input file; follow next_cursor as `after`
        rows = []
        for _ in range(40):                     # a completed session can briefly return a partial result
            items, after, pages = [], None, 0
            while True:
                page = api.call("GET", f"/agents/sessions/{session}/results", limit=1, **({"after": after} if after else {}))
                items += page["data"]
                pages += 1
                if not page.get("has_more"):
                    break
                after = page["next_cursor"]
            rows = []
            for it in items:
                ref = (it.get("data") or it)["ref"]
                assert ref.startswith("/api/files/"), ref        # a root path, not one under /api
                r = api.s.get(api.root + ref, timeout=120)
                assert r.status_code == 200, f"result: {r.status_code} {r.text[:300]}"
                rows += [json.loads(line) for line in r.text.splitlines() if line.strip()]
            if len(rows) == len(segs) * per:
                break
            time.sleep(15)
        assert pages == len(segs), f"{pages} pages at limit=1 for {len(segs)} files"
        # batch schema: one row per window, channels by column name, 768 floats each
        assert len(rows) == len(segs) * per
        assert {"start_timestamp", "finish_timestamp", *CHANNELS} <= set(rows[0])
        assert all(len(r[c]) == 768 for r in rows for c in CHANNELS)
        by_start = {round(r["start_timestamp"], 4): r for r in rows}
        expected = [round(df.timestamp.iloc[0] + k * WINDOW * STEP, 4) for _, df in segs for k in range(per)]
        assert sorted(by_start) == sorted(expected)

        # serving deployment, then a session with values: POST /agents/sessions {deployment_id, values}
        serving = api.call("POST", "/agents/deployments", {"package_id": package, "kind": "serving"})["id"]
        made.append(("deployment", serving))
        api.wait(f"/agents/deployments/{serving}", {"ready"}, every_s=2)
        live = api.call("POST", "/agents/sessions", {"deployment_id": serving,
                                                     "values": {"window_size": WINDOW, "step_size": WINDOW}})["id"]
        made.append(("session", live))
        api.wait(f"/agents/sessions/{live}", {"running"}, every_s=2)
        for i, (_, df) in enumerate(segs):
            # query: {query: "", events: [{type: data.numeric_array, event_data: {contents: [[ch0..], ..]}}]}
            answer = api.call("POST", f"/agents/sessions/{live}/query", {"query": "", "events": [{
                "type": "data.numeric_array", "event_data": {"contents": [df[c].tolist() for c in CHANNELS]}}]})
            records = sorted(answer["response"]["data"], key=lambda r: r.get("start_timestamp", 0))
            assert len(records) == per
            # serving schema: channel_<i> in the order sent, 768 floats each
            assert {f"channel_{c}" for c in range(len(CHANNELS))} <= set(records[0])
            for k, rec in enumerate(records):
                b = by_start[expected[i * per + k]]
                for c, name in enumerate(CHANNELS):
                    s, t = np.asarray(rec[f"channel_{c}"]), np.asarray(b[name])
                    assert len(s) == 768
                    cos = s @ t / np.linalg.norm(s) / np.linalg.norm(t)
                    assert cos >= 0.9999, f"segment {i} window {k} {name}: cosine {cos:.6f} against batch"
        # a query shorter than the session's window is refused: 500 agent_failed (a 503 before December 2026)
        short = api.s.post(f"{api.base}/agents/sessions/{live}/query", timeout=120, json={"query": "", "events": [{
            "type": "data.numeric_array", "event_data": {"contents": [[0.0] * (WINDOW // 2) for _ in CHANNELS]}}]})
        assert short.status_code == 500 and "agent_failed" in short.text, \
            f"short query: {short.status_code} {short.text[:300]}"
    finally:
        # sessions, then deployments (stopped first), then package, blueprint, project; a 404 means already gone
        for kind, oid in reversed(made):
            if kind == "session":
                api.call("POST", f"/agents/sessions/{oid}/cancel", {}, ok=(200, 202, 204, 404, 409))
                api.call("DELETE", f"/agents/sessions/{oid}", ok=(200, 204, 404))
        for kind, oid in reversed(made):
            if kind == "deployment":
                api.call("POST", f"/agents/deployments/{oid}/stop", {}, ok=(200, 202, 204, 404, 409))
                try:
                    api.wait(f"/agents/deployments/{oid}", {"stopped", "failed"}, timeout_s=300)
                except AssertionError as e:
                    print(f"deployment did not stop: {e}")
                api.call("DELETE", f"/agents/deployments/{oid}", ok=(200, 204, 404))
        paths = {"package": "/agents/packages/", "blueprint": "/agents/blueprints/", "project": "/projects/"}
        for kind in ("package", "blueprint", "project"):
            for k, oid in made:
                if k == kind:
                    api.call("DELETE", paths[kind] + oid, ok=(200, 204, 404))

"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The script runs on the official python client; this test keeps the endpoint table, the output
schema and the verified behaviour in SKILL.md true for anyone calling the API from another
language. It makes a project, a copy of `tva` with the three values, a package, a batch
deployment and a session over the shipped clip whose wrench step is skipped and its SOP,
checks the verdicts, then a serving deployment and a session that answers the same clip
inline, then deletes everything (the uploads stay, as in run_tva_agent.py). The serving clip
is re-encoded with ffmpeg to fit the 2 MiB request cap.

    ATAI_LIVE=1 pytest skills/atai-task-verification-agent/tests/test_http_contract.py -v -s

Credentials as for the script (ATAI_API_KEY, ATAI_API_ENDPOINT, or the nearest .env).
Skipped unless ATAI_LIVE=1. About 30 minutes, most of it model loading.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import pytest
import requests

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
DATA = os.path.join(REF, "sample_data")
sys.path.insert(0, REF)
import run_tva_agent as M  # noqa: E402

pytestmark = [
    pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1",
                       reason="live: set ATAI_LIVE=1 (a batch run and a serving deployment, ~30 min)"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg to shrink the serving clip"),
]
ROW = {"step", "status", "reason", "frame_start", "frame_end", "timestamp_start", "timestamp_end"}
CLIP = os.path.join(DATA, "1_pass_2_pass_3_fail_A.mp4")         # step 3 (the wrench) skipped
SOP = os.path.join(DATA, "oring-numbered.txt")


class Api:
    def __init__(self):
        self.root = M.root()
        self.base = f"{self.root}/api"
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}",
                               "X-Atai-Client": "agent_skills"})

    def call(self, method, path, body=None, ok=(200, 201, 202, 204), timeout=120, **params):
        r = self.s.request(method, self.base + path, json=body, params=params or None, timeout=timeout)
        assert r.status_code in ok, f"{method} {path}: {r.status_code} {r.text[:300]}"
        return r.json() if r.content else {}

    def wait(self, path, want, timeout_s=1800, every_s=10):
        end = time.time() + timeout_s
        while True:
            obj = self.call("GET", path)
            if obj.get("status") in want:
                return obj
            assert obj.get("status") not in {"failed", "cancelled", "stopped"}, f"{path}: {obj}"
            assert time.time() < end, f"{path}: still {obj.get('status')} after {timeout_s} s"
            time.sleep(every_s)

    def upload(self, path, name, ctype):
        """POST /files (multipart, field "file", the declared type); the file_id is the name."""
        with open(path, "rb") as fh:
            r = self.s.post(f"{self.base}/files", timeout=300, files={"file": (name, fh, ctype)})
        assert r.status_code in (200, 201), f"upload: {r.status_code} {r.text[:300]}"
        assert r.json()["file_id"] == name and r.json()["file_uid"].startswith("fil_")
        return name


def test_batch_and_serving_as_documented():
    api, made = Api(), []
    tag = uuid.uuid4().hex[:6]
    tmp = tempfile.mkdtemp()
    sop = M.sop_text(M.load_sop(SOP))
    values = {"max_frames": 64, "size": 224, "max_new_tokens": M.DEFAULT_MAX_NEW_TOKENS}
    key = f"tva-http-{tag}"
    try:
        # project: POST /projects {name, description}
        project = api.call("POST", "/projects", {"name": f"skill tva http contract {tag}",
                                                 "description": "HTTP contract test"})["id"]
        made.append(("project", project))
        # the preflight: every value declared in `values` and wired as ${values.<key>}, a sink
        # format seen to work
        doc = api.call("GET", "/agents/blueprints/tva")["document"]
        assert M.inert_values(doc, values) == []
        assert M.check_sink(doc) is None, M.check_sink(doc)
        # a copy refuses an undeclared value: 400
        r = api.s.post(f"{api.base}/agents/blueprints/tva/copy", timeout=120, json={
            "project_id": project, "blueprint_key": f"{key}-x", "overrides": {"values": {"no_such_value": 1}}})
        assert r.status_code == 400, f"undeclared value: {r.status_code} {r.text[:300]}"
        # copy: POST /agents/blueprints/tva/copy {project_id, blueprint_key, name, overrides: {values}}
        body = M.copy_body(project, key, values)
        blueprint = api.call("POST", "/agents/blueprints/tva/copy", body)["id"]
        made.append(("blueprint", blueprint))
        assert {k: api.call("GET", f"/agents/blueprints/{blueprint}")["document"]["values"][k] for k in values} == values
        # the same key again in the project: 409
        r = api.s.post(f"{api.base}/agents/blueprints/tva/copy", json=body, timeout=120)
        assert r.status_code == 409, f"key in use: {r.status_code} {r.text[:300]}"
        # found again by key: GET /agents/blueprints?project_id=…&key=…
        found = api.call("GET", "/agents/blueprints", project_id=project, key=key)["data"]
        assert [b["id"] for b in found if b.get("blueprint_key") == key] == [blueprint]
        # package: POST /agents/packages {blueprint_ids, target: {kind: platform}, name} -> ready
        package = api.call("POST", "/agents/packages", M.package_body(blueprint, key))["id"]
        made.append(("package", package))
        api.wait(f"/agents/packages/{package}", {"ready"}, timeout_s=900, every_s=5)
        # batch deployment -> ready
        batch = api.call("POST", "/agents/deployments", M.deployment_body(package, "batch"))["id"]
        made.append(("deployment", batch))
        api.wait(f"/agents/deployments/{batch}", {"ready"}, every_s=3)
        # the video as video/mp4 and the SOP as text/plain, under one stem
        v_name, s_name = M.pair_names(CLIP, SOP, f"http-{tag}")
        api.upload(CLIP, v_name, "video/mp4")
        api.upload(SOP, s_name, "text/plain")
        source = M.session_body(batch, v_name, s_name)["connectors"]["source"]
        assert {s["format"] for s in source} == {"mp4", "txt"}
        # a batch session refuses a value the blueprint does not declare: 422
        r = api.s.post(f"{api.base}/agents/sessions", timeout=120, json={
            "deployment_id": batch, "connectors": {"source": source}, "values": {"no_such_value": 1}})
        assert r.status_code == 422, f"undeclared session value: {r.status_code} {r.text[:300]}"
        assert r.json()["errors"][0]["code"] == "invalid_session_values", r.text[:300]
        # batch session: POST /agents/sessions {deployment_id, connectors: {source: [mp4, txt]}}
        session = api.call("POST", "/agents/sessions", {"deployment_id": batch, "connectors": {"source": source}})["id"]
        made.append(("session", session))
        api.wait(f"/agents/sessions/{session}", {"completed"}, every_s=20)
        # events: newest first, with created_at and message; a session has no /logs
        events = api.call("GET", f"/agents/sessions/{session}/events", limit=100)["data"]
        assert events and all("created_at" in e and "message" in e for e in events)
        assert events[0]["created_at"] >= events[-1]["created_at"]
        r = api.s.get(f"{api.base}/agents/sessions/{session}/logs", timeout=60)
        assert r.status_code == 404, f"/logs: {r.status_code}"
        # results: one JSON document; its ref is a root path, and under …/api it is a 404
        items = api.call("GET", f"/agents/sessions/{session}/results")["data"]
        ref = (items[-1].get("data") or items[-1])["ref"]
        assert ref.startswith("/api/files/"), ref
        assert api.s.get(api.base + ref, timeout=120).status_code == 404
        doc = None
        for _ in range(40):                     # a completed session can briefly hold a partial file
            r = api.s.get(api.root + ref, timeout=120)
            assert r.status_code == 200, f"result: {r.status_code} {r.text[:300]}"
            try:
                doc = json.loads(r.text)
                break
            except ValueError:
                time.sleep(15)
        assert isinstance(doc, dict) and isinstance(doc["results"], list), doc
        assert doc["id"].startswith(os.path.splitext(v_name)[0])
        rows = doc["results"]
        assert rows and all(set(row) >= ROW for row in rows), rows
        assert {row["status"] for row in rows} <= set(M.STATUSES)
        assert {row["step"] for row in rows} <= {0, 1, 2}                          # 0-based
        print(f"\nbatch: {[(r['step'], r['status']) for r in rows]}")

        # serving deployment and a session with no connectors -> running
        serving = api.call("POST", "/agents/deployments", M.deployment_body(package, "serving"))["id"]
        made.append(("deployment", serving))
        t0 = time.time()
        api.wait(f"/agents/deployments/{serving}", {"ready"}, timeout_s=2400, every_s=15)
        print(f"serving: ready after {time.time() - t0:.0f} s")
        live = api.call("POST", "/agents/sessions", M.session_body(serving))["id"]
        made.append(("session", live))
        api.wait(f"/agents/sessions/{live}", {"running"}, every_s=5)
        # query: {model: tv, query: <the SOP>, file_ids: ["base64:<the mp4's bytes>"]}, under 2 MiB
        small = os.path.join(tmp, "small.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", CLIP, "-vf", "scale=640:480",
                        "-c:v", "libx264", "-crf", "28", "-an", small], check=True)
        body = M.query_body(open(small, "rb").read(), sop)
        assert len(json.dumps(body)) < M.SERVING_BODY_CAP
        answer = api.call("POST", f"/agents/sessions/{live}/query", body, timeout=130)
        rows = answer["response"]["data"]
        assert isinstance(rows, list) and rows and all(set(row) >= ROW for row in rows), answer
        print(f"serving: {[(r['step'], r['status']) for r in rows]}")
        # a request over 2 MiB is refused: 400 invalid_request_body
        big = dict(body, file_ids=["base64:" + "A" * (M.SERVING_BODY_CAP + 1024)])
        r = api.s.post(f"{api.base}/agents/sessions/{live}/query", json=big, timeout=130)
        assert r.status_code == 400 and "invalid_request_body" in r.text, f"over 2 MiB: {r.status_code} {r.text[:300]}"
        # a cancelled session answers 409
        api.call("POST", f"/agents/sessions/{live}/cancel", {})
        r = api.s.post(f"{api.base}/agents/sessions/{live}/query", json=body, timeout=130)
        assert r.status_code == 409, f"after cancel: {r.status_code} {r.text[:300]}"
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
                    api.wait(f"/agents/deployments/{oid}", {"stopped", "failed"}, timeout_s=300, every_s=5)
                except AssertionError as e:
                    print(f"deployment did not stop: {e}")
                api.call("DELETE", f"/agents/deployments/{oid}", ok=(200, 204, 404))
        paths = {"package": "/agents/packages/", "blueprint": "/agents/blueprints/", "project": "/projects/"}
        for kind in ("package", "blueprint", "project"):
            for k, oid in made:
                if k == kind:
                    api.call("DELETE", paths[kind] + oid, ok=(200, 204, 404))
        shutil.rmtree(tmp, ignore_errors=True)

"""The HTTP contract in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the lifecycle table, the request
and the reply in SKILL.md true for anyone calling the API from another language. It makes a
project, a copy of `interpretation-agent`, a package, a serving deployment (a GPU for a few
minutes) and a session, sends the sample request, checks the reply, then deletes everything.

    ATAI_LIVE=1 pytest skills/atai-interpretation-agent/tests/test_http_contract.py -v -s

Credentials as for the scripts (ATAI_API_KEY, ATAI_API_ENDPOINT, or the nearest .env).
Skipped unless ATAI_LIVE=1.
"""
import os
import sys
import time
import uuid

import pytest
import requests

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
sys.path.insert(0, REF)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_request as br  # noqa: E402
import ia_api  # noqa: E402
from test_interpretation_agent import sample_body  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1",
                                reason="live: set ATAI_LIVE=1 (uses a GPU for a few minutes)")


class Api:
    def __init__(self):
        self.base = ia_api.api()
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


def test_lifecycle_query_and_reply_as_documented():
    api, made = Api(), []
    tag = uuid.uuid4().hex[:6]
    try:
        # 1 project: POST /projects {name}
        project = api.call("POST", "/projects", {"name": f"skill http contract {tag}"})["id"]
        made.append(("project", project))
        # 2 blueprint: POST /agents/blueprints/interpretation-agent/copy {project_id, blueprint_key, name}
        blueprint = api.call("POST", "/agents/blueprints/interpretation-agent/copy",
                             {"project_id": project, "blueprint_key": f"http-contract-{tag}",
                              "name": "HTTP contract test"})["id"]
        made.append(("blueprint", blueprint))
        assert blueprint.startswith("blp_")
        # 3 package: POST /agents/packages {blueprint_ids, target: {kind: platform}, name} -> ready
        package = api.call("POST", "/agents/packages", {"blueprint_ids": [blueprint], "target": {"kind": "platform"},
                                                        "name": "HTTP contract test"})["id"]
        made.append(("package", package))
        api.wait(f"/agents/packages/{package}", {"ready"})
        # 4 deployment: POST /agents/deployments {package_id, kind: serving} -> ready
        deployment = api.call("POST", "/agents/deployments", {"package_id": package, "kind": "serving"})["id"]
        made.append(("deployment", deployment))
        api.wait(f"/agents/deployments/{deployment}", {"ready"}, every_s=10)
        # 5 session: POST /agents/sessions {deployment_id} -> running
        session = api.call("POST", "/agents/sessions", {"deployment_id": deployment})["id"]
        made.append(("session", session))
        api.wait(f"/agents/sessions/{session}", {"running"})

        # 6 query: the request as documented, checked first by the skill's own rules
        body = sample_body()
        assert br.check(body) == ([], [])
        for attempt in range(8):                    # 429 busy / 503 not ready: try again
            r = api.s.post(f"{api.base}/agents/sessions/{session}/query", json=body, timeout=120)
            if r.status_code not in (429, 503):
                break
            time.sleep(min(30, 2 ** attempt))
        assert r.status_code == 200, f"query: {r.status_code} {r.text[:300]}"
        reply = r.json()

        # the reply, as documented
        assert reply["status"] == "completed"
        assert isinstance(reply["query_response_time_ms"], (int, float))
        assert reply["response"]["status"] == "completed" and reply["response"]["query_id"]
        data = reply["response"]["data"]
        assert data["id"] == body["request"]["id"]
        assert isinstance(data["text"], str) and data["text"].strip()
        assert data["usage"]["prompt_tokens"] > 0 and data["usage"]["completion_tokens"] > 0

        # every object refuses unknown fields (400)
        bad = sample_body()
        bad["request"]["context"]["notes"] = "not a field"
        r = api.s.post(f"{api.base}/agents/sessions/{session}/query", json=bad, timeout=120)
        assert r.status_code == 400, f"unknown field: {r.status_code} {r.text[:300]}"
    finally:
        # 7 stop, then delete in the order each frees the next; a 404 means already gone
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

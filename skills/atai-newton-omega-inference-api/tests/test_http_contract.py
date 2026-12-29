"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the endpoint table, the request
and response shapes and the session rules in SKILL.md true for anyone calling the API from
another language. It opens one session, cancels it, and uploads nothing.

    ATAI_LIVE=1 pytest skills/atai-newton-omega-inference-api/tests/test_http_contract.py -v

Credentials as for the scripts (ATAI_API_KEY, ATAI_API_ENDPOINT, or the nearest .env).
Skipped unless ATAI_LIVE=1.
"""
import math
import os
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "references"))
import _common  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1", reason="live: set ATAI_LIVE=1")

MODEL, WINDOW, DIM = "omega-embedding", 256, 768


def series(channels, length):
    return [[(c + 1) * math.sin(t / (5 + c)) + 0.001 * t for t in range(length)] for c in range(channels)]


def body(contents):
    return {"model": MODEL, "query": "",
            "events": [{"type": "data.numeric_array", "event_data": {"contents": contents}}]}


def largest_difference(a, b):
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b))


class Api:
    def __init__(self):
        self.base = _common.make_client().api_endpoint      # {API_BASE}: the root plus /api
        self.headers = {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "X-Atai-Client": "agent_skills"}

    def post(self, path, payload=None, want=(200, 201)):
        r = requests.post(self.base + path, headers=self.headers, json=payload, timeout=120)
        assert r.status_code in want, f"{path}: {r.status_code} {r.text[:300]}"
        return r.json() if r.content else {}

    def rows(self, path, contents):
        out = self.post(path, body(contents))["response"]
        assert out["success"], out
        return out["response"]


@pytest.fixture(scope="module")
def api():
    return Api()


@pytest.fixture(scope="module")
def session(api):
    ses = api.post("/inference/sessions", {"model": MODEL, "values": {"window_size": WINDOW, "step_size": WINDOW}})["id"]
    yield ses
    api.post(f"/inference/sessions/{ses}/cancel", want=(200, 201, 204, 409))


def test_one_row_per_window_channels_concatenated(api, session):
    path, data = f"/inference/sessions/{session}/query", series(3, WINDOW)
    rows = api.rows(path, data)
    assert [len(r) for r in rows] == [3 * DIM]
    for c in range(3):                              # each channel is embedded on its own
        alone = api.rows(path, [data[c]])[0]
        assert largest_difference(alone, rows[0][c * DIM:(c + 1) * DIM]) < 1e-3


def test_longer_input_is_cut_and_the_rest_dropped(api, session):
    path, data = f"/inference/sessions/{session}/query", series(1, 2 * WINDOW + 100)
    rows = api.rows(path, data)
    assert len(rows) == 2
    assert largest_difference(rows[1], api.rows(path, [data[0][WINDOW:2 * WINDOW]])[0]) < 1e-3


def test_shorter_input_fails_without_a_message(api, session):
    out = api.post(f"/inference/sessions/{session}/query", body(series(1, WINDOW - 1)))["response"]
    assert out["success"] is False and not out["response"]


def test_without_a_session_the_window_is_1024(api):
    assert [len(r) for r in api.rows("/inference/query", series(2, 1024))] == [2 * DIM]


def test_unknown_session_value_is_refused(api):
    refused = api.post("/inference/sessions", {"model": MODEL, "values": {"no_such_value": 1}}, want=(422,))
    assert refused["errors"][0]["code"] == "invalid_session_values"


def test_cancelled_session_answers_409(api):
    ses = api.post("/inference/sessions", {"model": MODEL, "values": {"window_size": 16, "step_size": 16}})["id"]
    api.post(f"/inference/sessions/{ses}/cancel", want=(200, 201, 204))
    gone = api.post(f"/inference/sessions/{ses}/query", body(series(1, 16)), want=(409,))
    assert gone["errors"][0]["code"] == "session_not_running"

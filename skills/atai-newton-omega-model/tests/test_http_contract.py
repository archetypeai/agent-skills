"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the request and response shapes and
the window-length rules in SKILL.md true for anyone calling the API from another language.
Stateless calls only: nothing is created or uploaded.

    ATAI_LIVE=1 pytest skills/atai-newton-omega-model/tests/test_http_contract.py -v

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

MODEL, DIM = "OmegaEncoder::omega_embeddings_1_4", 768


def series(channels, length):
    return [[(c + 1) * math.sin(t / (5 + c)) + 0.001 * t for t in range(length)] for c in range(channels)]


class Api:
    def __init__(self):
        self.base = _common.make_client().api_endpoint      # {API_BASE}: the root plus /api
        self.headers = {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "X-Atai-Client": "agent_skills"}

    def query(self, want=200, **body):
        r = requests.post(f"{self.base}/lens/query", headers=self.headers, json=body, timeout=600)
        assert r.status_code == want, f"{r.status_code} {r.text[:300]}"
        return r.json()["response"] if want == 200 else r.json()["errors"][0]["code"]

    def embed(self, contents, **fields):
        return self.query(query="", model=MODEL, normalize_input=False, **fields,
                          events=[{"type": "data.numeric_array", "event_data": {"contents": contents}}])


@pytest.fixture(scope="module")
def api():
    return Api()


def test_one_channel_comes_back_flat(api):
    out = api.embed(series(1, 1024))
    assert len(out["response"]) == DIM and isinstance(out["response"][0], float)
    assert not out["warning_messages"]


def test_several_channels_come_back_as_rows(api):
    assert [len(row) for row in api.embed(series(3, 256))["response"]] == [DIM] * 3


@pytest.mark.parametrize("length, warning", [
    (256, "less than 1024, padding with zeros"),
    (15, "less than 16"),
    (1025, "greater than 1024, truncating to the last 1024 points"),
])
def test_window_length_warnings(api, length, warning):
    out = api.embed(series(1, length))
    assert len(out["response"]) == DIM and warning in out["warning_messages"][0]


def test_only_the_last_1024_points_count(api):
    long = series(1, 1200)
    a, b = api.embed(long)["response"], api.embed([long[0][-1024:]])["response"]
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-3


def test_model_id_needs_its_prefix(api):
    assert api.query(want=400, query="", model="omega_embeddings_1_4", events=[]) == "invalid_model_version"

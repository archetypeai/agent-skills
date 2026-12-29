"""The HTTP call in SKILL.md, sent as written, with plain HTTP and no client.

    ATAI_LIVE=1 pytest skills/atai-newton-omegarf-inference-api/tests/test_http_contract.py -v

Credentials as for the scripts. Skipped unless ATAI_LIVE=1.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "references"))
import omegarf_api as api  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1", reason="live: set ATAI_LIVE=1")

EVENTS = [api.iq_event(np.exp(2j * np.pi * f * np.arange(256)), 28e6, 2.44e9) for f in (0.01, 0.2)]


def post(body, want=200):
    base = api.make_client().api_endpoint                  # {root}/api; also loads .env
    headers = {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "X-Atai-Client": "agent_skills"}
    r = requests.post(f"{base}/inference/signals/embeddings", headers=headers, json=body, timeout=120)
    assert r.status_code == want, f"{r.status_code} {r.text[:300]}"
    return r


def test_events_inside_inputs():
    a = post({"model": api.MODEL, "inputs": [{"events": EVENTS}], "readout": "mean"}).json()
    assert a["dim"] == api.DIM and [(d["index"], d["input"], d["event"]) for d in a["data"]] == [(0, 0, 0), (1, 0, 1)]
    assert all(len(d["embedding"]) == api.DIM for d in a["data"])


def test_top_level_events_is_refused():
    assert "inputs" in post({"model": api.MODEL, "events": EVENTS}, want=400).text


def test_the_client_sends_what_the_route_takes():
    assert api.embed(api.make_client(), EVENTS).shape == (2, api.DIM)

"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

Keeps the Omega session calls and the Nemotron chat call in SKILL.md true for anyone writing them
in another language. It opens one Omega session, cancels it, and uploads nothing. The Omega
details are covered by atai-newton-omega-inference-api's own contract test.

    ATAI_LIVE=1 pytest skills/atai-newton-omega-nvidia-nemotron/tests/test_http_contract.py -v

Credentials as for the scripts: ATAI_API_KEY and ATAI_API_ENDPOINT, plus NVIDIA_API_KEY for the
Nemotron tests, or the nearest .env. Skipped unless ATAI_LIVE=1.
"""
import json
import math
import os
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "references"))
import _common  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1", reason="live: set ATAI_LIVE=1")


def omega_post(path, payload=None, want=(200, 201)):
    base = _common.make_client().api_endpoint           # {API_BASE}: the root plus /api
    headers = {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "X-Atai-Client": "agent_skills"}
    r = requests.post(base + path, headers=headers, json=payload, timeout=120)
    assert r.status_code in want, f"{path}: {r.status_code} {r.text[:300]}"
    return r.json() if r.content else {}


def nemotron_post(payload):
    _common.load_dotenv_if_available()
    if not os.environ.get("NVIDIA_API_KEY"):
        pytest.skip("NVIDIA_API_KEY is not set")
    r = requests.post(f"{_common.nvidia_endpoint()}/chat/completions", json=payload, timeout=120,
                      headers={"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}"})
    assert r.status_code == 200, f"{r.status_code} {r.text[:300]}"
    return r.json()


def test_omega_session_embeds_all_channels_in_one_query():
    window = [[(c + 1) * math.sin(t / (5 + c)) for t in range(256)] for c in range(3)]
    body = {"model": "omega-embedding", "query": "",
            "events": [{"type": "data.numeric_array", "event_data": {"contents": window}}]}
    ses = omega_post("/inference/sessions",
                     {"model": "omega-embedding", "values": {"window_size": 256, "step_size": 256}})["id"]
    try:
        out = omega_post(f"/inference/sessions/{ses}/query", body)["response"]
        assert out["success"] and [len(row) for row in out["response"]] == [3 * 768]
    finally:
        omega_post(f"/inference/sessions/{ses}/cancel", want=(200, 201, 204, 409))
    gone = omega_post(f"/inference/sessions/{ses}/query", body, want=(409,))
    assert gone["errors"][0]["code"] == "session_not_running"


def test_nemotron_answers_json_with_reasoning_off():
    reply = nemotron_post({
        "model": _common.nemotron_model(),
        "messages": [{"role": "system", "content": 'Return ONLY a JSON object: {"warmer": "a" or "b"}'},
                     {"role": "user", "content": json.dumps({"a": {"temp_c": 20}, "b": {"temp_c": 80}})}],
        "temperature": 0.2, "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    message = reply["choices"][0]["message"]
    assert _common.parse_json(message["content"])["warmer"] == "b"
    assert not message.get("reasoning_content") and "<think>" not in message["content"]

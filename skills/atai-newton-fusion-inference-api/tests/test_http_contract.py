"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the three endpoints, their
request and response shapes and the refusals in SKILL.md true for anyone calling the API from
another language. It uploads one small image and deletes it.

    ATAI_LIVE=1 pytest skills/atai-newton-fusion-inference-api/tests/test_http_contract.py -v

Credentials as for the scripts (ATAI_API_KEY, ATAI_API_ENDPOINT, or the nearest .env).
Skipped unless ATAI_LIVE=1.
"""
import base64
import os
import sys
import uuid
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "references"))
import _common  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1", reason="live: set ATAI_LIVE=1")

C26, FUSION = "newton-c-2.6", "newton-fusion-1.0"
ASSETS = Path(__file__).resolve().parents[2] / "atai-newton-fusion-model" / "references" / "sample_assets"
SYSTEM = "Whatever the user says, reply with exactly one word: PINEAPPLE"


def b64(name):
    return base64.b64encode((ASSETS / name).read_bytes()).decode()


IMAGE = "wind-turbines-small.jpg"
CLIP = "1_pass_2_pass_3_pass_B_small.mp4"


class Api:
    def __init__(self):
        self.base = _common.make_client().api_endpoint      # {API_BASE}: the root plus /api
        self.headers = {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "X-Atai-Client": "agent_skills"}

    def post(self, path, payload, want=200):
        r = requests.post(f"{self.base}/inference/{path}", headers=self.headers, json=payload, timeout=180)
        assert r.status_code == want, f"{path}: {r.status_code} {r.text[:300]}"
        return r.json()

    def query(self, **fields):
        out = self.post("query", fields)["response"]
        assert out["success"], out
        return out["response"][0]

    def chat(self, model, content, **fields):
        reply = self.post("chat/completions", {"model": model, "messages": [{"role": "user", "content": content}],
                                               "max_tokens": 100, **fields})
        return reply["choices"][0]["message"]["content"]

    def respond(self, model, content, **fields):
        reply = self.post("responses", {"model": model, "input": [{"role": "user", "content": content}],
                                        "max_output_tokens": 100, **fields})
        return "".join(p["text"] for item in reply["output"] if item["type"] == "message" for p in item["content"])


@pytest.fixture(scope="module")
def api():
    return Api()


def test_system_turn_on_all_three(api):
    assert "PINEAPPLE" in api.query(model=C26, query="What is 2 + 2?", system_prompt=SYSTEM, max_new_tokens=20)
    reply = api.post("chat/completions", {"model": C26, "max_tokens": 20, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": "What is 2 + 2?"}]})
    assert "PINEAPPLE" in reply["choices"][0]["message"]["content"]
    assert "PINEAPPLE" in api.respond(C26, [{"type": "input_text", "text": "What is 2 + 2?"}], instructions=SYSTEM)


def test_image_on_chat_and_responses(api):
    uri = f"data:image/jpeg;base64,{b64(IMAGE)}"
    ask = "What machines are in this image? One sentence."
    assert "turbine" in api.chat(C26, [{"type": "image_url", "image_url": {"url": uri}},
                                       {"type": "text", "text": ask}]).lower()
    assert "turbine" in api.respond(C26, [{"type": "input_image", "image_url": uri},
                                          {"type": "input_text", "text": ask}]).lower()


def test_images_on_query(api):
    pair = [f"base64:{b64(n)}" for n in ("assembly_before.png", "assembly_after.png")]
    assert "turbine" in api.query(model=C26, query="What machines are in this image? One sentence.",
                                  file_ids=[f"base64:{b64(IMAGE)}"], max_new_tokens=100).lower()
    assert api.query(model=C26, query="What changed between the two images?", file_ids=pair, max_new_tokens=100)


def test_video_on_all_three(api):
    clip, ask = b64(CLIP), "What tool is used in this video? One sentence."
    uri = f"data:video/mp4;base64,{clip}"
    answers = [api.query(model=C26, query=ask, file_ids=[f"base64:{clip}"], max_new_tokens=100),
               api.chat(C26, [{"type": "video_url", "video_url": {"url": uri}}, {"type": "text", "text": ask}]),
               api.respond(C26, [{"type": "input_video", "video_url": uri}, {"type": "input_text", "text": ask}])]
    assert all("wrench" in a.lower() for a in answers), answers


def test_fusion_no_think_with_media(api):
    uri = f"data:image/jpeg;base64,{b64(IMAGE)}"
    text = api.chat(FUSION, [{"type": "image_url", "image_url": {"url": uri}},
                             {"type": "text", "text": "What is in this image? One sentence. /no_think"}])
    answer, thinking = _common.split_thinking(text)
    assert answer and not thinking, text


@pytest.mark.parametrize("extra", [
    {"events": [{"type": "data.base64_img", "event_data": {"contents": "IMAGE", "mime_type": "image/jpeg"}}]},
    {"multi_image": True},
    {"max_frames": 32},
    {"presence_penalty": 0.5},
    {"stream": True},
], ids=["image-event", "multi_image", "max_frames", "presence_penalty", "stream"])
def test_refused_on_query(api, extra):
    if "events" in extra:
        extra = {"events": [{"type": "data.base64_img",
                             "event_data": {"contents": b64(IMAGE), "mime_type": "image/jpeg"}}]}
    api.post("query", {"model": C26, "query": "Describe this.", "max_new_tokens": 20, **extra}, want=400)


def test_repetition_penalty(api):
    ask = "Write the word alpha 200 times, separated by spaces."
    chat = [api.chat(C26, ask, temperature=0, **extra).count("alpha") for extra in ({}, {"repetition_penalty": 1.8})]
    assert chat[1] < chat[0] / 2, chat
    api.post("responses", {"model": C26, "input": ask, "max_output_tokens": 20, "repetition_penalty": 1.1}, want=400)


def test_fusion_reasoning_is_apart_from_the_answer(api):
    ask = "Three pumps A, B, C: A is faster than B, C is slower than B. Rank them."
    reply = api.post("responses", {"model": FUSION, "input": ask, "max_output_tokens": 4096})
    assert {item["type"] for item in reply["output"]} <= {"reasoning", "message"}
    assert "<think>" not in _common.extract_text(reply)
    message = api.post("chat/completions", {"model": FUSION, "max_tokens": 4096,
                                            "messages": [{"role": "user", "content": ask}]})["choices"][0]["message"]
    assert message["content"] and "<think>" not in message["content"]


def test_session_values(api):
    image = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64(IMAGE)}"}}
    body = {"model": C26, "max_tokens": 20, "messages": [{"role": "user", "content": [
        image, {"type": "text", "text": "What is this?"}]}]}
    default = api.post("chat/completions", body)["usage"]["prompt_tokens"]
    api.post("sessions", {"model": C26, "values": {"max_frames": 64}}, want=422)
    api.post("sessions", {"model": C26, "values": {"num_frames": 129}}, want=422)
    session = api.post("sessions", {"model": C26, "values": {"num_frames": 64, "image_size": None}}, want=201)["id"]
    try:
        assert api.post(f"sessions/{session}/chat/completions", body)["usage"]["prompt_tokens"] > default
        clip = [f"base64:{b64(CLIP)}"]
        out = api.post(f"sessions/{session}/query", {"model": C26, "query": "What tool is used? One sentence.",
                                                     "file_ids": clip, "max_new_tokens": 60})["response"]
        assert "wrench" in out["response"][0].lower(), out
    finally:
        api.post(f"sessions/{session}/cancel", {})
        r = requests.delete(f"{api.base}/inference/sessions/{session}", headers=api.headers, timeout=60)
        assert r.ok, r.text[:300]


def test_uploaded_image_on_all_three(api):
    name = f"http-contract-{uuid.uuid4().hex[:8]}.jpg"
    ask = "What machines are in this image? One sentence."
    r = requests.post(f"{api.base}/files", headers=api.headers, timeout=120,
                      files={"file": (name, (ASSETS / IMAGE).read_bytes(), "image/jpeg")})
    assert r.ok, r.text[:300]
    uid = r.json()["file_uid"]
    try:
        answers = [api.query(model=C26, query=ask, file_ids=[uid], max_new_tokens=100),
                   api.chat(C26, [{"type": "image_url", "image_url": {"url": uid}}, {"type": "text", "text": ask}]),
                   api.respond(C26, [{"type": "input_image", "file_id": uid}, {"type": "input_text", "text": ask}])]
        assert all("turbine" in a.lower() for a in answers), answers
        api.post("query", {"model": C26, "query": ask, "file_ids": [name], "max_new_tokens": 20}, want=400)
    finally:
        _common.make_client().files.local.delete(name)      # by filename, not by uid


def test_direct_query_model_id_is_unknown(api):
    api.post("query", {"model": "Newton::c2_6_8b_fp8_260424d7a55d5e", "query": "Hi", "max_new_tokens": 5}, want=404)

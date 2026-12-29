"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the request shape per modality and
the refusals in SKILL.md true for anyone calling the API from another language. It uploads three
small files under unique names and deletes them.

    ATAI_LIVE=1 pytest skills/atai-newton-fusion-model/tests/test_http_contract.py -v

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

MODEL = "Newton::c2_6_8b_fp8_260424d7a55d5e"
ASSETS = Path(__file__).resolve().parent.parent / "references" / "sample_assets"
SYSTEM = "Whatever the user says, reply with exactly one word: PINEAPPLE"


def image(name, mime="image/png"):
    data = base64.b64encode((ASSETS / name).read_bytes()).decode()
    return {"type": "data.base64_img", "event_data": {"contents": data, "mime_type": mime}}


PAIR = ("assembly_before.png", "assembly_after.png")


class Api:
    def __init__(self):
        self.base = _common.make_client().api_endpoint      # {API_BASE}: the root plus /api
        self.headers = {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "X-Atai-Client": "agent_skills"}

    def query(self, want=200, **body):
        r = requests.post(f"{self.base}/lens/query", headers=self.headers, json=body, timeout=600)
        assert r.status_code == want, f"{r.status_code} {r.text[:300]}"
        return r.json()["response"] if want == 200 else r.json()["errors"][0]["code"]

    def ask(self, question, **fields):
        return self.query(query=question, model=MODEL, max_new_tokens=100, **fields)["response"][0]


@pytest.fixture(scope="module")
def api():
    return Api()


@pytest.fixture(scope="module")
def files(api):
    """Upload as SKILL.md does: {kind: the answer's file_id and file_uid}."""
    tag, made, out = uuid.uuid4().hex[:8], [], {}
    try:
        for kind, ext, mime, data in (
            ("txt", "txt", "text/plain", b"Pump 7 vibration reading: 48213 units.\n"),
            ("image", "jpg", "image/jpeg", (ASSETS / "wind-turbines-small.jpg").read_bytes()),
            ("video", "mp4", "video/mp4", (ASSETS / "1_pass_2_pass_3_pass_B_small.mp4").read_bytes()),
        ):
            name = f"http-contract-{tag}.{ext}"
            r = requests.post(f"{api.base}/files", headers=api.headers, files={"file": (name, data, mime)}, timeout=120)
            assert r.ok, r.text[:300]
            made.append(name)
            out[kind] = r.json()
        yield out
    finally:
        for name in made:
            _common.make_client().files.local.delete(name)


def test_system_turn_goes_in_instruction_prompt(api):
    assert "PINEAPPLE" in api.ask("What is 2 + 2?", instruction_prompt=SYSTEM)
    assert "PINEAPPLE" not in api.ask("What is 2 + 2?", system_prompt=SYSTEM)


def test_text_file(api, files):
    answer = api.ask("What is the vibration reading of pump 7? Reply with only the number.",
                     file_ids=[files["txt"]["file_id"]])
    assert "48213" in answer


def test_image_by_filename_and_inline(api, files):
    ask = "What machines are in this image? One sentence."
    assert "turbine" in api.ask(ask, file_ids=[files["image"]["file_id"]]).lower()
    assert "turbine" in api.ask(ask, events=[image("wind-turbines-small.jpg", "image/jpeg")]).lower()


def test_file_uid_is_refused(api, files):
    code = api.query(want=400, query="Describe this.", model=MODEL, file_ids=[files["image"]["file_uid"]])
    assert code == "unsupported_file_type"


def test_video(api, files):
    assert "wrench" in api.ask("What tool is used in this video? One sentence.",
                               file_ids=[files["video"]["file_id"]], max_frames=32).lower()


def test_several_images_need_a_mode(api):
    events = [image(name) for name in PAIR]
    assert api.ask("What changed between the two images?", events=events, multi_image=True)
    assert api.ask("Describe the video.", events=events, multi_image=False,
                   query_metadata={"raw_fps": 1.0, "frames_indices": [0, 1], "total_num_frames": 2})
    assert api.query(want=500, query="What changed?", model=MODEL, events=events) == "query_failed"


@pytest.mark.parametrize("model", ["c2_6_8b_fp8_260424d7a55d5e", "Newton::c2_6_8b_260424d7a55d5e"])
def test_model_id_variants_are_refused(api, model):
    assert api.query(want=400, query="Hi", model=model) == "invalid_model_version"

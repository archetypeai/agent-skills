"""The HTTP calls in SKILL.md, sent as written, with plain HTTP and no client.

The scripts run on the official python client; this test keeps the paths, bodies and replies in
SKILL.md true for anyone calling the API from another language. It starts no job: it reads
finished ones, checks an inference job's inputs with the validation endpoint, and sends one
create the API must refuse. The file it uploads is deleted.

    ATAI_LIVE=1 pytest skills/atai-newton-omega-fine-tuning/tests/test_http_contract.py -v

Credentials as for the scripts. Skipped unless ATAI_LIVE=1. Tests that read a finished
fine-tune are skipped in an org that has none.
"""
import os
import sys
import time
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "references"))
import omega_ft as api  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("ATAI_LIVE") != "1", reason="live: set ATAI_LIVE=1")


ROW_1, ROW_2 = ("timestamp,s1\n" + "".join(f"{t},{t * k}\n" for t in range(32)) for k in (0.1, 0.2))


def call(method, path, want=200, **kwargs):
    base = api.client().api_endpoint                       # {root}/api
    headers = {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "X-Atai-Client": "agent_skills"}
    r = requests.request(method, base + path, headers=headers, timeout=120, **kwargs)
    assert r.status_code == want, f"{method} {path}: {r.status_code} {r.text[:300]}"
    return r


@pytest.fixture(scope="module")
def finished():
    """The newest successful omega fine-tune of this org."""
    after = None
    for _ in range(10):
        params = {"model": "omega", "limit": 100, **({"after": after} if after else {})}
        page = call("GET", "/fine-tuning/jobs", params=params).json()
        for job in page["data"]:
            if job["model"] == "omega" and api.succeeded(job):
                return job
        after = page.get("next_cursor")
        if not page["has_more"]:
            break
    pytest.skip("no finished omega fine-tune in this org")


@pytest.fixture(scope="module")
def uploaded():
    name = f"http-contract-{int(time.time())}.csv"

    def send(text):
        return call("POST", "/files", files={"file": (name, text, "text/csv")}).json()
    first, second = send(ROW_1), send(ROW_2)
    yield name, first, second
    call("DELETE", f"/files/delete/{name}")


def test_lists_are_newest_first_and_follow_the_cursor():
    first = call("GET", "/fine-tuning/jobs", params={"limit": 2}).json()
    assert {"data", "has_more", "next_cursor"} <= set(first)
    if not first["has_more"]:
        pytest.skip("fewer than three jobs")
    second = call("GET", "/fine-tuning/jobs", params={"limit": 2, "after": first["next_cursor"]}).json()
    created = [j["created_at"] for j in first["data"] + second["data"]]
    assert created == sorted(created, reverse=True)
    assert not {j["id"] for j in first["data"]} & {j["id"] for j in second["data"]}


def test_a_create_without_a_name_is_refused():
    call("POST", "/fine-tuning/jobs", want=422, json={"model": "omega"})


def test_upload_returns_the_name_and_the_same_name_replaces(uploaded):
    name, first, second = uploaded
    assert first["file_id"] == second["file_id"] == name
    assert first["file_uid"] != second["file_uid"]
    assert call("GET", f"/files/download/{name}").text == ROW_2


def test_the_worker_messages_are_in_logs_not_events(finished):
    kinds = {feed: {e["type"] for e in call("GET", f"/fine-tuning/jobs/{finished['id']}/{feed}",
                                            params={"limit": 1000}).json()["data"]} for feed in ("events", "logs")}
    assert "job.completed" in kinds["events"] & kinds["logs"]
    assert "training" in kinds["logs"] - kinds["events"]


def test_finished_job_and_checkpoints(finished):
    assert finished["base_model_tag"].startswith("newton-omega") and finished["fine_tuned_model"] is None
    checkpoints = call("GET", f"/fine-tuning/jobs/{finished['id']}/checkpoints").json()["data"]
    assert checkpoints and all(c["id"].startswith("ckp_") and "macro_f1" in c["metrics"] for c in checkpoints)
    by_step = sorted(checkpoints, key=lambda c: c["step"])
    assert api.best_checkpoint(checkpoints) == by_step[-1]
    scores = [c["metrics"]["macro_f1"] for c in by_step]
    assert scores == sorted(scores)                        # one is saved each time validation improves


def valid_inputs(body, port):
    """The validation endpoint takes a job body without `name` and `pipeline_type`."""
    body = {k: body[k] for k in ("pipeline_key", "inputs", "parameters")}
    checked = call("POST", "/batch/jobs/inputs/validation", json=body).json()["inputs"]
    return [i["valid"] for i in checked[port]]


def test_inference_ports_and_body(uploaded):
    pipelines = call("GET", "/batch/registry/pipelines", params={"limit": 100}).json()["data"]
    ports = next(p["inputs"] for p in pipelines if p["pipeline_key"] == api.PIPELINE)
    assert ports["worker.n_shots"]["required"] is True
    assert {"worker.inference", "worker.fine_tune_checkpoint"} <= set(ports)

    def check(columns):
        body = api.inference_body([uploaded[0]], [(uploaded[0], "normal")], "ckp_" + "0" * 26, "http-contract", columns,
                                  window=16)
        return valid_inputs(body, "worker.inference")
    assert check(["s1"]) == [True]
    assert check(["no_such_column"]) == [False]

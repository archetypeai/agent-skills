"""Network-free tests for the Interpretation Agent scripts.

    pytest skills/atai-interpretation-agent/tests/ -v
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from archetypeai import ApiError

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
sys.path.insert(0, REF)
import build_request as br  # noqa: E402
import cleanup  # noqa: E402
import ia_api  # noqa: E402
import interpret  # noqa: E402

SAMPLE = Path(REF) / "sample_data"
CONTRIB = ["logic__real_value__fan_exahust_air", "logic__real_value__fan_fresh_air"]


def sample_body(**kw) -> dict:
    window = br.records(pd.read_csv(SAMPLE / "ahu1_window.csv"))
    ref = br.records(pd.read_csv(SAMPLE / "ahu1_reference.csv"), channels=list(window["data"]))
    ctx = json.loads((SAMPLE / "ahu1_context.json").read_text())
    args = {"references": {"normal": ref}, "contributing": CONTRIB, "request_id": "ahu1_ep1", **kw}
    return br.build(window, ctx, "anomaly", **args)


# --- records -------------------------------------------------------------------

def test_records_are_columnar_epoch_ms_f32():
    rec = br.records(pd.read_csv(SAMPLE / "ahu1_window.csv"))
    assert rec["format"] == "columnar"
    assert rec["schema"]["timestamp"] == {"name": "time", "ty": "epoch_ms"}
    assert all(v["dtype"] == "f32" for v in rec["schema"]["variates"])
    assert len(rec["data"]) == 20 and len(rec["timestamps"]) == 24
    assert rec["timestamps"][0] == 1560247200 * 1000                  # seconds became ms
    assert rec["timestamps"][1] - rec["timestamps"][0] == 300_000      # 5 min


def test_records_keep_milliseconds_and_pick_channels():
    df = pd.DataFrame({"timestamp": [1_700_000_000_000, 1_700_000_001_000], "a": [1, 2], "b": [3, 4]})
    rec = br.records(df, channels=["b"])
    assert rec["timestamps"] == [1_700_000_000_000, 1_700_000_001_000] and list(rec["data"]) == ["b"]
    assert br.records(df, time_unit="ms")["timestamps"][0] == 1_700_000_000_000


@pytest.mark.parametrize("df,kw", [
    (pd.DataFrame({"time": [1], "a": [1.0]}), {}),                            # no timestamp column
    (pd.DataFrame({"timestamp": [1], "a": [1.0]}), {"channels": ["z"]}),     # unknown channel
    (pd.DataFrame({"timestamp": [1, 2], "a": [1.0, None]}), {}),             # an empty value
])
def test_records_refuse_bad_input(df, kw):
    with pytest.raises(SystemExit):
        br.records(df, **kw)


# --- the request ---------------------------------------------------------------

def test_sample_request_passes_every_check():
    errs, warns = br.check(sample_body())
    assert errs == [] and warns == []


def test_request_has_the_documented_shape():
    doc = sample_body()["request"]
    assert list(doc) == ["id", "detection", "context"]
    assert list(doc["detection"]) == ["predicted_state", "window", "contributing_channels"]
    assert list(doc["context"]) == ["sensor_metadata", "state_definitions", "references", "background_state"]
    assert doc["detection"]["window"]["schema"]["timestamp"] == {"name": "time", "ty": "epoch_ms"}


def test_background_defaults_to_the_only_reference():
    body = sample_body()
    assert body["request"]["context"]["background_state"] == "normal"
    assert body["request"]["id"] == "ahu1_ep1"
    assert body["request"]["detection"]["contributing_channels"] == CONTRIB


def test_no_reference_is_allowed_with_a_note():
    body = sample_body(references={})
    errs, warns = br.check(body)
    assert errs == [] and "background_state" not in body["request"]["context"]
    assert any("no reference" in w for w in warns)


def mutate(fn):
    body = sample_body()
    fn(body["request"])
    return br.check(body)[0]


@pytest.mark.parametrize("fn,expect", [
    (lambda r: r["detection"].update(evidence="x"), "unknown field `evidence`"),
    (lambda r: r["context"].update(notes="x"), "unknown field `notes`"),
    (lambda r: r["context"]["sensor_metadata"][CONTRIB[0]].update(unit="x"), "unknown field `unit`"),
    (lambda r: r["context"]["state_definitions"]["normal"].update(example="x"), "unknown field `example`"),
    (lambda r: r["detection"].update(predicted_state="leak"), "not a defined state"),
    (lambda r: r["context"].update(background_state="leak"), "not a defined state"),
    (lambda r: r["context"]["references"].pop("normal"), "has no reference"),
    (lambda r: r["detection"].update(contributing_channels=["nope"]), "not a window channel"),
    (lambda r: r["detection"].update(confidence=1.5), "not within [0, 1]"),
    (lambda r: r["detection"]["window"]["schema"]["timestamp"].update(ty="epoch_s"), "epoch_ms"),
    (lambda r: r["detection"]["window"].update(timestamps=[t // 1000 for t in r["detection"]["window"]["timestamps"]]),
     "look like seconds"),
    (lambda r: r["detection"]["window"]["data"][CONTRIB[0]].pop(), "values for 24 timestamps"),
    (lambda r: r["detection"].update(evidence_timestamps=[1]), "outside the window"),
    (lambda r: r["context"]["state_definitions"]["normal"].pop("definition"), "`definition` is required"),
    (lambda r: r["context"]["sensor_metadata"][CONTRIB[0]].pop("units"), "`units` is required"),
])
def test_check_refuses_what_the_platform_refuses(fn, expect):
    errs = mutate(fn)
    assert any(expect in e for e in errs), errs


def test_body_knobs_are_allowed_and_others_refused():
    body = sample_body()
    body.update(max_new_tokens=64, temperature=0.0, max_wait_time_sec=30)
    assert br.check(body)[0] == []
    body["model"] = "x"
    assert any("unknown field `model`" in e for e in br.check(body)[0])


def test_warns_on_undocumented_channels_and_a_partial_reference():
    body = sample_body()
    ctx = body["request"]["context"]
    ctx["sensor_metadata"].pop(CONTRIB[1])
    ref = ctx["references"]["normal"]
    ref["schema"]["variates"] = ref["schema"]["variates"][:5]
    ref["data"] = {v["name"]: ref["data"][v["name"]] for v in ref["schema"]["variates"]}
    errs, warns = br.check(body)
    assert errs == []
    assert any("no sensor_metadata" in w for w in warns) and any("lacks 15" in w for w in warns)


def test_cli_writes_the_sample_request(tmp_path, monkeypatch):
    out = tmp_path / "req.json"
    monkeypatch.setattr(sys, "argv", [
        "build_request.py", "--window", str(SAMPLE / "ahu1_window.csv"),
        "--reference", f"normal={SAMPLE / 'ahu1_reference.csv'}", "--context", str(SAMPLE / "ahu1_context.json"),
        "--state", "anomaly", "--contributing", ",".join(CONTRIB), "--id", "ahu1_ep1", "--out", str(out)])
    assert br.main() == 0
    assert json.loads(out.read_text()) == sample_body()


def test_cli_stops_on_an_error(tmp_path, monkeypatch):
    out = tmp_path / "req.json"
    monkeypatch.setattr(sys, "argv", [
        "build_request.py", "--window", str(SAMPLE / "ahu1_window.csv"), "--context", str(SAMPLE / "ahu1_context.json"),
        "--state", "leak", "--out", str(out)])
    assert br.main() == 1 and not out.exists()


def test_bare_document_is_wrapped(tmp_path):
    p = tmp_path / "doc.json"
    p.write_text(json.dumps(sample_body()["request"]))
    assert interpret.load(p) == sample_body()


def test_expected_answer_quotes_the_definition_figures():
    a = json.loads((SAMPLE / "ahu1_expected_answer.json").read_text())
    assert "0.08" in a["text"] and "1.00" in a["text"] and "normal state" not in a["text"].lower()


# --- the client ----------------------------------------------------------------

@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ia_api, "_LOADED", False)
    for k in ("ATAI_API_KEY", "ATAI_API_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


@pytest.mark.parametrize("ep", ["https://x.example", "https://x.example/", "https://x.example/api", "https://x.example/v0.5"])
def test_root_accepts_either_endpoint_form(env, monkeypatch, ep):
    monkeypatch.setenv("ATAI_API_KEY", "k" * 20)
    monkeypatch.setenv("ATAI_API_ENDPOINT", ep)
    assert ia_api.root() == "https://x.example" and ia_api.api() == "https://x.example/api"


def test_shell_wins_over_dotenv(env, monkeypatch):
    (env / ".env").write_text("ATAI_API_KEY=from-file\nATAI_API_ENDPOINT=https://file.example\n")
    monkeypatch.setenv("ATAI_API_KEY", "from-shell")
    ia_api.load_dotenv()
    assert os.environ["ATAI_API_KEY"] == "from-shell" and os.environ["ATAI_API_ENDPOINT"] == "https://file.example"


def test_placeholder_key_is_refused(env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "<your API key>")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example")
    with pytest.raises(SystemExit):
        ia_api.root()


def test_client_takes_the_key_from_dotenv(env, monkeypatch):
    (env / ".env").write_text("ATAI_API_KEY=from-file\nATAI_API_ENDPOINT=https://file.example\n")
    made = {}

    class FakeClient:
        def __init__(self, key, api_endpoint, client):
            made.update(key=key, endpoint=api_endpoint, client=client)
            self.agents = SimpleNamespace(sessions=SimpleNamespace(list=lambda limit: {"data": []}))
    monkeypatch.setattr(ia_api, "ArchetypeAI", FakeClient)
    monkeypatch.setattr(ia_api, "_CLIENT", None)
    ia_api.client()
    assert made == {"key": "from-file", "endpoint": "https://file.example/api", "client": "agent_skills"}


def test_not_found_reads_the_platform_error_code():
    assert ia_api.not_found(ApiError({"errors": [{"code": "not_found", "message": "Session not found"}]}))
    assert not ia_api.not_found(ApiError({"errors": [{"code": "conflict", "message": "in use"}]}))
    assert not ia_api.not_found(ApiError("plain text"))


def test_status_of_is_none_once_gone_and_raises_otherwise():
    def get(oid):
        raise ApiError({"errors": [{"code": "not_found" if oid == "gone" else "forbidden"}]})
    assert ia_api.status_of(lambda oid: {"status": "ready"}, "x") == "ready"
    assert ia_api.status_of(get, "gone") is None
    with pytest.raises(ApiError):
        ia_api.status_of(get, "other")


def test_list_all_follows_the_cursor():
    pages = {None: {"data": [1, 2], "has_more": True, "next_cursor": "c1"},
             "c1": {"data": [3], "has_more": False}}
    seen = []

    def list_fn(limit, after, **filters):
        seen.append((after, filters))
        return pages[after]
    assert ia_api.list_all(list_fn, project_id="prj_1") == [1, 2, 3]
    assert seen == [(None, {"project_id": "prj_1"}), ("c1", {"project_id": "prj_1"})]


def test_settled_stops_on_a_failed_object():
    assert ia_api.settled({"status": "ready"}, {"ready"}, "x")["status"] == "ready"
    with pytest.raises(SystemExit, match="no capacity"):
        ia_api.settled({"status": "failed", "error": "no capacity"}, {"ready"}, "x")


# --- cleanup -------------------------------------------------------------------

def test_cleanup_plan_takes_every_deployment_of_the_package(monkeypatch):
    deployments = [{"id": "dpl_old", "package_id": "pkg_1"}, {"id": "dpl_new", "package_id": "pkg_1"},
                   {"id": "dpl_other", "package_id": "pkg_2"}]
    sessions = {"dpl_old": [{"id": "ses_a", "deployment_id": "dpl_old"}], "dpl_new": []}
    page = lambda data: {"data": data, "has_more": False}  # noqa: E731
    fake = SimpleNamespace(agents=SimpleNamespace(
        deployments=SimpleNamespace(list=lambda limit, after, package_id: page(deployments)),
        sessions=SimpleNamespace(list=lambda limit, after, deployment_id: page(sessions.get(deployment_id, [])))))
    monkeypatch.setattr(ia_api, "client", lambda: fake)
    plan = cleanup.plan_for({"deployment": "dpl_new", "package": "pkg_1", "blueprint": "blp_1",
                             "project": "prj_1", "sessions": ["ses_b"]})
    assert plan == [("session", "ses_a"), ("session", "ses_b"), ("deployment", "dpl_new"),
                    ("deployment", "dpl_old"), ("package", "pkg_1"), ("blueprint", "blp_1"), ("project", "prj_1")]


def test_gone_counts_an_object_already_deleted():
    def delete(oid):
        raise ApiError({"errors": [{"code": "not_found" if oid == "gone" else "conflict"}]})
    assert cleanup.gone(lambda oid: {}, "x") and cleanup.gone(delete, "gone")
    assert not cleanup.gone(delete, "held")

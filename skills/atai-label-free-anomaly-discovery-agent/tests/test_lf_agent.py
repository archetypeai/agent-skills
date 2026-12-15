"""Network-free tests for the Label-Free Anomaly Discovery agent scripts.

    pytest skills/atai-label-free-anomaly-discovery-agent/tests/ -v
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from archetypeai import ApiError

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
sys.path.insert(0, REF)
import discover  # noqa: E402
import grade  # noqa: E402
import od_api  # noqa: E402
import review  # noqa: E402

SAMPLE = Path(REF) / "sample_data" / "metropt3_2020-07-08_2020-07-16.csv"


# --- the request ---------------------------------------------------------------

def test_values_default_to_every_column_and_no_overlap():
    v = discover.build_values(["timestamp", "a", "b"], "timestamp", None, 360, None, {})
    assert v == {"timestamp_column": "timestamp", "data_columns": ["a", "b"], "window_size": 360, "step_size": 360}
    v = discover.build_values(["t", "a", "b"], "t", "b", 64, 32, {"contamination": 0.01})
    assert v["data_columns"] == ["b"] and v["step_size"] == 32 and v["contamination"] == 0.01



def test_sensor_attribution_sets_od_attribution_value():
    v = discover.build_values(["timestamp", "a"], "timestamp", None, 360, None, {}, attribution=True)
    assert v["attribution"] is True
    assert "attribution" not in discover.build_values(["timestamp", "a"], "timestamp", None, 360, None, {})


@pytest.mark.parametrize("header,ts,chans,window", [
    (["time", "a"], "timestamp", None, 360),      # no timestamp column
    (["timestamp", "a"], "timestamp", "z", 360),  # unknown channel
    (["timestamp", "a"], "timestamp", None, 8),   # under Omega's 16
    (["timestamp", "a"], "timestamp", None, 2048),
])
def test_values_reject_bad_input(header, ts, chans, window):
    with pytest.raises(SystemExit):
        discover.build_values(header, ts, chans, window, None, {})


def input_file(path, n, step=10, gap_after=None):
    t = 1_600_000_000 + np.arange(n) * step
    if gap_after:
        t[gap_after:] += 3600
    pd.DataFrame({"timestamp": t, "a": np.arange(n, dtype=float)}).to_csv(path, index=False)
    return path


def od_output(path, src, values, rows=None):
    """What od writes: a row per window tiled from row 0."""
    ts = pd.read_csv(src).timestamp.to_numpy()
    w, s = values["window_size"], values["step_size"]
    n = (len(ts) - w) // s + 1 if rows is None else rows
    idx = np.arange(n) * s
    pd.DataFrame({"finish_timestamp": ts[idx + w - 1].astype(float), "start_timestamp": ts[idx].astype(float),
                  "predicted_label": "normal", "invalid": "false", "anomaly_score": 1.0}).to_csv(path, index=False)
    return path


def test_output_check_counts_windows_and_coverage(tmp_path):
    v = discover.build_values(["timestamp", "a"], "timestamp", None, 100, None, {})
    src = input_file(tmp_path / "in.csv", 1050)
    assert discover.expected_windows(src, v)[0] == 10
    assert discover.check_output(od_output(tmp_path / "ok.csv", src, v), src, v) == ""
    assert "expected 10" in discover.check_output(od_output(tmp_path / "short.csv", src, v, rows=7), src, v)
    v2 = {**v, "step_size": 50}
    assert discover.expected_windows(src, v2)[0] == 20


def test_attribution_check_wants_every_sensor_adding_up_to_the_score(tmp_path):
    v = {"data_columns": ["a", "b"]}
    o = pd.DataFrame({"invalid": ["false", "false", "true"], "anomaly_score": [1.5, 0.9, np.nan],
                      "sensor_score_a": [0.4, -0.2, np.nan], "sensor_score_b": [0.1, 0.1, np.nan]})
    o.to_csv(p := tmp_path / "ok.csv", index=False)
    assert discover.check_attribution(p, v) == ""                      # invalid windows have none
    o.drop(columns="sensor_score_b").to_csv(p := tmp_path / "missing.csv", index=False)
    assert "no sensor_score_b" in discover.check_attribution(p, v)
    o.assign(sensor_score_a=np.nan).to_csv(p := tmp_path / "skipped.csv", index=False)
    assert "2 valid windows without" in discover.check_attribution(p, v)
    o.assign(sensor_score_a=[0.9, -0.2, np.nan]).to_csv(p := tmp_path / "off.csv", index=False)
    assert "miss anomaly_score - 1 by up to 0.5" in discover.check_attribution(p, v)


def test_attribution_skipped_reads_the_session_events(monkeypatch):
    pages = {None: {"data": [{"level": "info", "message": "completed"}], "next_cursor": "c1"},
             "c1": {"data": [{"level": "warn", "message": "sensor attribution skipped: requires metric l1 or l2"}]}}
    fake = SimpleNamespace(sessions=SimpleNamespace(get_events=lambda sid, limit=None, after=None: pages[after]))
    monkeypatch.setattr(od_api, "agents", lambda: fake)
    assert "requires metric l1 or l2" in discover.attribution_skipped("ses_1")   # on the second page
    pages["c1"]["data"] = [{"level": "info", "message": "running"}]
    assert discover.attribution_skipped("ses_1") == ""


def test_top_agrees_counts_a_tie_for_first():
    share = pd.Series({"Reservoirs": 0.26, "TP3": 0.26, "H1": 0.18})   # one pressure read twice
    assert review.top_agrees(share, "TP3") and review.top_agrees(share, "Reservoirs")
    assert not review.top_agrees(share, "H1") and not review.top_agrees(share, "TP2")


# --- credentials ----------------------------------------------------------------

@pytest.fixture
def fresh_env(monkeypatch, tmp_path):
    monkeypatch.setattr(od_api, "_LOADED", False)
    monkeypatch.setattr(od_api, "_CLIENT", None)
    for k in ("ATAI_API_KEY", "ATAI_API_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_shell_wins_over_dotenv_which_is_found_upwards(fresh_env, monkeypatch):
    (fresh_env / ".env").write_text('ATAI_API_KEY="sk-from-dotenv"\nATAI_API_ENDPOINT=https://x.example/api\n')
    sub = fresh_env / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    monkeypatch.setenv("ATAI_API_KEY", "sk-from-shell")
    assert od_api.root() == "https://x.example"           # not in the shell: from the .env
    assert os.environ["ATAI_API_KEY"] == "sk-from-shell"


def test_client_is_tagged_and_takes_the_key_from_dotenv(fresh_env, monkeypatch):
    """Every platform call names agent_skills as its X-Atai-Client, so the platform
    attributes skill traffic to the skills rather than to an unknown client."""
    (fresh_env / ".env").write_text("ATAI_API_KEY=from-file\nATAI_API_ENDPOINT=https://file.example\n")
    made = {}

    class FakeClient:
        def __init__(self, key, api_endpoint, client):
            made.update(key=key, endpoint=api_endpoint, client=client)
            self.agents = SimpleNamespace(sessions=SimpleNamespace(list=lambda limit: {"data": []}))
    monkeypatch.setattr(od_api, "ArchetypeAI", FakeClient)
    od_api.client()
    assert made == {"key": "from-file", "endpoint": "https://file.example/api", "client": "agent_skills"}


def test_a_refused_key_says_so(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example")

    def refuse(limit):
        raise ApiError({"errors": [{"code": "unauthorized"}]})

    class FakeClient:
        def __init__(self, *a, **k):
            self.agents = SimpleNamespace(sessions=SimpleNamespace(list=refuse))
    monkeypatch.setattr(od_api, "ArchetypeAI", FakeClient)
    with pytest.raises(SystemExit, match="not accepted"):
        od_api.client()


def test_not_found_reads_the_platform_error_code():
    assert od_api.not_found(ApiError({"errors": [{"code": "not_found", "message": "Session not found"}]}))
    assert not od_api.not_found(ApiError({"errors": [{"code": "conflict", "message": "in use"}]}))
    assert not od_api.not_found(ApiError("plain text"))


def test_status_of_and_gone_treat_a_missing_object_as_done():
    def get(oid):
        raise ApiError({"errors": [{"code": "not_found" if oid == "gone" else "forbidden"}]})
    assert od_api.status_of(lambda oid: {"status": "ready"}, "x") == "ready"
    assert od_api.status_of(get, "gone") is None
    with pytest.raises(ApiError):
        od_api.status_of(get, "other")
    assert od_api.gone(get, "gone") and not od_api.gone(get, "other")


def test_list_all_follows_the_cursor():
    pages = {None: {"data": [1, 2], "has_more": True, "next_cursor": "c1"},
             "c1": {"data": [3], "has_more": False}}
    seen = []

    def list_fn(limit, after, **filters):
        seen.append((after, filters))
        return pages[after]
    assert od_api.list_all(list_fn, deployment_id="dpl_1") == [1, 2, 3]
    assert seen == [(None, {"deployment_id": "dpl_1"}), ("c1", {"deployment_id": "dpl_1"})]


def test_wait_polls_through_a_dropped_connection(monkeypatch):
    import requests
    monkeypatch.setattr(od_api.time, "sleep", lambda s: None)
    answers = iter([requests.ConnectionError("reset"), {"status": "running"}, {"status": "completed"}])

    def get(oid):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    assert od_api.wait(get, "ses_1", {"completed"})["status"] == "completed"
    with pytest.raises(SystemExit, match="failed"):
        od_api.wait(lambda oid: {"status": "failed", "error": "boom"}, "ses_2", {"completed"})

    def refused(oid):
        raise ApiError({"errors": [{"code": "forbidden"}]})
    with pytest.raises(ApiError):                          # a refusal is not polled through
        od_api.wait(refused, "ses_3", {"completed"})


def test_only_no_answer_or_a_5xx_is_worth_trying_again():
    import requests
    from archetypeai import _errors
    assert od_api.transient(requests.ConnectionError("reset"))
    assert od_api.transient(ValueError("Request failed after 3 attempts"))   # a client before 26.12.7.0
    if hasattr(_errors, "ApiConnectionError"):
        assert od_api.transient(_errors.ApiConnectionError("timed out"))
        assert od_api.transient(ApiError({"errors": []}, status_code=502))
        assert not od_api.transient(ApiError({"errors": [{"code": "not_found"}]}, status_code=404))
    assert not od_api.transient(ApiError({"errors": [{"code": "conflict"}]}))


def test_upload_sends_the_file_under_the_given_name(fresh_env, monkeypatch, tmp_path):
    sent = []

    def upload(path):
        sent.append((Path(path).name, Path(path).read_text()))
        return {"file_id": Path(path).name}
    monkeypatch.setattr(od_api, "client", lambda: SimpleNamespace(files=SimpleNamespace(
        local=SimpleNamespace(upload=upload))))
    csv = tmp_path / "a.csv"
    csv.write_text("t,x\n0,1\n")
    assert od_api.upload(csv, "od-a-20261207T000000Z.csv") == "od-a-20261207T000000Z.csv"
    assert sent == [("od-a-20261207T000000Z.csv", "t,x\n0,1\n")]


def test_endpoint_forms_and_placeholder(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    for ep in ["https://x.example", "https://x.example/", "https://x.example/api", "https://x.example/v0.5"]:
        monkeypatch.setenv("ATAI_API_ENDPOINT", ep)
        assert od_api.root() == "https://x.example"
    monkeypatch.setenv("ATAI_API_KEY", "<your API key>")
    with pytest.raises(SystemExit):
        od_api.root()


def test_result_ref_is_joined_to_the_root(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example/api")
    seen = []

    def download(url):
        seen.append(url)
        return SimpleNamespace(status_code=200, content=b"csv", text="")
    fake = SimpleNamespace(
        agents=SimpleNamespace(sessions=SimpleNamespace(
            get_results=lambda sid: {"data": [{"data": {"ref": "/api/files/fil_1/content"}}]})),
        files=SimpleNamespace(local=SimpleNamespace(requests_download=download)))
    monkeypatch.setattr(od_api, "client", lambda: fake)
    assert od_api.download_result("ses_1") == b"csv"
    assert seen[-1] == "https://x.example/api/files/fil_1/content"      # not /api/api/...


# --- post-processing ------------------------------------------------------------

def scored(flags, scores, step_s=3600):
    n = len(flags)
    start = 1_600_000_000 + np.arange(n) * step_s
    return pd.DataFrame({"start_timestamp": start.astype(float), "finish_timestamp": (start + step_s - 10).astype(float),
                         "predicted_label": np.where(flags, "anomaly", "normal"), "invalid": "false",
                         "anomaly_score": scores})


def test_episodes_merge_back_to_back_windows_only():
    o = scored([0, 1, 1, 0, 1, 1, 1, 0, 0, 1], np.ones(10))
    assert review.episodes(o, max_gap_s=10) == [[1, 2], [4, 5, 6], [9]]


def test_auroc():
    assert grade.auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert grade.auroc(np.array([1.0]), np.array([1.0])) == 0.5
    assert np.isnan(grade.auroc(np.array([]), np.array([1.0])))
    assert grade.to_epoch("1970-01-01 00:01") == 60 and grade.to_epoch("120") == 120


def test_review_and_grade_on_a_synthetic_run(tmp_path, capsys):
    n, w = 60, 6                                     # 60 windows of 6 rows at 600 s: 1 h each
    t = 1_600_000_000 + np.arange(n * w) * 600
    x = np.random.default_rng(0).normal(0, 1, (n * w, 2))
    x[30 * w:33 * w, 0] += 8                         # an event in windows 30-32
    src = tmp_path / "in.csv"
    pd.DataFrame({"timestamp": t, "a": x[:, 0], "b": x[:, 1]}).to_csv(src, index=False)
    flags = np.zeros(n, bool)
    flags[30:33] = True
    flags[2] = True                                  # one flag 28 h before: outside --lead-h 24
    scores = np.where(flags, 3.0, 1.0)
    scores[30] = 5.0
    scores[2] = 2.0
    out = tmp_path / "out"
    (out / "discover").mkdir(parents=True)
    o = scored(flags, scores)
    o["start_timestamp"] = t[::w].astype(float)
    o["finish_timestamp"] = t[w - 1::w].astype(float)
    o.to_csv(out / "discover" / "od-in.csv", index=False)
    (out / "discover_state.json").write_text(json.dumps({
        "values": {"timestamp_column": "timestamp", "data_columns": ["a", "b"], "window_size": w, "step_size": w},
        "runs": {str(src): {"output": str(out / "discover" / "od-in.csv")}}}))
    assert review.main(["--out", str(out)]) == 0
    eps = json.loads((out / "review" / "review.json").read_text())["in.csv"]
    assert [e["windows"] for e in eps] == [3, 1] and eps[0]["stands_out"].startswith("a level +")
    assert "attribution" not in eps[0]
    o["sensor_score_a"] = np.where(flags, (scores - 1) * 0.75, 0.0)   # od's split: a carries the event
    o["sensor_score_b"] = (scores - 1) - o.sensor_score_a
    o.to_csv(out / "discover" / "od-in.csv", index=False)
    assert review.main(["--out", str(out)]) == 0
    eps = json.loads((out / "review" / "review.json").read_text())["in.csv"]
    assert eps[0]["attribution"] == {"a": 0.75, "b": 0.25} and eps[0]["top_agrees"]
    assert "od: a 75%, b 25%" in capsys.readouterr().out
    ev = tmp_path / "events.csv"
    pd.DataFrame({"name": ["incident"], "start": [str(pd.Timestamp(t[30 * w], unit="s"))],
                  "end": [str(pd.Timestamp(t[33 * w - 1], unit="s"))]}).to_csv(ev, index=False)
    assert grade.main(["--out", str(out), "--events", str(ev)]) == 0
    g = json.loads((out / "grade" / "grade.json").read_text())["files"]["in.csv"]
    assert g["events"][0]["auroc"] == 1.0 and g["events"][0]["flagged"] == 3
    assert [e["event"] for e in g["episodes"]] == ["incident", None]


def test_a_review_budget_keeps_the_top_episodes_and_names_a_contamination(tmp_path, capsys):
    n, w = 336, 6                                    # two weeks of 1 h windows (6 rows at 600 s)
    t = 1_600_000_000 + np.arange(n * w) * 600
    src = tmp_path / "in.csv"
    pd.DataFrame({"timestamp": t, "a": np.random.default_rng(1).normal(0, 1, n * w)}).to_csv(src, index=False)
    scores = np.full(n, 1.0) + np.arange(n) * 1e-4
    for k, i in enumerate((20, 80, 140, 200)):       # four separate flagged hours, the first highest
        scores[i] = 5.0 - k
    o = scored(scores > 1.5, scores)
    o["start_timestamp"] = t[::w].astype(float)
    o["finish_timestamp"] = t[w - 1::w].astype(float)
    out = tmp_path / "out"
    (out / "discover").mkdir(parents=True)
    o.to_csv(out / "discover" / "od-in.csv", index=False)
    (out / "discover_state.json").write_text(json.dumps({
        "values": {"timestamp_column": "timestamp", "data_columns": ["a"], "window_size": w, "step_size": w},
        "runs": {str(src): {"output": str(out / "discover" / "od-in.csv")}}}))
    assert review.main(["--out", str(out), "--episodes-per-week", "1"]) == 0
    eps = json.loads((out / "review" / "review.json").read_text())["in.csv"]
    assert [e["reviewed"] for e in eps] == [True, True, False, False]    # 1 a week over 2 weeks
    out_text = capsys.readouterr().out
    assert "contamination 0.005 " in out_text and "gives 2 episodes" in out_text   # the top 2 hours
    ev = tmp_path / "events.csv"
    pd.DataFrame({"name": ["late"], "start": [t[200 * w]], "end": [t[201 * w - 1]]}).to_csv(ev, index=False)
    assert grade.main(["--out", str(out), "--events", str(ev)]) == 0
    g = json.loads((out / "grade" / "grade.json").read_text())["files"]["in.csv"]
    assert g["events"][0]["reviewed_as"] is None and "not in the review list" in capsys.readouterr().out


def test_sample_is_a_valid_od_input():
    d = pd.read_csv(SAMPLE)
    assert list(d.columns) == ["timestamp", "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
                               "Motor_current"]
    assert (np.diff(d.timestamp) % 10 == 0).all() and np.isfinite(d.iloc[:, 1:].to_numpy()).all()
    v = discover.build_values(list(d.columns), "timestamp", None, 360, None, {})
    assert discover.expected_windows(SAMPLE, v)[0] == 156

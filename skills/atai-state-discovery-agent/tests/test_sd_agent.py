"""Network-free tests for the State Discovery agent scripts.

    pytest skills/atai-state-discovery-agent/tests/ -v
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
import compare  # noqa: E402
import discover  # noqa: E402
import map as state_map  # noqa: E402
import review  # noqa: E402
import sd_api  # noqa: E402

SAMPLE = Path(REF) / "sample_data"
W = 32


# --- the request ---------------------------------------------------------------

def test_values_default_to_every_column_and_no_overlap():
    h = ["timestamp", "a", "b"]
    v = discover.build_values([h, h], "timestamp", None, 256, None, {})
    assert v == {"timestamp_column": "timestamp", "data_columns": ["a", "b"], "window_size": 256, "step_size": 256}
    v = discover.build_values([h], "timestamp", "b", 64, 32, {"n_states": 5}, embeddings=True)
    assert v["data_columns"] == ["b"] and v["step_size"] == 32 and v["n_states"] == 5 and v["output_embeddings"] is True


@pytest.mark.parametrize("headers,chans,window", [
    ([["time", "a"]], None, 256),                              # no timestamp column
    ([["timestamp", "a"], ["timestamp", "b"]], None, 256),     # the files differ
    ([["timestamp", "a"], ["timestamp", "b"]], "a", 256),      # a channel missing from one file
    ([["timestamp", "a"]], None, 8),                           # under Omega's 16
    ([["timestamp", "a"]], None, 2048),
])
def test_values_reject_bad_input(headers, chans, window):
    with pytest.raises(SystemExit):
        discover.build_values(headers, "timestamp", chans, window, None, {})


def recording(path, n, start=1_700_000_000.0, moving=None, seed=0):
    """n rows at 50 Hz: still, but for the windows in `moving`, which shake."""
    x = np.random.default_rng(seed).normal(0, 1, (n, 2)) * 0.01
    for i in moving or []:
        x[i * W:(i + 1) * W] *= 100
    pd.DataFrame({"timestamp": np.round(start + np.arange(n) / 50, 2), "a": x[:, 0], "b": x[:, 1]}).to_csv(path, index=False)
    return path


def sd_output(starts, state="state_0", invalid=False):
    return pd.DataFrame({"finish_timestamp": starts + (W - 1) / 50, "start_timestamp": starts, "state_id": state,
                         "invalid": invalid})


VALUES = {"timestamp_column": "timestamp", "data_columns": ["a", "b"], "window_size": W, "step_size": W}


def test_outputs_are_matched_to_files_by_time_in_any_order(tmp_path):
    a = recording(tmp_path / "a.csv", 10 * W + 5)
    b = recording(tmp_path / "b.csv", 6 * W, start=1_700_000_001.0)               # overlaps a in time
    starts = {"a": discover.window_starts(a, VALUES), "b": discover.window_starts(b, VALUES)}
    assert [len(v) for v in starts.values()] == [10, 6]
    discover.check_inputs(starts)
    table, problem = discover.match_outputs([sd_output(starts["b"], "state_1"), sd_output(starts["a"])], starts)
    assert problem == "" and list(table.file) == ["a"] * 10 + ["b"] * 6
    assert set(table[table.file == "b"].state_id) == {"state_1"}
    _, problem = discover.match_outputs([sd_output(starts["a"][:7]), sd_output(starts["b"])], starts)
    assert "no complete output for a" in problem                                   # still being written


def test_files_that_cannot_be_told_apart_are_refused(tmp_path):
    a = discover.window_starts(recording(tmp_path / "a.csv", 4 * W), VALUES)
    with pytest.raises(SystemExit, match="same window times"):
        discover.check_inputs({"a": a, "b": a.copy()})
    with pytest.raises(SystemExit, match="shorter than one window"):
        discover.check_inputs({"a": a[:0]})


def test_embeddings_follow_the_valid_windows(tmp_path):
    cell = json.dumps([1.0] * 768)
    t = pd.DataFrame({"invalid": [False, True, False], "embedding_a": [cell, np.nan, cell], "embedding_b": [cell, np.nan, cell]})
    discover.save_embeddings(tmp_path / "e.npz", t, ["a", "b"])
    assert np.load(tmp_path / "e.npz")["embeddings"].shape == (2, 2, 768)


# --- credentials ----------------------------------------------------------------

@pytest.fixture
def fresh_env(monkeypatch, tmp_path):
    monkeypatch.setattr(sd_api, "_LOADED", False)
    monkeypatch.setattr(sd_api, "_CLIENT", None)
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
    assert sd_api.root() == "https://x.example"           # not in the shell: from the .env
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
    monkeypatch.setattr(sd_api, "ArchetypeAI", FakeClient)
    sd_api.client()
    assert made == {"key": "from-file", "endpoint": "https://file.example/api", "client": "agent_skills"}


def test_a_refused_key_says_so(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example")

    def refuse(limit):
        raise ApiError({"errors": [{"code": "unauthorized"}]})

    class FakeClient:
        def __init__(self, *a, **k):
            self.agents = SimpleNamespace(sessions=SimpleNamespace(list=refuse))
    monkeypatch.setattr(sd_api, "ArchetypeAI", FakeClient)
    with pytest.raises(SystemExit, match="not accepted"):
        sd_api.client()


def test_not_found_reads_the_platform_error_code():
    assert sd_api.not_found(ApiError({"errors": [{"code": "not_found", "message": "Session not found"}]}))
    assert not sd_api.not_found(ApiError({"errors": [{"code": "conflict", "message": "in use"}]}))
    assert not sd_api.not_found(ApiError("plain text"))


def test_status_of_and_gone_treat_a_missing_object_as_done():
    def get(oid):
        raise ApiError({"errors": [{"code": "not_found" if oid == "gone" else "forbidden"}]})
    assert sd_api.status_of(lambda oid: {"status": "ready"}, "x") == "ready"
    assert sd_api.status_of(get, "gone") is None
    with pytest.raises(ApiError):
        sd_api.status_of(get, "other")
    assert sd_api.gone(get, "gone") and not sd_api.gone(get, "other")


def test_list_all_follows_the_cursor():
    pages = {None: {"data": [1, 2], "has_more": True, "next_cursor": "c1"},
             "c1": {"data": [3], "has_more": False}}
    seen = []

    def list_fn(limit, after, **filters):
        seen.append((after, filters))
        return pages[after]
    assert sd_api.list_all(list_fn, deployment_id="dpl_1") == [1, 2, 3]
    assert seen == [(None, {"deployment_id": "dpl_1"}), ("c1", {"deployment_id": "dpl_1"})]


def test_wait_polls_through_a_dropped_connection(monkeypatch):
    import requests
    monkeypatch.setattr(sd_api.time, "sleep", lambda s: None)
    answers = iter([requests.ConnectionError("reset"), {"status": "running"}, {"status": "completed"}])

    def get(oid):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    assert sd_api.wait(get, "ses_1", {"completed"})["status"] == "completed"
    with pytest.raises(SystemExit, match="failed"):
        sd_api.wait(lambda oid: {"status": "failed", "error": "boom"}, "ses_2", {"completed"})

    def refused(oid):
        raise ApiError({"errors": [{"code": "forbidden"}]})
    with pytest.raises(ApiError):                          # a refusal is not polled through
        sd_api.wait(refused, "ses_3", {"completed"})


def test_only_no_answer_or_a_5xx_is_worth_trying_again():
    import requests
    from archetypeai import _errors
    assert sd_api.transient(requests.ConnectionError("reset"))
    assert sd_api.transient(ValueError("Request failed after 3 attempts"))   # a client before 26.12.7.0
    if hasattr(_errors, "ApiConnectionError"):
        assert sd_api.transient(_errors.ApiConnectionError("timed out"))
        assert sd_api.transient(ApiError({"errors": []}, status_code=502))
        assert not sd_api.transient(ApiError({"errors": [{"code": "not_found"}]}, status_code=404))
    assert not sd_api.transient(ApiError({"errors": [{"code": "conflict"}]}))


def test_upload_sends_the_file_under_the_given_name(fresh_env, monkeypatch, tmp_path):
    sent = []

    def upload(path):
        sent.append((Path(path).name, Path(path).read_text()))
        return {"file_id": Path(path).name}
    monkeypatch.setattr(sd_api, "client", lambda: SimpleNamespace(files=SimpleNamespace(
        local=SimpleNamespace(upload=upload))))
    csv = tmp_path / "a.csv"
    csv.write_text("t,x\n0,1\n")
    assert sd_api.upload(csv, "sd-a-20261207T000000Z.csv") == "sd-a-20261207T000000Z.csv"
    assert sent == [("sd-a-20261207T000000Z.csv", "t,x\n0,1\n")]


def test_endpoint_forms_and_placeholder(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    for ep in ["https://x.example", "https://x.example/", "https://x.example/api", "https://x.example/v0.5"]:
        monkeypatch.setenv("ATAI_API_ENDPOINT", ep)
        assert sd_api.root() == "https://x.example"
    monkeypatch.setenv("ATAI_API_KEY", "<your API key>")
    with pytest.raises(SystemExit):
        sd_api.root()


def test_every_result_is_fetched_from_the_root(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example/api")
    seen = []
    pages = {None: {"data": [{"data": {"ref": "/api/files/fil_1/content"}}], "has_more": True, "next_cursor": "c"},
             "c": {"data": [{"data": {"ref": "/api/files/fil_2/content"}}], "has_more": False}}

    def download(url):
        seen.append(url)
        return SimpleNamespace(status_code=200, content=url[-9:-8].encode(), text="")
    fake = SimpleNamespace(
        agents=SimpleNamespace(sessions=SimpleNamespace(get_results=lambda sid, limit=None, after=None: pages[after])),
        files=SimpleNamespace(local=SimpleNamespace(requests_download=download)))
    monkeypatch.setattr(sd_api, "client", lambda: fake)
    assert sd_api.download_results("ses_1") == [b"1", b"2"]
    assert seen == [f"https://x.example/api/files/fil_{i}/content" for i in (1, 2)]      # not /api/api/...


# --- a whole run, with the platform faked ----------------------------------------

@pytest.fixture
def run(tmp_path, monkeypatch):
    """discover.py on two recordings: moving windows are state_1, still ones state_0, one is invalid."""
    moving = {"a": range(10, 25), "b": range(0, 20)}
    files = [recording(tmp_path / "a.csv", 40 * W, moving=moving["a"]),
             recording(tmp_path / "b.csv", 30 * W, start=1_700_100_000.0, moving=moving["b"], seed=1)]
    rng, sources = np.random.default_rng(0), []

    def body(name):
        o = sd_output(discover.window_starts(tmp_path / f"{name}.csv", VALUES))
        o["state_id"] = ["state_1" if i in moving[name] else "state_0" for i in range(len(o))]
        for c in "ab":
            o[f"embedding_{c}"] = [json.dumps((rng.normal(0, .1, 768) + (q == "state_1")).round(3).tolist()) for q in o.state_id]
        o.loc[5, ["state_id", "invalid", "embedding_a", "embedding_b"]] = ["INVALID_STATE", True, None, None]
        return o.to_csv(index=False).encode()

    def create(deployment, source):
        sources.append(source)
        return {"id": f"ses_{len(sources)}"}
    ready = SimpleNamespace(get=lambda i: {"status": "ready"}, create=lambda *a, **k: {"id": "x_1"})
    fake = SimpleNamespace(
        blueprints=SimpleNamespace(copy=lambda *a, **k: {"id": "blp_1"}), packages=ready, deployments=ready,
        sessions=SimpleNamespace(create=create, get=lambda i: {"status": "completed"}, delete=lambda i: None))
    monkeypatch.setattr(sd_api, "agents", lambda: fake)
    monkeypatch.setattr(sd_api, "root", lambda: "https://x.example")
    monkeypatch.setattr(sd_api, "find_project", lambda name: "prj_1")
    monkeypatch.setattr(sd_api, "find_blueprint", lambda p, k: None)
    monkeypatch.setattr(sd_api, "upload", lambda path, name: name)
    monkeypatch.setattr(sd_api, "download_results", lambda s: [body("b"), body("a")])
    args = ["--files", *map(str, files), "--window", str(W), "--embeddings", "--out", str(tmp_path / "out")]
    assert discover.main(args) == 0
    return SimpleNamespace(out=tmp_path / "out", args=args, sources=sources, files=files, moving=moving, tmp=tmp_path)


def test_one_session_holds_every_file_and_a_rerun_reuses_it(run):
    assert len(run.sources) == 1 and len(run.sources[0]) == 2
    s = pd.read_csv(run.out / "discover" / "states.csv")
    assert list(s.columns) == ["file", "start_timestamp", "finish_timestamp", "state_id", "invalid"] and len(s) == 70
    assert discover.main(run.args) == 0 and len(run.sources) == 1              # already there
    recording(run.files[0], 40 * W, moving=run.moving["a"], seed=9)            # the input changed
    assert discover.main(run.args) == 0 and len(run.sources) == 2
    with pytest.raises(SystemExit, match="other values"):
        discover.main([*run.args, "--values", '{"n_states": 5}'])


def test_review_finds_what_sets_a_state_apart(run, capsys):
    assert review.main(["--out", str(run.out)]) == 0
    r = json.loads((run.out / "review" / "review.json").read_text())
    top = r["state_1"]["apart"][0]
    assert top["feature"].endswith("spread") and top["direction"] == "higher" and top["separation"] == 1.0
    assert r["state_1"]["windows"] + r["state_0"]["windows"] == 68              # the invalid ones are left out
    names = run.tmp / "names.json"
    names.write_text('{"state_1": "shaking"}')
    assert review.main(["--out", str(run.out), "--names", str(names)]) == 0
    assert "state_1 (shaking)" in capsys.readouterr().out


def test_separation_is_the_auroc():
    f = pd.DataFrame({"up": [1.0, 2, 3, 4], "same": [1.0, 1, 1, 1]})
    p = review.separation(f, np.array([False, False, True, True]))
    assert p["up"] == 1.0 and p["same"] == 0.5


def test_map_draws_every_state(run, capsys):
    assert state_map.main(["--out", str(run.out)]) == 0
    svg = (run.out / "map" / "map.svg").read_text()
    assert "state_0" in svg and "state_1" in svg and "100% of each window's 10" in capsys.readouterr().out


def test_compare_reads_labels_that_hold_until_the_next_row(run):
    labels = run.tmp / "labels"
    labels.mkdir()
    for f in run.files:
        t, m = pd.read_csv(f).timestamp, run.moving[f.stem]
        rows = [(t[0], "still"), (t[m.start * W], "moving"), (t[m.stop * W], "still")]
        pd.DataFrame(rows, columns=["timestamp", "label"]).drop_duplicates("timestamp", keep="last").to_csv(
            labels / f.name, index=False)
    assert compare.main(["--out", str(run.out), "--labels", str(labels)]) == 0
    r = json.loads((run.out / "compare" / "compare.json").read_text())
    assert r["agent"] == {"purity": 1.0, "v_measure": 1.0, "ami": 1.0, "ari": 1.0}
    assert r["table"]["state_1"] == {"moving": 34, "still": 0}


def test_sample_is_valid_sd_input():
    files = sorted(SAMPLE.glob("*.csv"))
    v = discover.build_values([list(pd.read_csv(f, nrows=0).columns) for f in files], "timestamp", None, 256, None, {})
    assert len(v["data_columns"]) == 6
    starts = {f.stem: discover.window_starts(f, v) for f in files}
    discover.check_inputs(starts)
    assert [len(s) for s in starts.values()] == [149, 149]
    assert {f.stem for f in (SAMPLE / "labels").glob("*.csv")} == set(starts)

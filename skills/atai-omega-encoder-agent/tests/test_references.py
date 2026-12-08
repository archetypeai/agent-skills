"""Offline tests for the Omega Encoder agent reference scripts: no API key, no network (the
client is faked).

    pytest skills/atai-omega-encoder-agent/tests/ -v
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from archetypeai import ApiError

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
sys.path.insert(0, REF)
import atai_api as A  # noqa: E402
import detect as D  # noqa: E402
import embed_batch as E  # noqa: E402
import serve as S  # noqa: E402

CH = ["a", "b", "c"]


def emb(n, w, shift=0.0, seed=0):
    """[n, w, channels, 768]: normal segments share a direction per window position."""
    rng = np.random.default_rng(seed)
    base = np.random.default_rng(99).normal(0, 1, (1, w, len(CH), 768))
    return (base + shift + rng.normal(0, 0.3, (n, w, len(CH), 768))).astype(np.float32)


def test_knn_matches_brute_force():
    rng = np.random.default_rng(1)
    lib, x = rng.normal(size=(20, 4, 16)), rng.normal(size=(5, 4, 16))
    det = D.Detector(lib, 0, 3, "any")
    ref = lib.reshape(-1, 16) - det.mean
    for i in range(5):
        for j in range(4):
            d = np.sort(np.linalg.norm(ref - (x[i, j] - det.mean), axis=1))[:3].mean()
            assert np.isclose(det.window_scores(x)[i, j], d)
    pos = D.Detector(lib, 0, 1, "position")
    d = np.linalg.norm((lib[:, 2] - pos.mean) - (x[0, 2] - pos.mean), axis=1).min()
    assert np.isclose(pos.window_scores(x)[0, 2], d)
    assert np.allclose(det.score(x), det.window_scores(x).max(1))


def test_joint_normalises_each_channel():
    e = emb(3, 2)
    j = D.joint(e, CH, ["a", "c"])
    assert j.shape == (3, 2, 2 * 768)
    assert np.allclose(np.linalg.norm(j[..., :768], axis=-1), 1)


@pytest.fixture
def workspace(tmp_path):
    roles, out = tmp_path / "roles", tmp_path / "out"
    (roles / "labels").mkdir(parents=True)
    m = {"channels": CH, "rows": 1024, "step_s": 0.01, "candidate_windows": [1024, 256], "files": []}
    json.dump(m, open(roles / "manifest.json", "w"))
    files = {"library": [f"library_{i}.csv" for i in range(30)],
             "validation": [f"validation_{i}.csv" for i in range(16)]}
    classes = ["normal"] * 10 + ["fault"] * 6
    json.dump({"operations": [{"file": f, "class": c} for f, c in zip(files["validation"], classes)]},
              open(roles / "labels" / "validation.json", "w"))
    for w, per in ((1024, 1), (256, 4)):
        d = out / "embed" / f"w{w}"
        d.mkdir(parents=True)
        lib = emb(30, per, seed=1)
        val = np.concatenate([emb(10, per, seed=2), emb(6, per, shift=0.6 if w == 256 else 0.05, seed=3)])
        for role, e in (("library", lib), ("validation", val)):
            np.savez(d / f"{role}.npz", files=np.asarray(files[role]), emb=e, window=np.asarray(w))
    return D.Paths(str(roles), str(out), str(tmp_path / "eval"))


def test_select_chooses_the_separating_window_and_freezes_a_threshold(workspace):
    D.cmd_select(workspace, {"all": CH})
    cfg = json.load(open(os.path.join(workspace.eval, "settings.json")))
    assert cfg["window"] == 256 and cfg["validation_auroc"] > 0.9
    _, x = D.load(workspace, "validation", 256, CH)
    s = D.frozen_detector(workspace, cfg).score(x)
    assert np.isclose((s[:10] > cfg["threshold"]).mean(), 0.0, atol=0.11)   # ~5% of 10 normals
    assert cfg["thresholds"]["far_1pct"] >= cfg["thresholds"]["far_5pct"]


def test_map_windows_back_to_files_by_start():
    files = [{"path": "r/x_1.csv", "start": 100.0}, {"path": "r/x_2.csv", "start": 200.0}]
    rows = []
    for f in files:
        for k in range(4):
            rows.append({"start_timestamp": f["start"] + k * 2.56, **{c: [f["start"] + k] * 768 for c in CH}})
    rng = np.random.default_rng(0)
    out = E.map_windows(list(rng.permutation(rows)), files, 256, 0.01, CH, 4)
    assert out.shape == (2, 4, 3, 768)
    assert out[1, 3, 0, 0] == 203.0                       # file 2, window 4
    with pytest.raises(E.Unfinished):                     # the run drops that session and goes on
        E.map_windows(rows[:-1], files, 256, 0.01, CH, 4)


@pytest.fixture
def fresh_env(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "_LOADED", False)
    monkeypatch.setattr(A, "_CLIENT", None)
    for k in ("ATAI_API_KEY", "ATAI_API_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_shell_wins_over_dotenv_which_is_found_upwards(fresh_env, monkeypatch):
    (fresh_env / ".env").write_text('ATAI_API_KEY="sk-from-dotenv"\nATAI_API_ENDPOINT=https://x.example\n')
    sub = fresh_env / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    monkeypatch.setenv("ATAI_API_KEY", "sk-from-shell")
    assert A.api_base() == "https://x.example/api"
    assert os.environ["ATAI_API_KEY"] == "sk-from-shell"


def test_client_is_tagged_and_takes_the_key_from_dotenv(fresh_env, monkeypatch):
    """Every platform call names agent_skills as its X-Atai-Client, so the platform
    attributes skill traffic to the skills rather than to an unknown client."""
    (fresh_env / ".env").write_text("ATAI_API_KEY=from-file\nATAI_API_ENDPOINT=https://file.example/v0.5\n")
    made = {}

    class FakeClient:
        def __init__(self, key, api_endpoint, client):
            made.update(key=key, endpoint=api_endpoint, client=client)
            self.agents = SimpleNamespace(sessions=SimpleNamespace(list=lambda limit: {"data": []}))
    monkeypatch.setattr(A, "ArchetypeAI", FakeClient)
    A.client()
    assert made == {"key": "from-file", "endpoint": "https://file.example/api", "client": "agent_skills"}


def test_a_refused_key_says_so(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example")

    def refuse(limit):
        raise ApiError({"errors": [{"code": "unauthorized"}]})

    class FakeClient:
        def __init__(self, *a, **k):
            self.agents = SimpleNamespace(sessions=SimpleNamespace(list=refuse))
    monkeypatch.setattr(A, "ArchetypeAI", FakeClient)
    with pytest.raises(SystemExit, match="not accepted"):
        A.client()


def test_a_missing_object_counts_as_gone():
    def get(oid):
        raise ApiError({"errors": [{"code": "not_found" if oid == "gone" else "conflict"}]})
    assert A.status_of(lambda oid: {"status": "ready"}, "x") == "ready"
    assert A.status_of(get, "gone") is None
    A.gone(get, "gone")
    with pytest.raises(ApiError):
        A.gone(get, "in_use")
    assert not A.not_found(ApiError("plain text"))


def test_only_no_answer_or_a_5xx_is_worth_trying_again():
    import requests
    from archetypeai import _errors
    assert A.transient(requests.ConnectionError("reset"))
    assert A.transient(ValueError("Request failed after 3 attempts"))        # a client before 26.12.7.0
    if hasattr(_errors, "ApiConnectionError"):
        assert A.transient(_errors.ApiConnectionError("timed out"))
        assert A.transient(ApiError({"errors": []}, status_code=502))
        assert not A.transient(ApiError({"errors": [{"code": "not_found"}]}, status_code=404))
    assert not A.transient(ApiError({"errors": [{"code": "conflict"}]}))


def test_results_follow_the_cursor(monkeypatch):
    pages = {None: {"data": [{"ref": "a"}], "has_more": True, "next_cursor": "c1"},
             "c1": {"data": [{"ref": "b"}], "has_more": False}}
    seen = []

    def get_results(sid, limit, after):
        seen.append((sid, limit, after))
        return pages[after]
    monkeypatch.setattr(A, "agents", lambda: SimpleNamespace(sessions=SimpleNamespace(get_results=get_results)))
    assert [r["ref"] for r in A.results("ses_1")] == ["a", "b"]
    assert seen == [("ses_1", 1000, None), ("ses_1", 1000, "c1")]


class FakeSessions:
    def __init__(self):
        self.calls = []

    def create(self, deployment_id, source=None):
        self.calls.append(("create", deployment_id, source))
        return {"id": "ses_b"}

    def post_json(self, url, body):
        self.calls.append(("post_json", url, body))
        return {"id": "ses_s"}


def test_batch_session_names_its_files_and_serving_session_carries_values(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example")
    sessions = FakeSessions()
    monkeypatch.setattr(A, "agents", lambda: SimpleNamespace(sessions=sessions))
    A.open_session("dpl_b", ["a.csv"])
    A.open_session("dpl_s", values={"window_size": 256, "step_size": 256})
    assert sessions.calls == [
        ("create", "dpl_b", [{"type": "file", "id": "a.csv", "format": "csv"}]),
        ("post_json", "https://x.example/api/agents/sessions",
         {"deployment_id": "dpl_s", "values": {"window_size": 256, "step_size": 256}})]


def test_wait_polls_through_a_dropped_connection(monkeypatch):
    import requests
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    answers = iter([requests.ConnectionError("reset"), ValueError("502 x3"), {"id": "d", "status": "deploying"},
                    {"id": "d", "status": "ready"}])

    def get(oid):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    assert A.wait(get, "d", "deploying")["status"] == "ready"

    def refused(oid):
        raise ApiError({"errors": [{"code": "forbidden"}]})
    with pytest.raises(ApiError):                          # a refusal is not polled through
        A.wait(refused, "d", "deploying")
    with pytest.raises(SystemExit, match="not running"):
        A._must({"id": "ses_1", "status": "failed", "error": "boom"}, "running")


def test_a_result_ref_is_joined_to_the_root(fresh_env, monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "sk-1")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.example/api")
    asked = []

    def requests_download(url):
        asked.append(url)
        return SimpleNamespace(status_code=200 if "ok" in url else 500, content=b"{}")
    monkeypatch.setattr(A, "client", lambda: SimpleNamespace(files=SimpleNamespace(
        local=SimpleNamespace(requests_download=requests_download))))
    assert A.download("/api/files/ok/content") == b"{}"
    assert A.download("/files/no/content") is None
    assert asked == ["https://x.example/api/files/ok/content", "https://x.example/api/files/no/content"]


def test_windows_arg(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"window": 256}))
    assert E.windows_arg(["1024", "512", "frozen", "256"], 1024, str(tmp_path)) == [1024, 512, 256]
    with pytest.raises(SystemExit):
        E.windows_arg(["300"], 1024, str(tmp_path))


def test_query_body_and_answer_parsing():
    df = pd.DataFrame({"timestamp": np.arange(8) * 0.01, "a": np.arange(8.0), "b": -np.arange(8.0)})
    body = S.query_body(df, ["a", "b"])
    ev = body["events"][0]
    assert ev["type"] == "data.numeric_array" and ev["event_data"]["contents"][1][3] == -3.0
    answer = {"response": {"data": [{"start_timestamp": 4, "channel_0": [2] * 768, "channel_1": [3] * 768},
                                    {"start_timestamp": 0, "channel_0": [0] * 768, "channel_1": [1] * 768}]}}
    w = S.windows_of(answer, 2)
    assert w.shape == (2, 2, 768) and w[0, 1, 0] == 1 and w[1, 0, 0] == 2   # sorted by start
    with pytest.raises(ValueError):
        S.windows_of({"response": {"data": []}}, 2)


@pytest.mark.parametrize("endpoint", ["https://x.example/api", "https://x.example/", "https://x.example/v0.5"])
def test_api_base_normalises(fresh_env, monkeypatch, endpoint):
    monkeypatch.setenv("ATAI_API_ENDPOINT", endpoint)
    assert A.api_base() == "https://x.example/api"

"""Network-free unit tests for Path 2 (references/osm_lifecycle/).

Fakes the platform under the real client (fake_platform.py), so these run with NO credentials and
NO network. They lock in the invariants verified on the dev deployment (2026-09-30):
  * The search space: window / step are `value` parameters, k / metric / weights
    are `fitting` parameters, every spec categorical; max_trials defaults to the
    product's size up to 12 points (a grid), else 12 (a random search);
    step > window needs --allow-gaps.
  * The promoted trial is the best completed one by objective_value, under the
    platform's key unless one is asked for.
  * Scoring pairs each prediction with the label at its window's last row,
    skips invalid windows, and counts an absent state as F1 = 0.
  * Timestamps parse from epoch seconds, epoch ms and ISO 8601; output rows are
    matched to delivery files by time range.
  * Outages are waited out past the client's own attempts; a create that may have been applied
    is sent once.
  * The endpoint loses any /vX.Y suffix before /agents.
  * Serving (dev, 2026-10-16): the served copy swaps only the connectors, a query holds
    one list per channel, consecutive windows group up to --windows-per-query, and
    batch windows map back to their delivery rows.
  * Cleanup deletes every session before its deployment, and every deployment before its
    package, from every script's state file.
  * The library view's discriminant axes find states that differ along weak directions.

Run:
    python -m pytest skills/atai-operational-state-monitoring-agent/tests
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

LIFE = Path(__file__).resolve().parent.parent / "references" / "osm_lifecycle"
sys.path.insert(0, str(LIFE))

import cleanup  # noqa: E402
import deliver  # noqa: E402
import optimize  # noqa: E402
import promote_and_test  # noqa: E402
from fake_platform import Refused, atai_api, platform  # noqa: E402

try:
    import pandas as pd  # noqa: E402
    import score  # noqa: E402
except ImportError:          # score.py needs pandas / numpy (osm_lifecycle/requirements.txt)
    pd = score = None
try:
    import numpy as np  # noqa: E402
    import library_embeddings  # noqa: E402
    import serve  # noqa: E402
except ImportError:
    np = library_embeddings = serve = None


def trial(tid, value, status="completed", w=512, st=512, k=5, metric="cosine", weights="uniform"):
    return {"id": tid, "status": status, "objective_value": value, "trial_number": 1,
            "trial_values": {"values": {"window_size": w, "step_size": st},
                             "fitting": {"k_neighbors": k, "metric": metric, "weights": weights}}}



class TestNewerBlueprint(unittest.TestCase):
    """The osm blueprint on dev since 2026-10-05 takes `states` as a value and reports every
    trial setting under `values`; older blueprints don't. Both must work."""

    def test_trial_setting_reads_both_formats(self):
        newer = {"trial_values": {"values": {"window_size": 512, "step_size": 512, "k_neighbors": 5,
                                             "metric": "cosine", "weights": "uniform"}, "models": {}}}
        self.assertEqual(atai_api.trial_setting(trial("a", 0.8)), atai_api.trial_setting(newer))

    def test_states_sent_only_when_the_blueprint_asks(self):
        training = [{"ground_truth": {"state": {"from": {"constant": s}}}} for s in ("drain", "fill", "spin", "wash")]
        self.assertEqual(atai_api.states_override({"document": {"values": {"k_neighbors": 5}}}, training), {})
        self.assertEqual(atai_api.states_override({"document": {"values": {"states": "${required}"}}}, training),
                         {"overrides": {"values": {"states": ["drain", "fill", "spin", "wash"]}}})

class TestSearchSpace(unittest.TestCase):
    def test_kinds_and_specs(self):
        space = optimize.search_space([512], [256, 512], [5, 31], ["cosine"], ["uniform"])["parameters"]
        self.assertEqual({p: v["kind"] for p, v in space.items()},
                         {"window_size": "value", "step_size": "value", "k_neighbors": "fitting",
                          "metric": "fitting", "weights": "fitting"})
        self.assertTrue(all(v["spec"]["type"] == "categorical" for v in space.values()))
        self.assertEqual(space["k_neighbors"]["spec"]["values"], [5, 31])

    def test_grid_size_is_the_default_budget(self):
        self.assertEqual(len(optimize.grid([256, 512], [512], [5, 31], ["cosine", "l1"], ["uniform"])), 8)

    def test_budget_runs_small_grids_in_full_and_samples_big_ones(self):
        self.assertEqual(optimize.budget(8), 8)                     # a grid: every point
        self.assertEqual(optimize.budget(12), 12)
        self.assertEqual(optimize.budget(48), optimize.DEFAULT_TRIALS)   # a random search
        self.assertEqual(optimize.budget(48, 48), 48)               # --max-trials forces the grid
        self.assertEqual(optimize.budget(8, 20), 8)                 # never more than the grid

    def test_step_over_window_is_flagged(self):
        pts = optimize.grid([256, 512], [512], [5], ["cosine"], ["uniform"])
        self.assertEqual(optimize.gap_pairs(pts), [(256, 512)])
        self.assertEqual(optimize.gap_pairs(optimize.grid([512], [512], [5], ["cosine"], ["uniform"])), [])


class TestPromote(unittest.TestCase):
    def test_best_completed_trial_wins(self):
        runs = [{"optimization": {"id": "opt_1"}, "trials": [trial("otr_x1", 0.79), trial("otr_x2", 0.83),
                                                             trial("otr_x3", None, status="failed")]}]
        opt, t = promote_and_test.best_trial(runs)
        self.assertEqual((opt, t["id"]), ("opt_1", "otr_x2"))
        self.assertEqual(promote_and_test.best_trial(runs, "otr_x1")[1]["id"], "otr_x1")
        self.assertIsNone(promote_and_test.best_trial([{"optimization": {"id": "o"}, "trials": []}]))


class TestTimestamps(unittest.TestCase):
    def test_formats(self):
        ms = 1694181225450
        for v in ("1694181225.45", "1694181225.450", "1694181225450", "2023-09-08T13:53:45.450Z"):
            self.assertEqual(deliver.to_ms(v), ms, v)

    def test_rows_match_files_by_time(self):
        ranges = [(1000, 1999, "a.csv"), (3000, 3999, "b.csv")]
        rows = [["1.5", "x"], ["3.2", "y"], ["2.5", "z"]]
        got, unmatched = deliver.match_rows(rows, 0, ranges)
        self.assertEqual({k: len(v) for k, v in got.items()}, {"a.csv": 1, "b.csv": 1})
        self.assertEqual(unmatched, 1)

    def test_time_range_reads_ends_only(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write("timestamp,a\n1687797871.590,0\n1687797871.595,1\n1687797871.600,2\n")
        try:
            self.assertEqual(deliver.time_range(f.name), (1687797871590, 1687797871600))
        finally:
            os.unlink(f.name)


    def test_incomplete_flags_outputs_that_end_early(self):
        state = {"files": {n: {"last_ms": 1_000_000} for n in ("a.csv", "b.csv", "c.csv")}}
        per_file = {"a.csv": [["998.0"]], "b.csv": [["500.0"]]}  # b ends 500 s early, c has none
        got = deliver.incomplete(["a.csv", "b.csv", "c.csv"], state, per_file, ["finish_timestamp"])
        self.assertEqual(got, ["b.csv", "c.csv"])

    def test_a_failed_or_short_session_is_ended_and_dropped(self):
        state = {"runs": [{"session": "ses_ok", "files": ["a.csv"], "status": "completed", "error": None},
                          {"session": "ses_fail", "files": ["b.csv"], "status": "failed", "error": "boom"},
                          {"session": "ses_short", "files": ["c.csv"], "status": "completed",
                           "error": "outputs incomplete: c.csv"}]}
        ended = []
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(deliver, "end", lambda kind, obj: ended.append(obj)), \
                mock.patch.object(deliver, "log"):
            deliver.drop_unfinished(state, os.path.join(out, "runs.json"))
        self.assertEqual([r["session"] for r in state["runs"]], ["ses_ok"])
        self.assertEqual(ended, ["ses_fail", "ses_short"])

    def test_a_rerun_opens_sessions_only_for_files_no_run_holds(self):
        manifest = {"delivery": {"files": [{"file": "delivery/a.csv"}, {"file": "delivery/b.csv"}]}}
        state = {"endpoint": "https://x", "blueprint": "bp", "deployment": "dpl_1", "files": {},
                 "runs": [{"session": "ses_ok", "files": ["delivery/a.csv"]}]}
        opened = []
        args = mock.Mock(roles="roles", out="out", name="osm", upload_jobs=1, files_per_run=0)
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(deliver, "upload_all", lambda paths, *a, **k: {p: "fil_" + os.path.basename(p) for p in paths}), \
                mock.patch.object(deliver, "open_session", lambda d, ids: opened.append(ids) or {"id": "ses_new"}), \
                mock.patch.object(deliver, "log"):
            deliver.start(args, manifest, os.path.join(out, "runs.json"),
                          {"blueprint": {"key": "bp", "id": "blp_1"}}, state)
        self.assertEqual(opened, [["fil_b.csv"]])
        self.assertEqual([r["files"] for r in state["runs"]], [["delivery/a.csv"], ["delivery/b.csv"]])

    def test_run_is_completed_only_once_its_outputs_are(self):
        calls = {"status": 0, "results": 0}

        def get(kind, obj_id):
            calls["status"] += 1
            return {"status": "completed"}

        def results(session_id):
            calls["results"] += 1
            return [{"data": {"filename": "out", "ref": "/api/files/fil_x/content"}}]

        def fetch(name):        # the platform finishes writing the output on the 3rd download
            return f"finish_timestamp,predicted_state\n110.0,y\n{299.0 if calls['results'] >= 3 else 150.0},y\n"

        state = {"runs": [{"session": "ses_x", "files": ["b.csv"]}],
                 "files": {"b.csv": {"first_ms": 100_001, "last_ms": 300_000}}}
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.multiple(deliver, get=get, results=results, fetch=fetch), \
                mock.patch.object(deliver.time, "sleep"), mock.patch.object(deliver, "log"):
            os.makedirs(os.path.join(out, "delivery"))
            deliver.collect(mock.Mock(out=out), state, os.path.join(out, "delivery", "runs.json"))
        self.assertEqual(calls["status"], 1)
        self.assertEqual((state["runs"][0]["status"], state["runs"][0]["error"]), ("completed", None))
        self.assertEqual(calls["results"], 4)     # 3 checks, then the final collection

    def test_partial_outputs_are_skipped(self):
        def item(name, status):
            attrs = {"job_output": {"status": status}} if status else {}
            return {"data": {"filename": name, "ref": name, "file_attributes": attrs}}
        items = [item("done", "complete"), item("writing", "partial"), item("old", None)]
        body = "finish_timestamp,predicted_state\n150.0,y\n"
        fetched = []
        with mock.patch.multiple(deliver, results=lambda session_id: items,
                                 fetch=lambda ref: fetched.append(ref) or body):
            per_file, _, _ = deliver.download([{"session": "ses_x"}], [(100_000, 200_000, "b.csv")])
        self.assertEqual(fetched, ["done", "old"])     # a platform reporting no status is read as before
        self.assertEqual(len(per_file["b.csv"]), 2)

@unittest.skipIf(score is None, "pandas / numpy not installed")
class TestScoring(unittest.TestCase):
    STATES = ["drain", "fill", "spin", "wash"]

    def test_last_record_pairing_and_invalid(self):
        labels = pd.DataFrame({"timestamp": ["10.000", "10.005", "10.010", "10.015"],
                               "label": ["wash", "wash", "spin", "spin"]})
        pred = pd.DataFrame({"finish_timestamp": ["10.005", "10.015", "10.01", "99.0"],
                             "predicted_state": ["wash", "spin", "wash", "fill"],
                             "invalid": ["false", "false", "true", "false"]})
        y, p, skipped = score.pairs(pred, labels)
        self.assertEqual(list(y), ["wash", "spin"])
        self.assertEqual(list(p), ["wash", "spin"])
        self.assertEqual(dict(skipped), {"invalid": 1, "no label at finish time": 1})

    def test_absent_state_counts_zero(self):
        r = score.scores(["wash", "spin"], ["wash", "spin"], self.STATES)
        self.assertEqual(r["f1"]["wash"], 1.0)
        self.assertEqual(r["f1"]["drain"], 0.0)
        self.assertEqual(r["macro_f1"], 0.5)          # two perfect states of four


@unittest.skipIf(serve is None or pd is None, "pandas / numpy not installed")
class TestServing(unittest.TestCase):
    def test_query_holds_one_list_per_channel(self):
        body = serve.query_body(np.arange(6, dtype=np.float32).reshape(3, 2))
        self.assertEqual(body["events"][0]["event_data"]["contents"], [[0, 2, 4], [1, 3, 5]])

    def test_chunks_group_consecutive_windows_only(self):
        firsts = np.array([0, 4, 8, 16, 20])           # window 4; the window at 12 was invalid
        self.assertEqual(serve.chunks(firsts, 4, 8), [(0, 3), (3, 2)])
        self.assertEqual(serve.chunks(firsts, 4, 2), [(0, 2), (2, 1), (3, 2)])

    def test_windows_map_back_to_rows(self):
        ts = np.arange(10, dtype=np.int64) * 5 + 1000          # 200 Hz, ms
        batch = pd.DataFrame({"start_timestamp": ["1.000", "1.020"], "finish_timestamp": ["1.015", "1.035"]})
        self.assertEqual(list(serve.windows_of(batch, ts, 4)), [0, 4])


class TestCleanup(unittest.TestCase):
    def test_sessions_before_deployments_before_their_package(self):
        dpls = {"pA": ["dA"], "pL": ["dL"], "pD": ["dD1", "dD2"]}
        sess = {"dA": ["sA1", "sA2"], "dL": ["sL"], "dD1": ["sD1"], "dD2": []}
        out = cleanup.targets([("app", "pA"), ("library", "pL"), ("delivery", "pD")], dpls.get, sess.get)
        self.assertEqual([t[2] for t in out], ["sA1", "sA2", "dA", "pA", "sL", "dL", "pL", "sD1", "dD1", "dD2", "pD"])
        self.assertEqual({t[1] for t in out if t[2].startswith("p")}, {"packages"})

    def test_nothing_without_a_package(self):
        self.assertEqual(cleanup.targets([], lambda p: [], lambda d: []), [])


@unittest.skipIf(library_embeddings is None, "numpy not installed")
class TestLibraryView(unittest.TestCase):
    def test_discriminant_axes_find_weak_state_directions(self):
        # 4 states apart along two weak directions, buried under two strong shared ones
        rng = np.random.default_rng(0)
        n, dim = 200, 60
        codes = np.repeat(np.arange(4), n)
        X = rng.normal(0, 0.05, (4 * n, dim)) + 5 * np.eye(dim)[0]
        X[:, 1:3] += rng.normal(0, 3, (4 * n, 2))
        X[:, 3] += 0.4 * (codes % 2)
        X[:, 4] += 0.4 * (codes // 2)
        mean, rows, ref, separated = library_embeddings.project(X, codes, k=20)
        self.assertEqual((mean.shape, rows.shape, ref.shape), ((dim,), (2, dim), (4 * n, 2)))
        self.assertGreater(separated, 0.95)
        np.testing.assert_allclose(ref.std(axis=0), 1, rtol=1e-6)
        # a window projects to its own point: ((x / |x|) - mean) . row
        x = X[7] / np.linalg.norm(X[7])
        np.testing.assert_allclose((x - mean) @ rows.T, ref[7], atol=1e-9)


class TestHttp(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"ATAI_API_KEY": "k", "ATAI_API_ENDPOINT": "https://x.test/v0.5/"})
        self.env.start()
        self.sleep = mock.patch.object(atai_api.time, "sleep")
        self.sleep.start()

    def tearDown(self):
        self.env.stop()
        self.sleep.stop()

    def test_api_prefix(self):
        for endpoint in ("https://x.test", "https://x.test/", "https://x.test/v0.5",
                         "https://x.test/v0.5/", "https://x.test/api", "https://x.test/api/"):
            with mock.patch.dict(os.environ, {"ATAI_API_ENDPOINT": endpoint}):
                self.assertEqual(atai_api.api(), "https://x.test/api")

    def test_deployment_ignores_the_host_generation(self):
        same = ["https://api.u1.archetypeai.app", "https://platform.u1.archetypeai.app/api",
                "https://api.u1.archetypeai.app/v0.5"]
        self.assertEqual({atai_api.deployment(e) for e in same}, {"u1.archetypeai.app"})
        self.assertNotEqual(atai_api.deployment("https://platform.stage.u1.archetypeai.app"),
                            atai_api.deployment("https://platform.u1.archetypeai.app"))

    def test_same_deployment(self):
        with mock.patch.dict(os.environ, {"ATAI_API_ENDPOINT": "https://platform.u1.archetypeai.app/api"}):
            self.assertTrue(atai_api.same_deployment({"endpoint": "https://api.u1.archetypeai.app"}))
            self.assertFalse(atai_api.same_deployment({"endpoint": "https://api.dev.u1.archetypeai.app"}))
            self.assertTrue(atai_api.same_deployment({}))       # saved before endpoints were recorded

    def test_check_auth_fails_fast_and_blames_an_exported_key(self):
        # a key for another deployment, exported in the shell, beats .env; a rejected large
        # upload only looks like "Broken pipe", so the check runs before any upload
        with tempfile.TemporaryDirectory() as d:
            env = os.path.join(d, ".env")
            open(env, "w").write("ATAI_API_KEY=sk_from_dotenv\nATAI_API_ENDPOINT=https://x.test\n")

            def denied(method, url, body):
                raise Refused(401)
            with platform(denied), mock.patch.dict(os.environ, {"ATAI_API_KEY": "sk_from_shell"}, clear=False):
                os.environ.pop("ATAI_API_ENDPOINT", None)
                atai_api.SOURCE.clear()
                atai_api.load_dotenv(env)
                self.assertEqual(os.environ["ATAI_API_KEY"], "sk_from_shell")         # the shell wins
                self.assertEqual(atai_api.SOURCE["ATAI_API_KEY"], "shell")
                self.assertEqual(os.environ["ATAI_API_ENDPOINT"], "https://x.test")   # filled from .env
                with self.assertRaises(SystemExit) as cm:
                    atai_api.check_auth(log=lambda m: None)
                self.assertIn("unset ATAI_API_KEY", str(cm.exception))

    def test_an_empty_exported_variable_does_not_hide_dotenv(self):
        with tempfile.TemporaryDirectory() as d:
            env = os.path.join(d, ".env")
            open(env, "w").write("ATAI_API_KEY=sk_x\nATAI_API_ENDPOINT=https://from-dotenv.test\n")
            with mock.patch.dict(os.environ, {"ATAI_API_ENDPOINT": "", "ATAI_API_KEY": ""}, clear=False):
                atai_api.SOURCE.clear()
                atai_api.load_dotenv(env)
                self.assertEqual(os.environ["ATAI_API_ENDPOINT"], "https://from-dotenv.test")
                self.assertEqual(atai_api.SOURCE["ATAI_API_ENDPOINT"], env)

    def test_dotenv_is_found_upwards_and_the_nearest_wins(self):
        with tempfile.TemporaryDirectory() as root:
            deep = os.path.join(root, "skills", "x", "references", "osm_lifecycle")
            os.makedirs(deep)
            open(os.path.join(root, ".env"), "w").write("ATAI_API_ENDPOINT=https://root.test\n")
            self.assertEqual(atai_api.find_dotenv(deep), os.path.join(root, ".env"))   # the repo root's
            open(os.path.join(root, "skills", ".env"), "w").write("ATAI_API_ENDPOINT=https://near.test\n")
            self.assertEqual(atai_api.find_dotenv(deep), os.path.join(root, "skills", ".env"))  # nearer wins
            cwd = os.getcwd()
            try:
                os.chdir(deep)
                self.assertEqual(os.path.realpath(atai_api.find_dotenv()),         # from the folder you run in
                                 os.path.realpath(os.path.join(root, "skills", ".env")))
            finally:
                os.chdir(cwd)

    def test_report_f1(self):
        rep = {"targets": {"state": {"class_names": ["drain", "wash"], "confusion_matrix": [[3, 1], [0, 6]]}}}
        f1, n = atai_api.report_f1(rep)
        self.assertEqual(n, 10)
        self.assertAlmostEqual(f1["drain"], 6 / 7)


class TestSampleCommandsMatchThePrepSkill(unittest.TestCase):
    """Path 2's Step 0 repeats the prep skill's commands for its sample; they must not drift."""

    def test_step_0_commands_are_the_prep_skills(self):
        skills = Path(__file__).resolve().parent.parent.parent
        osm = (skills / "atai-operational-state-monitoring-agent" / "SKILL.md").read_text()
        prep = (skills / "atai-operational-state-monitoring-agent-data-prep" / "SKILL.md").read_text()
        block = osm.split("**To try Path 2 on the prep skill's sample**", 1)[1].split("```sh", 1)[1].split("```", 1)[0]
        commands = [line.split("#", 1)[0].strip() for line in block.splitlines() if line.startswith("python ")]
        self.assertEqual(len(commands), 4)
        prep_lines = {line.split("#", 1)[0].strip() for line in prep.splitlines()}
        for command in commands:
            self.assertIn(command, prep_lines, f"not in the prep skill's SKILL.md: {command}")


class Promote(unittest.TestCase):
    """Choosing the key needs the admin role outside projects: promote under the platform's unless asked."""

    def promote(self, key=None, trial=None):
        calls = []

        def fake(method, url, body=None):
            calls.append((method, body))
            if method == "GET":
                return {"id": "blp_0", "blueprint_key": url.rsplit("/", 1)[1]}
            return {"id": "blp_1", "blueprint_key": body.get("blueprint_key", "osm-sample-base-otr_abc123")}
        with platform(fake), \
                mock.patch.object(promote_and_test, "trial_setting", lambda t: (512, 512, 5, "cosine", "uniform")), \
                mock.patch.object(promote_and_test, "log", lambda *a: None):
            return promote_and_test.promote("opt_1", trial or {"id": "otr_abc123"}, "osm-sample", key), calls

    def test_the_platforms_key_by_default(self):
        bp, calls = self.promote()
        self.assertEqual([m for m, _ in calls], ["POST"])
        self.assertNotIn("blueprint_key", calls[0][1])
        self.assertEqual(bp["blueprint_key"], "osm-sample-base-otr_abc123")

    def test_a_chosen_key_when_asked(self):
        bp, calls = self.promote("osm-mine")
        self.assertEqual(calls[0][1]["blueprint_key"], "osm-mine")

    def test_an_already_promoted_trial_is_reused_by_id(self):
        bp, calls = self.promote(trial={"id": "otr_abc123", "promoted_blueprint": {"id": "blp_9", "blueprint_key": "osm-sample-base-otr_abc123"}})
        self.assertEqual([m for m, _ in calls], ["GET"])
        self.assertEqual(bp["blueprint_key"], "blp_9")      # the fake echoes the last path segment: looked up by id

class DeriveBlueprint(unittest.TestCase):
    """A value the fit doesn't read is changed on a new blueprint, made from the promoted document."""
    SOURCE = {"id": "blp_p", "blueprint_key": "k", "project_id": "prj_1", "document": {
        "blueprint_id": "blp_p", "name": "p", "values": {"window_size": 4, "output_embeddings": False},
        "models": {"head": "aar_1"}, "nodes": {}}}

    def derive(self, existing=None, refuse=None):
        posted = []

        def fake(method, url, body=None):
            if method == "POST":
                posted.append((url, body))
                if refuse:
                    raise refuse
                return {"id": "blp_new"}
            if "?" in url:
                return {"data": [{"id": "blp_old", "blueprint_key": "k-emb"}] if existing else []}
            return existing if url.endswith("/blp_old") else self.SOURCE
        with platform(fake):
            return atai_api.derive_blueprint("blp_p", {"output_embeddings": True}, "k-emb", "n", lambda m: None), posted

    def made(self, model="aar_1"):
        return {"id": "blp_old", "document": {"models": {"head": model}, "values": {"window_size": 4, "output_embeddings": True}}}

    def test_only_the_value_changes(self):
        bp, ((url, body),) = self.derive()
        self.assertEqual((bp, url), ({"id": "blp_new", "key": "k-emb"}, "https://x/api/agents/blueprints"))
        self.assertEqual((body["blueprint_key"], body["project_id"]), ("k-emb", "prj_1"))
        self.assertEqual(body["document"]["values"], {"window_size": 4, "output_embeddings": True})
        self.assertEqual(body["document"]["models"], {"head": "aar_1"})
        self.assertNotIn("blueprint_id", body["document"])          # the server assigns it, and refuses one

    def test_where_creating_is_refused_the_caller_refits(self):
        self.assertIsNone(self.derive(refuse=Refused(403, "capability_locked"))[0])
        with self.assertRaises(atai_api.ApiError):
            self.derive(refuse=Refused(400, "bad_request"))

    def test_one_already_made_is_reused_unless_it_differs(self):
        self.assertEqual(self.derive(existing=self.made()), ({"id": "blp_old", "key": "k-emb"}, []))
        with self.assertRaises(SystemExit):
            self.derive(existing=self.made("aar_other"))


class Patience(unittest.TestCase):
    """An outage is waited out; a POST that may have been applied is not sent twice."""

    def call(self, fn, failures, error):
        calls = []

        def fake(method, url, body=None):
            calls.append((method, url))
            if len(calls) <= failures:
                raise error
            return {"ok": True}
        with platform(fake), mock.patch("builtins.print"):
            try:
                return fn(), calls
            except atai_api.ApiError as e:
                return e, calls

    def test_a_query_outlasts_the_clients_own_attempts(self):
        for error in (requests.ReadTimeout("timed out"), Refused(504)):
            answer, calls = self.call(lambda: atai_api.query("ses_1", {}), 5, error)
            self.assertEqual((answer, len(calls)), ({"ok": True}, 6))

    def test_a_poll_outlasts_the_clients_own_attempts(self):
        answer, _ = self.call(lambda: atai_api.get("sessions", "ses_1"), 7, requests.ConnectionError("reset"))
        self.assertEqual(answer, {"ok": True})

    def test_a_create_that_may_have_been_applied_is_sent_once(self):
        for error in (requests.ReadTimeout("timed out"), Refused(502)):
            answer, calls = self.call(lambda: atai_api.create_package("blp_1", "n"), 1, error)
            self.assertIsInstance(answer, atai_api.ApiError)
            self.assertEqual(len(calls), 1)

    def test_a_refusal_is_raised_at_once(self):
        answer, calls = self.call(lambda: atai_api.get("sessions", "ses_1"), 9, Refused(404, "not_found"))
        self.assertEqual((answer.status_code, len(calls)), (404, 1))


class Requests(unittest.TestCase):
    def test_platform_calls_carry_auth_and_client(self):
        """Every platform call names agent_skills as its X-Atai-Client."""
        def fake(method, url, body=None):
            return b"a,b\n" if "/files/" in url else {"file_id": "f", "data": []}
        with tempfile.TemporaryDirectory() as d, platform(fake) as sent:
            src = os.path.join(d, "a.csv")
            open(src, "w").close()
            atai_api.check_auth(log=lambda *a: None)
            atai_api.upload_file(src, "renamed.csv")
            atai_api.query("ses_1", {})
            self.assertEqual(deliver.fetch("/api/files/fil_1/content"), "a,b\n")
        self.assertEqual(len(sent), 4)
        self.assertEqual(sent[-1][1], "https://x/api/files/fil_1/content")     # against the root, not /api/api
        for _, _, headers in sent:
            self.assertEqual((headers["Authorization"], headers["X-Atai-Client"]), ("Bearer k", "agent_skills"))

    def test_a_presigned_result_url_gets_no_key(self):
        with platform(lambda *a: b"x") as sent:
            atai_api.read_result("https://bucket.test/o?sig=1")
        self.assertEqual(sent[0][2], {})

    def test_an_upload_keeps_the_name_it_is_given(self):
        names = []

        def fake(method, url, body=None):
            names.append(body.fields["file"][0])
            return {"file_id": names[-1]}
        with tempfile.NamedTemporaryFile(suffix=".csv") as f, platform(fake):
            self.assertEqual(atai_api.upload_file(f.name, "osm-x.csv")["file_id"], "osm-x.csv")
        self.assertEqual(names, ["osm-x.csv"])

    def test_list_all_passes_the_cursor_back(self):
        pages = {None: {"data": [{"id": 1}], "has_more": True, "next_cursor": "c"}, "c": {"data": [{"id": 2}]}}

        def fake(method, url, body=None):
            return pages["c" if "after=c" in url else None]
        with platform(fake):
            self.assertEqual([t["id"] for t in atai_api.list_trials("opt_1")], [1, 2])

    def test_optimization_request(self):
        """The body `optimize.py` posts, as SKILL.md documents it."""
        posted = []

        def fake(method, url, body=None):
            posted.append((url, body))
            return {"id": "opt_1"}
        with platform(fake):
            atai_api.agents().optimizations.create("blp_1", objective="macro_f1", name="n", search_space={"parameters": {}},
                                                   max_trials=2, overrides={"values": {}}, training_examples=[{"name": "t"}], validation_examples=[{"name": "v"}])
        self.assertEqual(posted, [("https://x/api/agents/optimizations", {
            "blueprint_id": "blp_1", "objective": "macro_f1", "name": "n", "search_space": {"parameters": {}},
            "budget": {"max_trials": 2}, "overrides": {"values": {}},
            "training_examples": [{"name": "t"}], "validation_examples": [{"name": "v"}]})])


@unittest.skipIf(library_embeddings is None, "numpy not installed")
class TestLibraryServing(unittest.TestCase):
    """--serving cuts the library's windows as the platform does and saves them in batch's shape."""

    def test_windows_skip_the_joins_between_pieces(self):
        self.assertEqual(library_embeddings.firsts(12, 4, 2), [0, 2, 4, 6, 8])
        # two pieces of 6 rows: the window at row 4 crosses the join at row 6 and is left out
        pieces = [{"row": 0, "rows": 6}, {"row": 6, "rows": 6}]
        self.assertEqual(library_embeddings.firsts(12, 4, 2, pieces), [0, 2, 6, 8])

    EMB = {"id": "blp_emb", "key": "bp-embeddings"}

    def serve(self, *args, out=None, session_bp="blp_emb", answer=None, failing_query=False, key="bp",
              serving=True):
        """main (--serving unless serving=False) against a fake platform; returns out, the windows
        asked, the other calls. The embeddings blueprint is already made (in library_state.json)."""
        roles, out = tempfile.mkdtemp(), out or tempfile.mkdtemp()
        os.makedirs(os.path.join(roles, "library"))
        manifest = {"channels": ["x", "y"], "states": ["a", "b"], "library": {"files": []}}
        for state, rows in (("a", 8), ("b", 8)):
            with open(os.path.join(roles, "library", f"{state}.csv"), "w") as fh:
                fh.write("timestamp,x,y\n" + "".join(f"{100 + i * 0.02:.3f},{i},{-i}\n" for i in range(rows)))
            manifest["library"]["files"].append({"file": f"library/{state}.csv", "state": state, "rows": rows})
        asked, calls = [], []

        def fake(method, url, body=None):
            if url.endswith("/query"):
                if failing_query:
                    raise Refused(500)
                asked.append(body["events"][0]["event_data"]["contents"])
                if answer:
                    return {"response": {"data": [answer]}}
                x0 = body["events"][0]["event_data"]["contents"][0][0]
                vec = list(np.random.default_rng(int(x0) + len(asked)).normal(size=6))
                return {"response": {"data": [{"invalid": "false", "embedding_x": vec[:3], "embedding_y": vec[3:]}]}}
            path = url.split("/api/agents")[1]
            calls.append((method, path))
            if "/blueprints/" in path:
                return {"document": {"values": {"window_size": 4, "step_size": 4}}}
            if method == "POST" and path in ("/packages", "/deployments", "/sessions"):
                return {"id": {"/packages": "pkg_s", "/deployments": "dpl_s", "/sessions": "ses_s"}[path]}
            if method == "GET" and path.startswith("/packages/"):
                return {"id": path.split("/")[-1], "status": "ready", "blueprints": [{"blueprint_id": session_bp}]}
            if method == "GET" and path.startswith("/deployments/"):
                return {"id": path.split("/")[-1], "status": "ready", "package_id": "pkg_app"}
            if method == "GET" and path.startswith("/sessions/"):
                return {"id": path.split("/")[-1], "status": "running", "deployment_id": "dpl_app"}
            return {}
        json.dump({"blueprint": {"key": key, "id": "blp_" + key}}, open(os.path.join(out, "test_state.json"), "w"))
        lib = os.path.join(out, "library_state.json")
        if not os.path.exists(lib):
            json.dump({"endpoint": "https://x", "embeddings_blueprint": self.EMB}, open(lib, "w"))
        with mock.patch.multiple(library_embeddings, load_dotenv=lambda: None, check_auth=lambda log: None,
                                 load_manifest=lambda roles: manifest), \
                platform(fake):
            library_embeddings.main(["--roles", roles, "--out", out, *(["--serving"] if serving else []), *args])
        return out, asked, calls

    def test_serving_route_writes_what_the_view_reads(self):
        out, asked, _ = self.serve("--session", "ses_app")
        self.assertIn([[4.0, 5.0, 6.0, 7.0], [-4.0, -5.0, -6.0, -7.0]], asked)   # queries run 4 at a time
        with open(os.path.join(out, "library_embeddings", "a.csv")) as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([(r["start_timestamp"], r["finish_timestamp"]) for r in rows],
                         [("100.000", "100.060"), ("100.080", "100.140")])
        summary = json.load(open(os.path.join(out, "library_embeddings.json")))
        self.assertEqual((summary["windows"], summary["per_state"]), (4, {"a": 2, "b": 2}))
        self.assertEqual(summary["route"], "through a serving session")
        # rerun with every output already there: the route stays the one that made them
        summary["route"] = "in batch"
        json.dump(summary, open(os.path.join(out, "library_embeddings.json"), "w"))
        self.serve("--session", "ses_app", out=out)
        self.assertEqual(json.load(open(os.path.join(out, "library_embeddings.json")))["route"], "in batch")

    def test_its_own_session_deployment_and_package_are_deleted_however_the_run_ends(self):
        out, _, calls = self.serve()
        self.assertIn(("POST", "/packages"), calls)
        deleted = [c[1] for c in calls if c[0] == "DELETE"]
        self.assertEqual(deleted, ["/sessions/ses_s", "/deployments/dpl_s", "/packages/pkg_s"])
        self.assertFalse(os.path.exists(os.path.join(out, "library_serving_state.json")))
        out = tempfile.mkdtemp()                          # a query fails: they are deleted all the same
        with self.assertRaises(atai_api.ApiError):
            _, _, calls = self.serve(out=out, failing_query=True)
        self.assertFalse(os.path.exists(os.path.join(out, "library_serving_state.json")))

    def test_a_left_serving_session_or_another_blueprint_stops_it(self):
        out = tempfile.mkdtemp()
        json.dump({"package": "pkg_old", "deployment": "dpl_old", "session": "ses_old"},
                  open(os.path.join(out, "library_serving_state.json"), "w"))
        with self.assertRaises(SystemExit) as e:
            self.serve(out=out)
        self.assertIn("cleanup.py", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            self.serve("--session", "ses_other", session_bp="blp_another")
        self.assertIn("not the embeddings blueprint", str(e.exception))

    def test_a_session_without_embeddings_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            self.serve("--session", "ses_app", answer={"predicted_state": "a"})
        self.assertIn("output_embeddings", str(e.exception))

    def test_another_blueprints_outputs_stop_it_even_after_cleanup(self):
        out, _, _ = self.serve("--session", "ses_app")
        os.remove(os.path.join(out, "library_state.json"))    # moved aside: the summary still says
        with self.assertRaises(SystemExit) as e:
            self.serve("--session", "ses_app", out=out, key="new-bp")
        self.assertIn("library_embeddings.json", str(e.exception))
        out = tempfile.mkdtemp()                             # a batch run under way for another blueprint
        json.dump({"endpoint": "https://x", "blueprint": "old-bp", "package": "pkg_l", "runs": {}},
                  open(os.path.join(out, "library_state.json"), "w"))
        for serving in (True, False):
            with self.assertRaises(SystemExit) as e:
                self.serve("--session", "ses_app", out=out, serving=serving)
            self.assertIn("old-bp", str(e.exception))

    def test_a_rerun_with_nothing_to_embed_starts_nothing_and_keeps_the_route(self):
        out, _, _ = self.serve("--session", "ses_app")
        for serving in (True, False):                       # --serving without --session, then batch
            _, asked, calls = self.serve(out=out, serving=serving)
            self.assertEqual((asked, [c for c in calls if c[0] != "GET"]), ([], []))
            self.assertEqual(json.load(open(os.path.join(out, "library_embeddings.json")))["route"],
                             "through a serving session")


if __name__ == "__main__":
    unittest.main()


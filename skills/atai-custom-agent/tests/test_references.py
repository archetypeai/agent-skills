"""Network-free tests for the custom blueprint skill references.

    python -m pytest skills/atai-custom-agent/tests -q

No credentials, no network: the platform is a fake client. The example blueprints are checked against the committed
snapshot of production's node registry (references/node-registry.prod.json).
"""
import glob
import importlib.util
import json
import os
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from archetypeai import ApiError

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(HERE, "..", "references")

spec = importlib.util.spec_from_file_location("custom_agent", os.path.join(REFS, "custom_agent.py"))
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)

with open(os.path.join(REFS, "node-registry.prod.json")) as _f:
    _reg = json.load(_f)
REG = {n["key"]: n for n in _reg["nodes"] + _reg["connectors"]}
BLUEPRINTS = sorted(glob.glob(os.path.join(REFS, "blueprints", "*.yaml")))


def text(name):
    with open(os.path.join(REFS, "blueprints", name)) as f:
        return f.read()


class ExampleBlueprints(unittest.TestCase):
    def test_examples_present(self):
        self.assertEqual([os.path.basename(b) for b in BLUEPRINTS],
                         ["newton-c-video-summary-batch.yaml", "newton-c-video-summary.yaml",
                          "omega-ad-custom.yaml", "omega-embed-stats.yaml"])

    def test_every_example_passes_the_check(self):
        for b in BLUEPRINTS:
            nodes, edges, problems = ca.check(text(os.path.basename(b)), REG)
            self.assertEqual(problems, [], os.path.basename(b))
            self.assertGreater(len(edges), 5)

    def test_batch_video_variant_ends_in_records_sink(self):
        nodes, _, _ = ca.check(text("newton-c-video-summary-batch.yaml"), REG)
        self.assertEqual(nodes["sink"], "RecordsSink")
        self.assertIn("ManualGenerationResultsParserNode", nodes.values())
        nodes, _, _ = ca.check(text("newton-c-video-summary.yaml"), REG)
        self.assertEqual(nodes["sink"], "TextSink")


class Trainable(unittest.TestCase):
    def test_ad_template_is_trainable(self):
        src = text("omega-ad-custom.yaml")
        nodes, _, _ = ca.check(src, REG)
        self.assertIn("AnomalyDetectorNode", nodes.values())
        self.assertIn("\nmetrics:", "\n" + src)
        self.assertIn("primary: anomaly.macro_f1", src)
        self.assertIn("threshold: ${required}", src)

    def test_zero_shot_examples_have_no_metrics(self):
        for name in ("omega-embed-stats.yaml", "newton-c-video-summary.yaml"):
            self.assertNotIn("\nmetrics:", "\n" + text(name))

    def test_spec_matches_blueprint_metrics(self):
        with open(os.path.join(REFS, "optimize", "omega-ad-tep.json")) as f:
            spec = json.load(f)
        self.assertEqual(spec["primary"], "anomaly.macro_f1")
        self.assertEqual(set(spec["ground_truth"]["training"]), {"anomaly"})
        for p in spec["search_space"].values():
            self.assertTrue(all(isinstance(v, (int, str)) and not isinstance(v, bool)
                                for v in p["spec"]["values"]))


class Check(unittest.TestCase):
    def test_unknown_node_key(self):
        bad = text("omega-embed-stats.yaml").replace("key: ChannelFeaturesNode", "key: ChannelStatsNode")
        _, _, problems = ca.check(bad, REG)
        self.assertTrue(any("ChannelStatsNode" in p for p in problems))

    def test_unknown_port(self):
        bad = text("omega-embed-stats.yaml").replace("to: sink.in }", "to: sink.input }")
        _, _, problems = ca.check(bad, REG)
        self.assertTrue(any("no input `input`" in p for p in problems))

    def test_configured_ports_are_accepted(self):
        # TeeNode / ConcatColumnsNode name their ports in config (ports: [emb, feat])
        _, edges, problems = ca.check(text("omega-embed-stats.yaml"), REG)
        self.assertIn(("tee", "emb", "encoder", "in"), edges)
        self.assertEqual(problems, [])

    def test_two_sinks_allowed(self):
        # batch runs several sinks (a detector's CSV plus a DetectionSink); only serving needs one
        two = text("omega-embed-stats.yaml").replace(
            "nodes:\n", "nodes:\n  sink2:\n    key: RecordsSink\n    config:\n      format: jsonl\n\n", 1)
        _, _, problems = ca.check(two, REG)
        self.assertEqual(problems, [])

    def test_two_sources_flagged(self):
        two = text("omega-embed-stats.yaml").replace(
            "nodes:\n", "nodes:\n  source2:\n    key: RecordsSource\n\n", 1)
        _, _, problems = ca.check(two, REG)
        self.assertTrue(any("2 source(s)" in p for p in problems))

    def test_config_port_names(self):
        # object entries in config.ports, e.g. { name: raw, enabled: ... }
        self.assertEqual(sorted(ca.config_port_names("emb, feat, { name: raw, enabled: ${values.x} }")),
                         ["emb", "feat", "raw"])

    def test_sandbox_only_node_flagged(self):
        bad = text("omega-embed-stats.yaml").replace("key: ValueInterpolationNode", "key: x_PassthroughNode")
        _, _, problems = ca.check(bad, REG)
        self.assertTrue(any("x_PassthroughNode" in p for p in problems))


class Outputs(unittest.TestCase):
    def test_millisecond_timestamps_refused(self):
        with tempfile.TemporaryDirectory() as d:
            ms, sec = os.path.join(d, "ms.csv"), os.path.join(d, "s.csv")
            with open(ms, "w") as f:
                f.write("timestamp,a\n1577883600004,1\n")
            with open(sec, "w") as f:
                f.write("timestamp,a\n1577883600.004,1\n")
            ca.check_timestamps(sec)
            with self.assertRaises(SystemExit):
                ca.check_timestamps(ms)

    def test_invalid_share(self):
        csv_body = b"finish_timestamp,predicted_label,invalid\n1,INVALID_STATE,true\n2,normal,false\n"
        self.assertEqual(ca.invalid_share(csv_body), (0.5, 2))
        self.assertEqual(ca.invalid_share(b'{"invalid": true}\n'), (1.0, 1))
        self.assertIsNone(ca.invalid_share(b'{"score": 1}\n'))


class Fake:
    """Stands in for the client: records each call, and answers from `answers` (a value, or a list used in turn)."""

    def __init__(self, **answers):
        self.calls, self.answers = [], answers
        self.agents, self.projects, self.files = Node(self, ""), Node(self, "projects."), Node(self, "files.")

    def names(self):
        return [c[0] for c in self.calls]

    def of(self, name):
        return next(c for c in self.calls if c[0] == name)


class Node:
    def __init__(self, fake, path):
        self._fake, self._path = fake, path
        self.__qualname__ = path

    def __getattr__(self, name):
        return Node(self._fake, f"{self._path}{name}.")

    def __call__(self, *args, **kwargs):
        name = self._path.rstrip(".")
        self._fake.calls.append((name, args, kwargs))
        ans = self._fake.answers.get(name.replace(".", "_"), {})
        if isinstance(ans, list):
            ans = ans.pop(0) if len(ans) > 1 else ans[0]
        if isinstance(ans, Exception):
            raise ans
        return ans


def refusal(status, code):
    return ApiError({"errors": [{"code": code, "message": code}]}, status_code=status)


class Platform(unittest.TestCase):
    """What the script sends, with the client faked."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.st = ca.State(os.path.join(self.dir.name, "state.json"))
        for p in (mock.patch.object(ca, "ROOT", "https://x.invalid"), mock.patch.object(ca, "log", lambda m: None),
                  mock.patch.object(ca.time, "sleep", lambda s: None)):
            p.start()
            self.addCleanup(p.stop)

    def fake(self, **answers):
        f = Fake(get_node_registry=_reg, **answers)
        p = mock.patch.object(ca, "CLIENT", f)
        p.start()
        self.addCleanup(p.stop)
        return f

    def create(self, values='{"data_columns": ["a"]}', **kw):
        a = NS(blueprint=os.path.join(REFS, "blueprints", "omega-embed-stats.yaml"), key="my", values=values,
               project=None, project_name="Custom Agents", no_package=False, force=False)
        ca.cmd_create(NS(**{**vars(a), **kw}), self.st)

    def test_the_client_is_tagged(self):
        env = {"ATAI_API_KEY": "k", "ATAI_API_ENDPOINT": "https://x.invalid/api/"}
        with mock.patch.dict(os.environ, env), mock.patch.object(ca, "ArchetypeAI") as made:
            ca.connect()
            self.assertEqual(ca.ROOT, "https://x.invalid")
        self.assertEqual(made.call_args.kwargs["client"], "agent_skills")
        self.assertEqual(made.call_args.kwargs["api_endpoint"], "https://x.invalid/api")

    def test_create_pins_values_on_a_copy_and_packages_it(self):
        f = self.fake(projects_create={"id": "prj_1"}, blueprints_create={"id": "blp_t"},
                      blueprints_copy={"id": "blp_c"}, packages_create={"id": "pkg_1"})
        self.create()
        _, args, kw = f.of("blueprints.create")
        self.assertEqual((args, kw["project_id"]), (("my-template",), "prj_1"))
        self.assertEqual(kw["yaml_document"], text("omega-embed-stats.yaml"))
        self.assertEqual(f.of("blueprints.copy")[1:], (("blp_t", "prj_1", "my"),
                                                       {"overrides": {"values": {"data_columns": ["a"]}}}))
        self.assertEqual(f.of("packages.create")[1], ("blp_c",))
        self.assertEqual((self.st["template_blueprint"], self.st["blueprint"], self.st["package"]), ("blp_t", "blp_c", "pkg_1"))

    def test_free_trial_refusal_says_what_to_do(self):
        self.fake(projects_create={"id": "prj_1"}, blueprints_create=refusal(403, "capability_locked"))
        with self.assertRaises(SystemExit) as e:
            self.create()
        self.assertIn("free trial can't create blueprints", str(e.exception))

    def test_other_refusals_show_the_platforms_error(self):
        self.fake(projects_create={"id": "prj_1"}, blueprints_create=refusal(409, "conflict"))
        with self.assertRaises(SystemExit) as e:
            self.create()
        self.assertIn("create refused (409)", str(e.exception))
        self.assertNotIn("free trial", str(e.exception))

    def test_outages(self):
        gone = ApiError("no answer", status_code=None)
        f = self.fake(sessions_get=[gone, refusal(503, "x"), {"status": "running"}])
        self.assertEqual(ca.call(ca.agents().sessions.get, "ses_1"), {"status": "running"})
        self.assertEqual(len(f.calls), 3)
        applied = ApiError("no answer", status_code=None, may_have_succeeded=True)
        f = self.fake(packages_create=applied)
        with self.assertRaises(SystemExit):
            ca.call(ca.agents().packages.create, "blp_1")
        self.assertEqual(len(f.calls), 1)                      # may have been applied: never sent again

    def batch(self, **answers):
        f = self.fake(deployments_create={"id": "dpl_1"}, deployments_get={"status": "ready"}, sessions_create={"id": "ses_1"},
                      files_local_upload={"file_id": "s_1.csv"}, **answers)
        self.st["package"] = "pkg_1"
        a = NS(package=None, new_deployment=False, timeout=60, out=os.path.join(self.dir.name, "out"),
               input=os.path.join(REFS, "sample_data", "synthetic_2ch_100hz.csv"))
        return f, a

    def test_batch_on_the_sample(self):
        f, a = self.batch(sessions_get={"status": "completed", "job_id": "job_1"},
                          sessions_get_results={"data": [{"data": {"ref": "/api/files/fil_1/content", "filename": "o.jsonl"}}]},
                          files_local_requests_download=NS(content=b'{"a": 1}\n'))
        ca.cmd_batch(a, self.st)                               # the bundled sample passes the timestamp check
        self.assertEqual(f.of("sessions.create")[1:],
                         (("dpl_1",), {"source": [{"type": "file", "id": "s_1.csv", "format": "csv"}]}))
        self.assertEqual(f.of("files.local.requests_download")[1], ("https://x.invalid/api/files/fil_1/content",))
        with open(os.path.join(a.out, "o.jsonl"), "rb") as out:
            self.assertEqual(out.read(), b'{"a": 1}\n')

    def test_batch_stops_on_a_job_error(self):
        f, a = self.batch(sessions_get={"status": "running", "job_id": "job_1"},
                          requests_get={"data": [{"level": "ERROR", "message": "pod exit 1"}]})
        with mock.patch("builtins.print"), self.assertRaises(SystemExit):
            ca.cmd_batch(a, self.st)
        self.assertEqual(f.of("requests_get")[1], ("https://x.invalid/api/batch/jobs/job_1/events",))
        self.assertIn("sessions.cancel", f.names())

    def test_serving_is_removed_when_a_query_fails(self):
        f = self.fake(deployments_create={"id": "dpl_1"}, sessions_create={"id": "ses_1"}, deployments_get=[
            {"status": "ready"}, {"status": "ready"}, {"status": "stopped"}], sessions_get={"status": "running"})
        with self.assertRaises(ZeroDivisionError):
            ca.serving(self.st, "pkg_1", lambda ses: 1 / 0)
        self.assertEqual(f.names()[-6:], ["sessions.cancel", "sessions.delete", "deployments.get", "deployments.stop",
                                          "deployments.get", "deployments.delete"])

    def test_optimize_promote(self):
        roles = os.path.join(self.dir.name, "roles")
        for role in ("library", "validation"):
            os.makedirs(os.path.join(roles, role))
            with open(os.path.join(roles, role, "a.csv"), "w") as fh:
                fh.write("timestamp,x\n1.0,1\n")
        with open(os.path.join(roles, "manifest.json"), "w") as fh:
            json.dump({"timestamp_column": "timestamp", "channels": ["x"]}, fh)
        trials = [{"id": "otr_1", "status": "completed", "objective_value": 0.5},
                  {"id": "otr_2", "status": "completed", "objective_value": 0.8}, {"id": "otr_3", "status": "failed"}]
        f = self.fake(files_local_upload={"file_id": "f"}, optimizations_create={"id": "opt_1"},
                      optimizations_get={"status": "completed"}, optimizations_list_trials={"data": trials},
                      optimizations_promote_trial={"id": "blp_p"}, packages_create={"id": "pkg_p"})
        self.st["template_blueprint"] = "blp_t"
        ca.cmd_optimize(NS(spec=os.path.join(REFS, "optimize", "omega-ad-tep.json"), roles=roles, blueprint=None,
                           out=self.dir.name), self.st)
        _, args, kw = f.of("optimizations.create")
        self.assertEqual((args, kw["primary"], kw["max_trials"]), (("blp_t",), "anomaly.macro_f1", 4))
        self.assertEqual(kw["overrides"]["values"]["data_columns"], ["x"])
        self.assertEqual(kw["training_examples"][0]["ground_truth"]["anomaly"]["from"], {"constant": "normal"})
        self.assertEqual(kw["validation_examples"][0]["ground_truth"]["anomaly"]["from"], {"column": "label"})
        ca.cmd_promote(NS(trial=None, key="best", name=None, no_package=False), self.st)
        self.assertEqual(f.of("optimizations.promote_trial")[1:], (("opt_1", "otr_2"), {"blueprint_key": "best",
                                                                                       "name": "best (promoted)"}))
        self.assertEqual((self.st["promoted"], self.st["package"]), ("blp_p", "pkg_p"))

    def test_cleanup_twice(self):
        f = self.fake(sessions_get={"status": "completed"}, deployments_get={"status": "stopped"})
        self.st.update(project="prj_1", sessions=["ses_1", "ses_2"], batch_deployment="dpl_1", package="pkg_1")
        ca.cmd_cleanup(NS(packages=False), self.st)
        self.assertEqual(f.names().count("sessions.delete"), 2)
        self.assertNotIn("packages.delete", f.names())
        ca.cmd_cleanup(NS(packages=True), self.st)
        self.assertEqual(f.names()[-1], "packages.delete")
        n = len(f.calls)
        ca.cmd_cleanup(NS(packages=True), self.st)
        self.assertEqual((len(f.calls), dict(self.st)), (n, {"project": "prj_1", "sessions": []}))


if __name__ == "__main__":
    unittest.main()

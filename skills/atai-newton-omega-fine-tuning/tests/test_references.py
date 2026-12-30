"""Network-free tests for the atai-newton-omega-fine-tuning references (python -m pytest)."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "references"))

import omega_ft as api  # noqa: E402


class Config(unittest.TestCase):
    def test_every_endpoint_form(self):
        for ep in ("https://platform.u1.archetypeai.app", "https://platform.u1.archetypeai.app/api/",
                   "https://platform.u1.archetypeai.app/v0.5"):
            self.assertEqual(api.api_base(ep), "https://platform.u1.archetypeai.app/api")

    def test_output_ref_is_not_doubled(self):
        self.assertEqual(api.ref_path("/api/files/fil_1/content"), "/files/fil_1/content")


class FakeFiles:
    def __init__(self, error=None):
        self.local, self.error, self.sent = self, error, []

    def get_metadata(self, file_id):
        if self.error:
            raise self.error
        if file_id not in [name for name, _ in self.sent]:
            raise api.ApiError({}, status_code=404)
        return {"file_id": file_id, "is_valid": True}

    def upload(self, path):
        self.sent.append((Path(path).name, Path(path).read_text()))
        return {"file_id": Path(path).name}


class FakeClient:
    """Stands in for ArchetypeAI: records each POST, answers GETs from a list."""
    api_endpoint = "https://x/api"

    def __init__(self, gets=(), files=None):
        self.gets, self.posts, self.files = list(gets), [], files

    def requests_get(self, url, params=None):
        answer = self.gets.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def requests_post(self, url, data_payload, additional_headers=None, idempotent=False):
        self.posts.append((url, data_payload, idempotent))
        return {"id": "job_1"}

    def requests_download(self, url):
        return mock.Mock(text=url)


def use(fake):
    return mock.patch.object(api, "client", lambda: fake)


class Client(unittest.TestCase):
    def test_tagged_and_built_from_the_environment(self):
        env = {"ATAI_API_KEY": "k", "ATAI_API_ENDPOINT": "https://platform.u1.archetypeai.app"}
        api.client.cache_clear()
        with mock.patch.dict("os.environ", env), mock.patch.object(api, "load_dotenv"):
            c = api.client()
        api.client.cache_clear()
        self.assertEqual(c.api_endpoint, "https://platform.u1.archetypeai.app/api")
        self.assertEqual(c.auth_headers["X-Atai-Client"], "agent_skills")

    def test_a_create_is_never_marked_safe_to_repeat(self):
        fake = FakeClient()
        with use(fake):
            api.post("/fine-tuning/jobs", {"model": "m"})
        self.assertEqual(fake.posts, [("https://x/api/fine-tuning/jobs", '{"model": "m"}', False)])

    def test_output_download_keeps_one_api_prefix(self):
        with use(FakeClient()):
            self.assertEqual(api.fetch_ref("/api/files/fil_1/content"), "https://x/api/files/fil_1/content")


class Upload(unittest.TestCase):
    def test_file_goes_up_under_its_content_name(self):
        files = FakeFiles()
        with tempfile.TemporaryDirectory() as d, use(FakeClient(files=files)):
            p = Path(d, "train.csv")
            p.write_text("a")
            name = api.upload(p)
            self.assertEqual(name, api.upload_name(p))
            self.assertEqual(api.upload(p), name)          # again: reused, not replaced
            self.assertEqual(files.sent, [(name, "a")])
            p.write_text("b")
            self.assertNotEqual(name, api.upload_name(p))

    def test_only_a_404_means_not_uploaded_yet(self):
        with tempfile.TemporaryDirectory() as d, use(FakeClient(files=FakeFiles(api.ApiError({}, status_code=403)))):
            p = Path(d, "train.csv")
            p.write_text("a")
            self.assertRaises(api.ApiError, api.upload, p)


class Watch(unittest.TestCase):
    def watch(self, gets, **kw):
        out = io.StringIO()
        with use(FakeClient(gets)), mock.patch.object(api.time, "sleep"), contextlib.redirect_stdout(out):
            job = api.watch("/fine-tuning/jobs/ftj_1", api.FT_TERMINAL, feed="logs", **kw)
        return job, out.getvalue()

    def test_survives_an_outage_and_prints_each_event_once(self):
        event = {"id": "e1", "level": "FAILED", "type": "training.failed", "message": "Read-only file system"}
        job, out = self.watch([{"status": "RUNNING"}, {"data": [event]}, api.ApiError({}, status_code=503),
                               api.ApiError("no answer"), {"status": "FAILED"}, {"data": [event]}])
        self.assertFalse(api.succeeded(job))
        self.assertEqual(out.count("FAILED training.failed: Read-only file system"), 1)

    def test_a_wrong_id_stops_at_once(self):
        with self.assertRaises(api.ApiError):
            self.watch([api.ApiError({}, status_code=404)])

    def test_completed_is_not_enough(self):
        self.assertTrue(api.succeeded({"status": "COMPLETED", "outcome": "SUCCESS"}))
        self.assertTrue(api.succeeded({"status": "SUCCEEDED"}))
        self.assertFalse(api.succeeded({"status": "COMPLETED", "outcome": "FAILED"}))
        self.assertFalse(api.succeeded({"status": "CANCELLED"}))


class Pagination(unittest.TestCase):
    def test_follows_cursor_and_returns_oldest_first(self):
        pages = {None: {"data": [3, 2], "has_more": True, "next_cursor": "c"},
                 "c": {"data": [1], "has_more": False}}
        self.assertEqual(api.list_all("/x", get=lambda p, q: pages[q.get("after")]), [1, 2, 3])


class Data(unittest.TestCase):
    def test_class_files_and_columns(self):
        with tempfile.TemporaryDirectory() as d:
            for split, cls, name in (("train", "attack", "a.csv"), ("train", "normal", "n.csv")):
                p = Path(d, split, cls)
                p.mkdir(parents=True)
                (p / name).write_text("timestamp,s1,s2\n1,0.1,0.2\n")
            files = api.class_files(d, "train")
            self.assertEqual([c for _, c in files], ["attack", "normal"])
            self.assertEqual(api.data_columns(files[0][0]), ["s1", "s2"])

    def test_upload_name_changes_with_content(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "x.csv")
            p.write_text("a")
            first = api.upload_name(p)
            p.write_text("b")
            self.assertNotEqual(first, api.upload_name(p))
            self.assertTrue(first.startswith("omega_x_") and first.endswith(".csv"))


class Bodies(unittest.TestCase):
    def test_head_body(self):
        b = api.head_body([("t.csv", "normal")], [("v.csv", "attack")], "run", ["s1"], window=64, step=2)
        self.assertEqual(b["model"], "omega")
        self.assertEqual(b["method"]["type"], "head")
        self.assertEqual(b["method"]["head"]["reader"], {"window_size": 64, "step_size": 2, "data_columns": ["s1"]})
        self.assertEqual(b["training_files"], [{"type": "n_shot", "file_id": "t.csv", "label": "normal", "format": "csv"}])
        self.assertEqual(b["validation_files"][0]["label"], "attack")

    def test_inference_body_attaches_head_and_required_n_shots(self):
        b = api.inference_body(["e.csv"], [("v.csv", "normal")], "ckp_1", "j", ["s1"], window=64)
        self.assertEqual(b["pipeline_key"], "machine-state-classification")
        i = b["inputs"]
        self.assertEqual(i["worker.fine_tune_checkpoint"][0]["checkpoint_id"], "ckp_1")
        self.assertEqual(i["worker.n_shots"], [{"file_id": "v.csv", "metadata": {"class": "normal"}}])
        self.assertEqual(i["worker.inference"], [{"file_id": "e.csv"}])
        self.assertEqual(b["parameters"]["worker"]["config"]["reader_config"]["window_size"], 64)
        self.assertNotIn("classifier_config", b["parameters"]["worker"]["config"])


class Checkpoints(unittest.TestCase):
    def test_best_is_highest_step(self):
        cks = [{"id": "a", "step": 1}, {"id": "b", "step": 20}, {"id": "c", "step": 11}]
        self.assertEqual(api.best_checkpoint(cks)["id"], "b")
        self.assertIsNone(api.best_checkpoint([]))

    def test_collapse_is_the_one_class_score(self):
        self.assertTrue(api.collapsed([{"step": 1, "metrics": {"macro_f1": 0.3324}}], 2))
        self.assertFalse(api.collapsed([{"step": 1, "metrics": {"macro_f1": 0.96}}], 2))
        self.assertFalse(api.collapsed([{"step": 1}, {"step": 2}], 2))
        self.assertTrue(api.collapsed([{"step": 1, "metrics": {"macro_f1": 1 / 6}}], 3))


class Scoring(unittest.TestCase):
    def test_predictions_and_score(self):
        text = "timestamp,Prediction\n1,normal\n2,attack\n3,normal\n"
        self.assertEqual(api.predictions(text), ["normal", "attack", "normal"])
        r = api.score([("normal", "normal"), ("normal", "attack"), ("attack", "attack")])
        self.assertEqual((r["correct"], r["n"]), (2, 3))
        self.assertAlmostEqual(r["per_class"]["normal"]["recall"], 0.5)
        self.assertAlmostEqual(r["per_class"]["attack"]["precision"], 0.5)

    def test_one_class_predictor_scores_a_third(self):
        pairs = [("normal", "normal")] * 50 + [("attack", "normal")] * 50
        self.assertAlmostEqual(api.score(pairs)["macro_f1"], 1 / 3, places=3)


if __name__ == "__main__":
    unittest.main()

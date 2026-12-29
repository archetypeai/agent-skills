"""Network-free unit tests for the reference scripts (python -m unittest / pytest)."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REFERENCES = Path(__file__).resolve().parent.parent / "references"
sys.path.insert(0, str(REFERENCES))

import _common  # noqa: E402
import explain_knn  # noqa: E402

SAMPLE = REFERENCES / "sample_data"


def _fake_response(payload: dict):
    response = mock.MagicMock()
    response.__enter__.return_value = io.BytesIO(json.dumps(payload).encode())
    return response


def _http_error(code: int, body: str = "{}"):
    return urllib.error.HTTPError("https://example", code, "err", {}, io.BytesIO(body.encode()))


class MakeClientTest(unittest.TestCase):
    def test_client_names_agent_skills(self):
        """Omega calls carry X-Atai-Client: agent_skills (Nemotron calls go to NVIDIA, so they don't)."""
        env = {"ATAI_API_KEY": "test-key", "ATAI_API_ENDPOINT": "https://x.test/v0.5"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(_common, "load_dotenv_if_available", lambda: None):
            c = _common.make_client()
        self.assertEqual(c.api_endpoint, "https://x.test/api")
        self.assertEqual(c.auth_headers["X-Atai-Client"], "agent_skills")

    def test_endpoint_forms_normalise_to_api(self):
        for endpoint in ("https://x.test", "https://x.test/", "https://x.test/api",
                         "https://x.test/api/", "https://x.test/api/inference", "https://x.test/api/lens"):
            env = {"ATAI_API_KEY": "test-key", "ATAI_API_ENDPOINT": endpoint}
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(_common, "load_dotenv_if_available", lambda: None):
                self.assertEqual(_common.make_client().api_endpoint, "https://x.test/api", endpoint)


class OmegaSessionTest(unittest.TestCase):
    """Omega 1.5 on the Inference API: one session query per window, all channels together."""

    def _client(self, *responses):
        client = mock.MagicMock()
        client.api_endpoint = "https://x.test/api"
        client.requests_post.side_effect = list(responses)
        return client

    @staticmethod
    def _rows(channels: int, value: float = 0.5):
        return {"response": {"success": True, "response": [[value] * (channels * _common.EMBED_DIM)]}}

    def test_opens_session_with_window_and_splits_vectors_per_channel(self):
        client = self._client({"id": "s1"}, self._rows(2), {})
        with _common.OmegaSession(client, window_size=256) as session:
            vectors = session.embed([[0.0] * 256, [1.0] * 256])
        self.assertEqual([len(v) for v in vectors], [768, 768])
        open_call, query_call, cancel_call = client.requests_post.call_args_list
        self.assertTrue(open_call.args[0].endswith("/inference/sessions"))
        self.assertEqual(json.loads(open_call.kwargs["data_payload"]),
                         {"model": "omega-embedding", "values": {"window_size": 256, "step_size": 256}})
        self.assertTrue(query_call.args[0].endswith("/inference/sessions/s1/query"))
        body = json.loads(query_call.kwargs["data_payload"])
        self.assertEqual(body["model"], "omega-embedding")
        self.assertEqual(len(body["events"][0]["event_data"]["contents"]), 2)
        self.assertTrue(cancel_call.args[0].endswith("/inference/sessions/s1/cancel"))
        # Only the query may be sent twice: a repeated open could leave a second session behind.
        self.assertTrue(query_call.kwargs["idempotent"])
        self.assertFalse(open_call.kwargs["idempotent"])

    def test_reopens_ended_session_and_retries(self):
        from archetypeai.api_client import ApiError

        ended = ApiError.__new__(ApiError)
        ended.errors = [{"code": "session_not_running"}]
        client = self._client({"id": "s1"}, ended, {"id": "s2"}, self._rows(1))
        session = _common.OmegaSession(client, window_size=16)
        self.assertEqual(len(session.embed([[0.0] * 16])), 1)
        self.assertEqual(session.session_id, "s2")

    def test_short_input_fails_loudly(self):
        client = self._client({"id": "s1"}, {"response": {"success": False, "response": []}})
        with self.assertRaises(RuntimeError):
            _common.OmegaSession(client, window_size=256).embed([[0.0] * 100])

    def test_rejects_window_outside_range(self):
        for size in (8, 2048):
            with self.assertRaises(ValueError):
                _common.OmegaSession(mock.MagicMock(), window_size=size)


class DotenvTest(unittest.TestCase):
    """The repo-root .env convention: found by walking up from cwd."""

    def setUp(self):
        import tempfile

        self.root = Path(tempfile.mkdtemp())
        self.run_dir = self.root / "skills" / "x" / "references"
        self.run_dir.mkdir(parents=True)
        cwd = os.getcwd()
        os.chdir(self.run_dir)
        self.addCleanup(os.chdir, cwd)
        # Don't let a real .env next to _common.py leak into these tests.
        sibling = mock.patch.object(_common, "__file__", str(self.run_dir / "_common.py"))
        sibling.start()
        self.addCleanup(sibling.stop)

    def test_root_env_found_from_references_dir(self):
        (self.root / ".env").write_text("NVIDIA_API_KEY=nvapi-from-root\n")
        with mock.patch.dict(os.environ, {}, clear=True):
            loaded = _common.load_dotenv_if_available()
            self.assertEqual(os.environ["NVIDIA_API_KEY"], "nvapi-from-root")
        self.assertEqual([Path(p).resolve() for p in loaded], [(self.root / ".env").resolve()])

    def test_empty_exported_variable_does_not_mask_env_file(self):
        (self.root / ".env").write_text("NVIDIA_API_KEY=nvapi-from-root\n")
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": ""}, clear=True):
            _common.load_dotenv_if_available()
            self.assertEqual(os.environ["NVIDIA_API_KEY"], "nvapi-from-root")

    def test_real_environment_value_wins(self):
        (self.root / ".env").write_text("NVIDIA_API_KEY=nvapi-from-root\n")
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-exported"}, clear=True):
            _common.load_dotenv_if_available()
            self.assertEqual(os.environ["NVIDIA_API_KEY"], "nvapi-exported")

    def test_message_when_no_env_file(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            message = _common.missing_key_message("NVIDIA_API_KEY", "hint")
        self.assertIn("no .env was found", message)

    def test_message_when_key_missing_from_env_file(self):
        (self.root / ".env").write_text("ATAI_API_KEY=sk_x\n")
        with mock.patch.dict(os.environ, {}, clear=True):
            message = _common.missing_key_message("NVIDIA_API_KEY", "hint")
        self.assertIn("not set or empty in", message)
        self.assertIn(".env", message)


class ChatBodyTest(unittest.TestCase):
    def test_reasoning_off_via_chat_template(self):
        body = _common.chat_body("sys", "user")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("/no_think", body["messages"][0]["content"])

    def test_model_override(self):
        with mock.patch.dict(os.environ, {"NEMOTRON_MODEL": "nvidia/other"}):
            self.assertEqual(_common.chat_body("s", "u")["model"], "nvidia/other")

    def test_default_model(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_common.nemotron_model(), _common.NEMOTRON_MODEL)


class NemotronChatTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-test"})
        patcher.start()
        self.addCleanup(patcher.stop)
        sleep = mock.patch.object(_common.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_returns_content_without_think_block(self):
        reply = {"choices": [{"message": {"content": "<think>hmm</think> [1]"}}]}
        with mock.patch.object(_common.urllib.request, "urlopen", return_value=_fake_response(reply)):
            self.assertEqual(_common.nemotron_chat("s", "u"), "[1]")

    def test_403_explains_key_type(self):
        with mock.patch.object(_common.urllib.request, "urlopen", side_effect=_http_error(403)):
            with self.assertRaises(_common.NemotronError) as ctx:
                _common.nemotron_chat("s", "u")
        self.assertEqual(ctx.exception.status, 403)
        self.assertIn("NGC", str(ctx.exception))

    def test_410_explains_retirement(self):
        with mock.patch.object(_common.urllib.request, "urlopen", side_effect=_http_error(410)):
            with self.assertRaises(_common.NemotronError) as ctx:
                _common.nemotron_chat("s", "u")
        self.assertIn("retired", str(ctx.exception))

    def test_retries_transient_then_succeeds(self):
        reply = {"choices": [{"message": {"content": "ok"}}]}
        effects = [_http_error(503), _fake_response(reply)]
        with mock.patch.object(_common.urllib.request, "urlopen", side_effect=effects) as urlopen:
            self.assertEqual(_common.nemotron_chat("s", "u"), "ok")
        self.assertEqual(urlopen.call_count, 2)

    def test_does_not_retry_auth_failure(self):
        with mock.patch.object(_common.urllib.request, "urlopen", side_effect=_http_error(403)) as urlopen:
            with self.assertRaises(_common.NemotronError):
                _common.nemotron_chat("s", "u")
        self.assertEqual(urlopen.call_count, 1)


class ParseAndValidateTest(unittest.TestCase):
    def test_parse_object_inside_fences(self):
        text = 'Here:\n```json\n{"observation": "a", "likely_cause": "b", "checks": ["c"]}\n```'
        self.assertEqual(_common.parse_json(text, dict)["observation"], "a")

    def test_parse_array(self):
        self.assertEqual(_common.parse_json('x [{"a": 1}] y', list), [{"a": 1}])

    def test_parse_rejects_missing_json(self):
        with self.assertRaises(ValueError):
            _common.parse_json("no json here", dict)

    def test_validate_brief_trims_checks(self):
        brief = _common.validate_brief(
            {"observation": " a ", "likely_cause": "b", "checks": ["1", "", "2", "3", "4"]}
        )
        self.assertEqual(brief, {"observation": "a", "likely_cause": "b", "checks": ["1", "2", "3"]})

    def test_validate_brief_rejects_incomplete(self):
        for bad in ({"observation": "a", "likely_cause": "b", "checks": []},
                    {"observation": "", "likely_cause": "b", "checks": ["c"]},
                    {"likely_cause": "b", "checks": ["c"]}):
            with self.assertRaises(ValueError):
                _common.validate_brief(bad)

    def test_nemotron_brief_end_to_end_with_stubbed_chat(self):
        reply = '{"observation": "rms up", "likely_cause": "wear", "checks": ["inspect"]}'
        with mock.patch.object(_common, "nemotron_chat", return_value=reply) as chat:
            brief = _common.nemotron_brief("ctx", "degraded", {"degraded": 3}, {"b1": {}}, {"b1": {}})
        self.assertEqual(brief["checks"], ["inspect"])
        sent = json.loads(chat.call_args.args[1])
        self.assertEqual(sent["classifier"], {"verdict": "degraded", "knn_votes": {"degraded": 3}})
        self.assertNotIn("embedding", json.dumps(sent).lower())


class StatsTest(unittest.TestCase):
    def test_channel_stats_known_values(self):
        stats = _common.channel_stats([1.0, -1.0, 1.0, -1.0])
        self.assertEqual(stats["mean"], 0.0)
        self.assertEqual(stats["rms"], 1.0)
        self.assertEqual(stats["peak"], 1.0)
        self.assertEqual(stats["crest_factor"], 1.0)

    def test_constant_channel_does_not_divide_by_zero(self):
        stats = _common.channel_stats([0.0] * 8)
        self.assertEqual(stats["kurtosis"], 0.0)
        self.assertEqual(stats["crest_factor"], 0.0)


class SampleDataTest(unittest.TestCase):
    def test_incoming_is_two_256_windows_with_four_channels(self):
        names, series = _common.read_series(SAMPLE / "bearing_incoming.csv")
        self.assertEqual(names, ["bearing_1", "bearing_2", "bearing_3", "bearing_4"])
        self.assertEqual(len(series[0]), 2 * explain_knn.WINDOW)

    def test_incoming_is_disjoint_from_shot_files(self):
        def timestamps(path):
            with open(path) as handle:
                next(handle)
                return {line.split(",")[0] for line in handle if line.strip()}

        incoming = timestamps(SAMPLE / "bearing_incoming.csv")
        for shot in ("bearing_healthy.csv", "bearing_degraded.csv"):
            self.assertFalse(incoming & timestamps(SAMPLE / shot), shot)


class KnnTest(unittest.TestCase):
    def test_majority_vote(self):
        import numpy as np

        library = [(np.array([0.0, 0.0]), "healthy"), (np.array([0.1, 0.0]), "healthy"),
                   (np.array([5.0, 5.0]), "degraded")]
        label, votes = explain_knn.knn(np.array([0.05, 0.0]), library, k=3)
        self.assertEqual(label, "healthy")
        self.assertEqual(votes, {"healthy": 2, "degraded": 1})


if __name__ == "__main__":
    unittest.main()

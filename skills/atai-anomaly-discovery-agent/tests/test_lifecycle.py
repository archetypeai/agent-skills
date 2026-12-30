"""Network-free unit tests for Path 2 (ad_lifecycle/).

    python -m unittest discover -s skills/atai-anomaly-discovery-agent/tests
"""
import argparse
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "ad_lifecycle"))
import atai_api  # noqa: E402
from fake_platform import Refused, platform  # noqa: E402
import deliver  # noqa: E402
import operating_point  # noqa: E402
import optimize  # noqa: E402
import promote_and_test  # noqa: E402
import score  # noqa: E402
import serve  # noqa: E402
import cleanup  # noqa: E402
import library_embeddings  # noqa: E402


def args(**kw):
    d = dict(windows=[48], steps=[8], k=[5, 10], metrics=["l2"], pca=[16], threshold="1.215",
             features=["std", "range"])
    d.update(kw)
    return argparse.Namespace(**d)


class SearchSpace(unittest.TestCase):
    def test_pinned_and_searched(self):
        space, pinned, size = optimize.build(args())
        self.assertEqual(sorted(space["parameters"]), ["n_neighbors"])
        self.assertEqual(size, 2)
        self.assertEqual(pinned["window_size"], 48)
        self.assertEqual(pinned["threshold"], 1.215)
        self.assertEqual(pinned["feature_names"], ["std", "range"])

    def test_n_neighbors_always_searched(self):
        space, pinned, size = optimize.build(args(k=[5]))
        self.assertIn("n_neighbors", space["parameters"])       # the space can't be empty
        self.assertNotIn("n_neighbors", pinned)
        self.assertEqual(size, 1)

    def test_threshold_range_is_a_float_range(self):
        space, pinned, size = optimize.build(args(threshold="1.0:2.0", windows=[32, 48]))
        self.assertEqual(space["parameters"]["threshold"]["spec"], {"type": "float_range", "min": 1.0, "max": 2.0})
        self.assertNotIn("threshold", pinned)
        self.assertIsNone(size)                                  # a float range: random search
        self.assertEqual(space["parameters"]["window_size"]["spec"]["values"], [32, 48])

    def test_budget_runs_small_grids_in_full_and_samples_big_ones(self):
        self.assertEqual(optimize.budget(2), 2)                  # the default: every point
        self.assertEqual(optimize.budget(48), optimize.DEFAULT_TRIALS)   # a random search
        self.assertEqual(optimize.budget(48, 48), 48)            # --max-trials forces the grid
        self.assertEqual(optimize.budget(2, 20), 2)              # never more than the grid
        self.assertEqual(optimize.budget(None), optimize.DEFAULT_TRIALS)  # a float range
        self.assertEqual(optimize.budget(None, 24), 24)


class Scoring(unittest.TestCase):
    def test_sustained(self):
        self.assertIsNone(score.sustained([True, True, False, True, True], 3))
        self.assertEqual(score.sustained([False, True, True, True], 3), 3)

    def test_auroc(self):
        self.assertAlmostEqual(score.auroc(np.array([2.0, 3.0]), np.array([1.0, 1.5])), 1.0)
        self.assertAlmostEqual(score.auroc(np.array([1.0]), np.array([1.0])), 0.5)

    def test_evaluate(self):
        ms = np.arange(20) * 60_000
        rows = pd.DataFrame({"ms": np.r_[ms, ms + 10**9],
                             "anomaly_score": np.r_[np.full(10, 1.0), np.full(10, 3.0), np.full(20, 1.0)],
                             "label": ["normal"] * 10 + ["anomaly"] * 10 + ["normal"] * 20,
                             "recording": ["f"] * 20 + ["n"] * 20, "type": ["idv01"] * 20 + [""] * 20})
        r = score.evaluate(rows, 2.0, 3, 60_000)
        t = r["by_type"]["idv01"]
        self.assertEqual(t["detected"], 1)
        self.assertAlmostEqual(t["median_delay_h"], 2 * 60 / 3600)     # third window after onset
        self.assertEqual(t["window_detection"], 1.0)
        self.assertEqual(r["false_alarms"], 0)
        self.assertEqual(r["normal_windows"], 30)

    def test_calibration_note_when_delivery_normal_is_unlike_calibration(self):
        # SKAB, 2026-10-31: set for 1%, the delivery's normal windows crossed 4.94% (360 / 7,288)
        self.assertIn("4.94%", score.calibration_note({"false_alarm_rate": 360 / 7288, "false_alarms": 360}, 0.01))
        # TEP sample: 0.38% (6 / 1,591), under the target
        self.assertIsNone(score.calibration_note({"false_alarm_rate": 6 / 1591, "false_alarms": 6}, 0.01))
        # a target under 1% reads as itself, not "0%"
        self.assertIn("not the 0.5% it was set for", score.calibration_note({"false_alarm_rate": 0.02, "false_alarms": 50}, 0.005))
        # over twice the target but too few windows to say
        self.assertIsNone(score.calibration_note({"false_alarm_rate": 0.05, "false_alarms": 5}, 0.01))

    def test_sustained_resets_at_a_gap(self):
        self.assertIsNone(score.sustained([True, True, True], 3, pieces=[0, 0, 1]))
        self.assertEqual(score.sustained([True, True, True, True], 3, pieces=[0, 1, 1, 1]), 3)
        self.assertEqual(score.sustained([True, True, True], 3), 2)

    def _paired(self, invalid_at=()):
        """A delivery file of one incident, 1-minute samples, window 4, step 1, with a one-day gap
        after row 10. Onset at row 8; scores high from row 9. Batch abstains on the 3 windows
        across the gap, and on any row in `invalid_at`."""
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "out", "delivery"))
        os.makedirs(os.path.join(d, "roles", "labels"))
        ts = np.r_[np.arange(11) * 60.0, 86400.0 + np.arange(9) * 60.0]
        lab = ["normal"] * 8 + ["anomaly"] * 12
        pd.DataFrame({"timestamp": ts, "label": lab, "recording": "r", "type": "t"}).to_csv(
            os.path.join(d, "roles", "labels", "f.csv"), index=False)
        rows = []
        for end in range(3, 20):
            inv = (ts[end] - ts[end - 3] > 3 * 60) or end in invalid_at
            rows.append({"finish_timestamp": ts[end], "invalid": str(inv).lower(),
                         "anomaly_score": 3.0 if end >= 9 else 1.0})
        pd.DataFrame(rows).to_csv(os.path.join(d, "out", "delivery", "f.csv"), index=False)
        return score.pair(os.path.join(d, "roles"), os.path.join(d, "out"),
                          {"file": "delivery/f.csv", "labels": "labels/f.csv"})

    def test_pair_marks_pieces_and_operating_time(self):
        j, invalid, _ = self._paired()
        self.assertEqual(invalid, 3)                                        # the windows across the gap
        self.assertEqual(j.piece.tolist(), [0] * 8 + [1] * 6)
        self.assertEqual(j.op_ms.iloc[8] - j.op_ms.iloc[7], 4 * 60_000)    # rows 10 -> 14: the gap counts as one sample

    def test_a_run_does_not_span_a_gap_and_the_delay_skips_it(self):
        # rows 9 and 10 cross before the gap: 2 windows, not a run of 3; the run completes on row 16
        r = score.evaluate(self._paired()[0], 2.0, 3, 60_000)["by_type"]["t"]
        self.assertEqual(r["detected"], 1)
        # onset window ends on row 8; the run ends on row 16: 8 samples of operation, the gap one of them
        self.assertAlmostEqual(r["median_delay_h"], 8 * 60 / 3600)
        np.testing.assert_allclose(serve.operating_s(np.r_[np.arange(11) * 60.0, 86400.0 + np.arange(9) * 60.0])[16]
                                   - serve.operating_s(np.r_[np.arange(11) * 60.0, 86400.0 + np.arange(9) * 60.0])[8],
                                   8 * 60)                                  # the same as serve.py at step 1

    def test_an_invalid_window_inside_a_piece_does_not_split_it(self):
        # a window rejected for another reason (row 16) is dropped, as before; the run still completes
        j, _, _ = self._paired(invalid_at=(16,))
        self.assertEqual(j.piece.nunique(), 2)
        r = score.evaluate(j, 2.0, 3, 60_000)["by_type"]["t"]
        self.assertAlmostEqual(r["median_delay_h"], 9 * 60 / 3600)          # rows 14, 15, 17


class PredictionCheck(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, "labels"))
        lab = ["normal"] * 6 + ["anomaly"] * 6
        pd.DataFrame({"timestamp": [f"{i}.000" for i in range(12)], "label": lab,
                      "recording": ["r"] * 12, "type": ["idv01"] * 12}).to_csv(
            os.path.join(self.dir, "labels", "t_labels.csv"), index=False)
        self.m = {"test": [{"file": "test/t.csv", "labels": "labels/t_labels.csv"}]}
        # window 4, step 4: windows end on rows 3, 7, 11 -> normal, anomaly, anomaly
        # records as Evals writes them, listed out of order: the window's [start, end] orders them
        windows = [("normal", "normal"), ("anomaly", "anomaly"), ("anomaly", "normal")]
        self.preds = [{"example": "t.csv", "input": 0, "key": {"predicted": [4.0 * i, 4.0 * i + 3]},
                       "expected": g, "predicted": p, "correct": g == p, "outcome": "matched"}
                      for i, (g, p) in reversed(list(enumerate(windows)))]

    def ev(self, tp, fn, fp, tn):
        return {"metrics_report": {"targets": {"anomaly": {
            "class_names": ["anomaly", "normal"], "confusion_matrix": [[tp, fn], [fp, tn]],
            "aggregate": {"macro_f1": 0.5, "foreground_macro_f1": 0.5}}}}}

    def test_pairs_and_matches(self):
        per_type, abstained = promote_and_test.check(self.dir, self.m, self.ev(1, 1, 0, 1), self.preds, 4, 4)
        self.assertEqual(per_type, {"idv01": [1, 2]})
        self.assertEqual(abstained, 0)

    def test_misaligned_gold_is_caught(self):
        bad = [dict(p, expected="normal") for p in self.preds]
        with self.assertRaises(SystemExit):
            promote_and_test.check(self.dir, self.m, self.ev(1, 1, 0, 1), bad, 4, 4)

    def test_abstention_is_counted_not_scored(self):
        preds = [dict(p, predicted=None, correct=False, outcome="missed") if p["key"]["predicted"][0] == 8.0 else p
                 for p in self.preds]
        per_type, abstained = promote_and_test.check(self.dir, self.m, self.ev(1, 0, 0, 1), preds, 4, 4)
        self.assertEqual(per_type, {"idv01": [1, 1]})
        self.assertEqual(abstained, 1)

    def test_confusion_mismatch_is_caught(self):
        with self.assertRaises(SystemExit):
            promote_and_test.check(self.dir, self.m, self.ev(2, 0, 0, 1), self.preds, 4, 4)


class TestEndpoints(unittest.TestCase):
    def test_api_prefix(self):
        for endpoint in ("https://x.test", "https://x.test/", "https://x.test/v0.5",
                         "https://x.test/api", "https://x.test/api/"):
            with mock.patch.dict(os.environ, {"ATAI_API_KEY": "k", "ATAI_API_ENDPOINT": endpoint}):
                self.assertEqual(atai_api.api(), "https://x.test/api")

    def test_same_deployment(self):
        env = {"ATAI_API_KEY": "k", "ATAI_API_ENDPOINT": "https://platform.u1.archetypeai.app/api"}
        with mock.patch.dict(os.environ, env):
            self.assertTrue(atai_api.same_deployment({"endpoint": "https://api.u1.archetypeai.app"}))
            self.assertFalse(atai_api.same_deployment({"endpoint": "https://platform.stage.u1.archetypeai.app"}))
            self.assertTrue(atai_api.same_deployment({}))       # saved before endpoints were recorded

    def test_artifact_status(self):
        item = {"data": {"filename": "o.csv", "file_attributes": {"job_output": {"status": "partial"}}}}
        self.assertEqual(deliver.artifact_status(item), "partial")
        self.assertIsNone(deliver.artifact_status({"data": {"filename": "o.csv"}}))


class Serving(unittest.TestCase):
    def test_query_body(self):
        chunk = np.arange(6.0).reshape(3, 2)                                  # 3 rows, 2 channels
        ev = serve.query_body(chunk)["events"][0]
        self.assertEqual(ev["type"], "data.numeric_array")
        self.assertEqual(ev["event_data"]["contents"], [[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]])

    def test_segments(self):
        labels = pd.DataFrame({"recording": ["n"] * 10 + ["f"] * 6 + ["s"] * 3})
        self.assertEqual(serve.segments(labels, 4), [("n", 0, 7), ("f", 10, 3)])   # "s" is shorter than a window
        # at step 3 the windows start on rows 0, 3, 6, ...: "f" (rows 10-15) holds only the one at 12
        self.assertEqual(serve.segments(labels, 4, 3), [("n", 0, 3), ("f", 12, 1)])

    def test_segments_split_at_a_gap_inside_a_recording(self):
        # "n" rows 0-9 and "f" rows 10-21, f with a one-day seam after its 6th row (a gap prepare.py split at):
        # batch marks the windows across it invalid, so the replay must not send them either
        labels = pd.DataFrame({"recording": ["n"] * 10 + ["f"] * 12})
        ts = np.r_[np.arange(16.0), 86415.0 + np.arange(6.0)]
        self.assertEqual(serve.segments(labels, 4, 1, ts), [("n", 0, 7), ("f", 10, 3), ("f", 16, 3)])
        self.assertEqual(serve.segments(labels, 4, 3, ts), [("n", 0, 3), ("f", 12, 1), ("f", 18, 1)])
        self.assertEqual(serve.segments(labels, 4, 1, np.arange(22.0)), [("n", 0, 7), ("f", 10, 9)])

    def test_max_windows_caps_each_recording_not_each_piece(self):
        segs = [("r", 0, 5), ("r", 10, 5), ("q", 20, 5)]
        self.assertEqual(serve.cap(segs, 3), [("r", 0, 3), ("q", 20, 3)])            # stops in piece 1 of r
        self.assertEqual(serve.cap(segs, 7), [("r", 0, 5), ("r", 10, 2), ("q", 20, 5)])
        self.assertEqual(serve.cap(segs, None), segs)

    def test_operating_time_skips_a_gap(self):
        op = serve.operating_s(np.r_[np.arange(5.0) * 60, 86400.0 + np.arange(5.0) * 60])
        self.assertEqual(op.tolist(), [0, 60, 120, 180, 240, 300, 360, 420, 480, 540])   # the seam counts as one step

    def test_replay_of_a_recording_with_a_gap(self):
        """A mocked serving agent scores what it is sent; batch abstains across the gap. The replay
        must send only gap-free windows, so every answer matches batch and none is spliced."""
        window, step, gap_after = 4, 1, 8
        ts = np.r_[np.arange(gap_after) * 60.0, 86400.0 + np.arange(12 - gap_after) * 60.0]
        x = np.r_[np.zeros(gap_after), np.full(12 - gap_after, 10.0)]          # a level change across the gap
        lab = ["normal"] * 10 + ["anomaly"] * 2
        score = lambda w: 1.0 + float(np.ptp(w))                                # spliced windows would score 11
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "roles", "delivery"))
            os.makedirs(os.path.join(d, "roles", "labels"))
            os.makedirs(os.path.join(d, "out", "delivery"))
            pd.DataFrame({"timestamp": ts, "a": x}).to_csv(os.path.join(d, "roles", "delivery", "f.csv"), index=False)
            pd.DataFrame({"timestamp": ts, "label": lab, "recording": "r", "type": "t"}).to_csv(
                os.path.join(d, "roles", "labels", "f.csv"), index=False)
            batch = []
            for i in range(len(ts) - window + 1):
                inv = bool(np.diff(ts[i:i + window]).max() > 61)
                batch.append({"finish_timestamp": ts[i + window - 1], "predicted_label": "normal",
                              "invalid": str(inv).lower(), "anomaly_score": score(x[i:i + window])})
            pd.DataFrame(batch).to_csv(os.path.join(d, "out", "delivery", "f.csv"), index=False)
            json.dump({"contract": "ad-role-files/v1", "timestamp_column": "timestamp", "channels": ["a"],
                       "delivery": [{"file": "delivery/f.csv", "labels": "labels/f.csv"}]},
                      open(os.path.join(d, "roles", "manifest.json"), "w"))
            json.dump({"endpoint": "x", "blueprint": {"key": "bp", "id": "blp_1",
                                                      "values": {"window_size": window, "step_size": step}}},
                      open(os.path.join(d, "out", "test_state.json"), "w"))
            json.dump({"values": {"step_size": step}}, open(os.path.join(d, "out", "deliver_state.json"), "w"))
            sent = []

            def query(session, body):
                self.assertEqual(session, "ses")
                chunk = np.array(body["events"][0]["event_data"]["contents"]).T
                sent.append(chunk[:, 0].tolist())
                return {"response": {"data": [{"anomaly_score": score(chunk[:, 0]), "predicted_label": "normal",
                                               "invalid": "false"}]}}

            env = {"ATAI_API_ENDPOINT": "https://x/api", "ATAI_API_KEY": "k"}
            lifecycle = dict(create_package=lambda bp, name: {"id": "pkg"}, deploy=lambda pkg, kind: {"id": "dpl"},
                             open_session=lambda dpl: {"id": "ses"}, package_ready=lambda pid: {},
                             deployment_ready=lambda did: {}, wait_for=lambda *args, **kw: {})
            with mock.patch.dict(os.environ, env), mock.patch.object(serve, "query", query), \
                    mock.patch.multiple(serve, **lifecycle), \
                    mock.patch.object(serve, "load_dotenv"), \
                    mock.patch.object(serve, "check_auth"), mock.patch.object(serve, "same_deployment", return_value=True), \
                    mock.patch.object(serve, "end", return_value=True), mock.patch.object(serve, "log"):
                rc = serve.main(["--roles", os.path.join(d, "roles"), "--out", os.path.join(d, "out")])
            summary = json.load(open(os.path.join(d, "out", "serving", "f_wpq1.json")))
        self.assertEqual(rc, 0)
        self.assertEqual(len(sent), 5 + 1)                     # 5 windows before the gap, 1 after; 3 across it skipped
        self.assertTrue(all(np.ptp(w) == 0 for w in sent))    # no window splices the two sides
        self.assertEqual((summary["windows"], summary["same_score"]), (6, 6))
        self.assertEqual(summary["recordings"][0]["pieces"], 2)

    def test_first_alarm(self):
        self.assertEqual(serve.first_alarm(["normal", "anomaly", "anomaly", "anomaly"]), 3)
        self.assertIsNone(serve.first_alarm(["anomaly", "anomaly", "normal", "anomaly"]))


class Cleanup(unittest.TestCase):
    def test_sessions_before_deployments_before_their_package(self):
        dpls = {"pkg_s": ["dpl_s"], "pkg_d": ["dpl_d"]}
        sess = {"dpl_s": ["ses_s"], "dpl_d": ["ses_1", "ses_2"]}
        t = cleanup.targets([("serving", "pkg_s"), ("delivery", "pkg_d")], dpls.get, sess.get)
        self.assertEqual(t, [("serving", "sessions", "ses_s"), ("serving", "deployments", "dpl_s"),
                             ("serving", "packages", "pkg_s"),
                             ("delivery", "sessions", "ses_1"), ("delivery", "sessions", "ses_2"),
                             ("delivery", "deployments", "dpl_d"), ("delivery", "packages", "pkg_d")])

    def test_library_packages_are_found_and_the_embeddings_blueprint_kept(self):
        out = tempfile.mkdtemp()
        json.dump({"endpoint": "https://x", "blueprint": "bp", "embeddings_blueprint": {"id": "blp_e", "key": "bp-e"},
                   "package": "pkg_l", "deployment": "dpl_l", "runs": {"library/a.csv": "ses_a"}},
                  open(os.path.join(out, "library_state.json"), "w"))
        json.dump({"endpoint": "https://x", "package": "pkg_ls", "deployment": "dpl_ls", "session": "ses_ls"},
                  open(os.path.join(out, "library_serving_state.json"), "w"))
        # ses_dropped: a session the state forgot (it failed), still listed under the deployment
        listed = {"deployments?package_id=pkg_l": ["dpl_l"], "sessions?deployment_id=dpl_l": ["ses_a", "ses_dropped"],
                  "deployments?package_id=pkg_ls": ["dpl_ls"], "sessions?deployment_id=dpl_ls": ["ses_ls"]}
        ended = []

        def fake(method, url, body=None):
            path = url.split("/api/agents/")[1]
            if "?" in path:
                return {"data": [{"id": i} for i in listed.get(path.replace("limit=1000&", ""), [])], "has_more": False}
            return {"id": path}
        with platform(fake), \
                mock.patch.multiple(cleanup, load_dotenv=lambda: None, check_auth=lambda log: None,
                                    end=lambda kind, obj: ended.append((kind, obj)), log=lambda msg: None), \
                mock.patch("builtins.print"):
            cleanup.main(["--out", out, "--yes"])
        self.assertEqual(ended, [("sessions", "ses_a"), ("sessions", "ses_dropped"), ("deployments", "dpl_l"),
                                 ("packages", "pkg_l"), ("sessions", "ses_ls"), ("deployments", "dpl_ls"),
                                 ("packages", "pkg_ls")])
        self.assertFalse(os.path.exists(os.path.join(out, "library_serving_state.json")))
        kept = json.load(open(os.path.join(out, "library_state.json")))
        self.assertEqual((kept["embeddings_blueprint"]["id"], "package" in kept, "runs" in kept), ("blp_e", False, False))

    def test_nothing_recorded(self):
        self.assertEqual(cleanup.targets([], lambda p: [], lambda d: []), [])
        self.assertEqual(cleanup.targets([("serving", "pkg_s")], lambda p: [], lambda d: []),
                         [("serving", "packages", "pkg_s")])


class OperatingPoint(unittest.TestCase):
    """Step 2: a false-alarm budget on known-normal data becomes the threshold."""

    @staticmethod
    def windows(scores, recording="r", piece=None):
        n = len(scores)
        return pd.DataFrame({"ms": np.arange(n) * 60_000, "anomaly_score": scores, "label": "normal",
                             "recording": recording, "piece": piece if piece is not None else [0] * n})

    def test_an_alarm_is_counted_once_and_never_across_a_gap(self):
        w = self.windows([3, 3, 3, 3, 1, 3, 3, 3], piece=[0, 0, 0, 0, 0, 0, 1, 1])
        self.assertEqual(operating_point.alarms(w, 2.0, 3), 1)    # rows 0-3 ring once; 5-7 span a gap
        self.assertEqual(operating_point.alarms(w, 2.0, 2), 2)    # 0-3, then 6-7

    def test_the_scan_stops_at_the_first_threshold_over_budget(self):
        # Far enough down, the runs merge into one long alarm, which counts once: at 1.0 every
        # window but the ends is over it, 1 alarm, within a budget of 1. The walk down from the
        # top stops at 1.5 (3 alarms) and keeps 5.0, never reaching that hole.
        w = self.windows([1.0, 5, 1.5, 5, 1.5, 5, 1.0])
        self.assertEqual(operating_point.alarms(w, 1.0, 1), 1)
        self.assertEqual(operating_point.alarms(w, 1.5, 1), 3)
        week_ms = 7 * operating_point.DAY_MS / len(w)                 # the 7 windows span a week
        thr, allowed, days = operating_point.lowest_threshold(w, 1, 1, week_ms, "week")
        self.assertEqual((thr, allowed), (5.0, 1))
        self.assertAlmostEqual(days, 7)

    def test_a_budget_a_day_or_a_week(self):
        w = self.windows(np.linspace(1, 2, 140))                      # 140 windows of 6 h: 35 days
        step = 6 * 3_600_000
        self.assertEqual(operating_point.lowest_threshold(w, 1, 3, step, "week")[1], 5)
        self.assertEqual(operating_point.lowest_threshold(w, 0.5, 3, step, "day")[1], 17)
        self.assertEqual(operating_point.lowest_threshold(w, 0.1, 3, step, "week")[1], 0)   # rings none

    def test_score_uses_the_agents_threshold_and_checks_the_budget(self):
        d = tempfile.mkdtemp()
        roles, out = os.path.join(d, "roles"), os.path.join(d, "out")
        os.makedirs(os.path.join(roles, "labels"))
        os.makedirs(os.path.join(out, "delivery"))
        ts = np.arange(40) * 3600.0                                    # one-hour samples: 40 windows, 1.7 days
        pd.DataFrame({"timestamp": ts, "label": "normal", "recording": "n", "type": ""}).to_csv(
            os.path.join(roles, "labels", "d.csv"), index=False)
        scores = np.ones(40)
        scores[10:13] = 3.0                                            # one false alarm of 3 in a row
        pd.DataFrame({"finish_timestamp": ts, "invalid": "false", "anomaly_score": scores}).to_csv(
            os.path.join(out, "delivery", "d.csv"), index=False)
        json.dump({"contract": "ad-role-files/v1", "step_ms": 3_600_000, "delivery": [
            {"file": "delivery/d.csv", "labels": "labels/d.csv"},
            {"file": "delivery/calibration.csv", "labels": "labels/c.csv", "calibration": True}]},   # not delivered
            open(os.path.join(roles, "manifest.json"), "w"))
        def run(step_size):
            json.dump({"blueprint": {"values": {"threshold": 2.0, "step_size": step_size}}},
                      open(os.path.join(out, "test_state.json"), "w"))
            with mock.patch("builtins.print") as p:
                score.main(["--roles", roles, "--out", out])
            return "\n".join(" ".join(map(str, c.args)) for c in p.call_args_list)
        # days come from the window stride, step_size samples of the manifest's step_ms each
        json.dump({"blueprint": {"id": "blp_op"}, "threshold": 2.0, "sustain": 3, "budget": 1,
                   "budget_unit": "day"}, open(os.path.join(out, "operating_point_state.json"), "w"))
        self.assertIn("1 false alarm(s) in 3.3 days of normal running", run(2))
        json.dump({"blueprint": {"values": {"threshold": 2.0, "step_size": 1}}}, open(os.path.join(out, "test_state.json"), "w"))
        for budget, word in ((1, "held"), (0.25, "NOT held")):
            json.dump({"blueprint": {"id": "blp_op"}, "threshold": 2.0, "sustain": 3, "budget": budget,
                       "budget_unit": "day"}, open(os.path.join(out, "operating_point_state.json"), "w"))
            with mock.patch("builtins.print") as p:
                score.main(["--roles", roles, "--out", out])
            text = "\n".join(" ".join(map(str, c.args)) for c in p.call_args_list)
            self.assertIn("the agent's own threshold: threshold 2.000, 3 windows in a row", text)
            self.assertIn(f"1 false alarm(s) in 1.7 days of normal running = 0.60 a day, against {budget:g} a day", text)
            self.assertTrue(text.rstrip().endswith(word) or f": {word}" in text)


class Promote(unittest.TestCase):
    """Choosing the key needs the admin role outside projects: promote under the platform's unless asked."""

    def promote(self, key=None):
        calls = []

        def fake(method, url, body=None):
            calls.append((method, url, body))
            return {"id": "blp_1", "blueprint_key": body.get("blueprint_key", "ad-sample-base-otr_abc123")}
        run = {"optimization": "opt_1", "pinned": {"window_size": 64}}
        trial = {"id": "otr_abc123", "trial_values": {"values": {}}}
        with platform(fake):
            return promote_and_test.promote(run, trial, "ad-sample", key), calls

    def test_the_platforms_key_by_default(self):
        bp, calls = self.promote()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:2], ("POST", "https://x/api/agents/optimizations/opt_1/trials/otr_abc123/promote"))
        self.assertNotIn("blueprint_key", calls[0][2])
        self.assertEqual(bp["key"], "ad-sample-base-otr_abc123")

    def test_a_chosen_key_when_asked(self):
        bp, calls = self.promote("ad-mine")
        self.assertEqual(calls[0][2]["blueprint_key"], "ad-mine")
        self.assertEqual(bp["key"], "ad-mine")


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


class DeliverResume(unittest.TestCase):
    """A file whose session failed without a complete output gets a new session on the next run;
    a file longer than --max-windows-per-run goes in several sessions whose outputs join to its own."""

    def deliver(self, status, *args, empty=False):
        started, self.cancelled = [], []

        def fake(method, url, body=None):
            if method == "GET":
                return {"status": "completed" if status == "completed" else "running",
                        "error": "DeadlineExceeded: stopped after reaching the platform's maximum runtime of 2 hours."}
            if url.endswith("/cancel"):
                self.cancelled.append(url.split("/")[-2])
                return {}
            raise AssertionError(f"{method} {url}")

        def open_session(deployment, file_id):
            assert deployment == "dpl_1", deployment
            started.append(file_id)
            return {"id": f"ses_new{len(started)}"}

        def download(agent, dst, src, ts_col):     # a batch output: a window every `step` rows of src
            if status != "completed" or empty:
                return None
            ts = pd.read_csv(src)["t"].tolist()
            rows = [(ts[s + 3], ts[s], "x") for s in range(0, len(ts) - 4 + 1, 2)]
            pd.DataFrame(rows, columns=["finish_timestamp", "start_timestamp", "predicted"]).to_csv(dst, index=False)
            return dst
        with platform(fake), mock.patch.multiple(
                                 deliver, load_dotenv=lambda: None, check_auth=lambda log: None,
                                 load_manifest=lambda roles: {"delivery": [{"file": "delivery/d.csv"}], "timestamp_column": "t"},
                                 open_session=open_session,
                                 upload_file=lambda src, name: {"file_id": "fil_1"},
                                 poll=lambda session: status, download=download):
            deliver.main(["--roles", self.roles, "--out", self.out, *args])
        return started, json.load(open(os.path.join(self.out, "deliver_state.json")))["sessions"]

    def setUp(self):
        self.out, self.roles = tempfile.mkdtemp(), tempfile.mkdtemp()
        os.makedirs(os.path.join(self.roles, "delivery"))
        pd.DataFrame({"t": range(100, 120), "v": range(20)}).to_csv(os.path.join(self.roles, "delivery", "d.csv"), index=False)
        # window 4, step 2: 20 rows hold 9 windows
        for name, state in (("test_state.json", {"endpoint": "https://x", "blueprint": {"key": "bp", "id": "blp_1", "values": {"window_size": 4, "step_size": 2}}}),
                            ("deliver_state.json", {"endpoint": "https://x", "blueprint": "bp", "package": "pkg_1",
                                                    "deployment": "dpl_1", "sessions": {"delivery/d.csv": "ses_dead"}})):
            json.dump(state, open(os.path.join(self.out, name), "w"))

    def test_a_failed_session_is_replaced_on_the_next_run(self):
        started, runs = self.deliver("failed")
        self.assertEqual(started, [])                       # this run only polls the dead session
        self.assertEqual(runs, {})
        started, runs = self.deliver("timeout")             # still running when this run stopped waiting
        self.assertEqual(len(started), 1)
        self.assertEqual(runs, {"delivery/d.csv": "ses_new1"})

    def test_a_completed_or_still_running_session_is_kept(self):
        for status in ("completed", "timeout"):
            os.makedirs(os.path.join(self.out, "delivery"), exist_ok=True)
            started, runs = self.deliver(status)
            self.assertEqual((started, runs), ([], {"delivery/d.csv": "ses_dead"}))

    def test_a_completed_session_with_no_full_output_is_replaced(self):
        started, runs = self.deliver("completed", empty=True)
        self.assertEqual((started, runs), ([], {}))          # forgotten: the next run opens a new one

    def test_a_failed_package_is_rebuilt_once(self):
        calls, statuses = [], {"pkg_bad": "failed", "pkg_new": "ready"}
        state = {"package": "pkg_bad"}

        def fake(method, url, body=None):
            calls.append((method, url.split("/agents/")[-1]))
            if method == "POST" and url.rstrip("/").endswith("/packages"):
                return {"id": "pkg_new"}
            if method == "GET" and "/packages/" in url:
                return {"status": statuses[url.split("/")[-1]]}
            return {}
        with platform(fake):
            pkg = atai_api.ready_package(state, "blp_1", "d", save=lambda: None, log=lambda m: None)
        self.assertEqual((pkg["status"], state["package"]), ("ready", "pkg_new"))
        self.assertIn(("DELETE", "packages/pkg_bad"), calls)

    def test_a_bundle_state_is_refused(self):
        sf = os.path.join(self.out, "deliver_state.json")
        json.dump({"endpoint": "https://x", "blueprint": "bp", "bundle": "bnd_1"}, open(sf, "w"))
        with self.assertRaises(SystemExit):
            self.deliver("completed")

    def test_pieces(self):
        self.assertEqual(deliver.pieces(20, 4, 2, 0), [(0, 20)])
        self.assertEqual(deliver.pieces(20, 4, 2, 9), [(0, 20)])
        # 9 windows at most 4 a run: windows 0-3, 4-7, 8; each run's rows overlap the next by window - step
        self.assertEqual(deliver.pieces(20, 4, 2, 4), [(0, 10), (8, 18), (16, 20)])
        self.assertEqual(deliver.pieces(10, 4, 1, 3), [(0, 6), (3, 9), (6, 10)])

    def test_split_runs_join_to_the_whole_files_output(self):
        whole = os.path.join(self.out, "delivery", "d.csv")
        os.makedirs(os.path.dirname(whole))
        state = json.load(open(os.path.join(self.out, "deliver_state.json")))
        state["sessions"] = {}
        json.dump(state, open(os.path.join(self.out, "deliver_state.json"), "w"))
        self.deliver("completed")
        one = pd.read_csv(whole)
        os.remove(whole)
        started, runs = self.deliver("completed", "--max-windows-per-run", "4")
        self.assertEqual(len(started), 3)
        # the whole file's run (completed) is forgotten, not cancelled: this split never reads it
        self.assertEqual((sorted(runs), self.cancelled),
                         (["delivery/d.csv rows 0-10", "delivery/d.csv rows 16-20", "delivery/d.csv rows 8-18"], []))
        pd.testing.assert_frame_equal(pd.read_csv(whole), one)
        self.assertEqual(len(one), 9)

    def test_trial_run_size_scales_with_channels(self):
        self.assertEqual(deliver.trial_max_windows(8), 125_000)    # SKAB: its longest file (10,414) in one run
        self.assertEqual(deliver.trial_max_windows(33), 30_300)    # TEP: a delivery file (~20,000) in one run
        self.assertEqual(deliver.trial_max_windows(10_000), 100)

    def on_trial(self, *args, running=None, completed=False, keep_state=False):
        """deliver on the free trial: 249 windows (window 4, step 2), at most 100 a run."""
        pd.DataFrame({"t": range(1000, 1500), "v": range(500)}).to_csv(
            os.path.join(self.roles, "delivery", "d.csv"), index=False)
        sf = os.path.join(self.out, "deliver_state.json")
        state = json.load(open(sf))
        if not keep_state:
            state["sessions"] = {"delivery/d.csv": running} if running else {}
        json.dump(state, open(sf, "w"))

        def download(agent, dst, src, ts_col):     # a batch output: a window every 2 rows of src
            if not completed:
                return None
            ts = pd.read_csv(src)["t"].tolist()
            pd.DataFrame([(ts[s + 3], ts[s]) for s in range(0, len(ts) - 3, 2)],
                         columns=["finish_timestamp", "start_timestamp"]).to_csv(dst, index=False)
            return dst
        started, self.cancelled = [], []

        def fake(method, url, body=None):
            if method == "GET":
                return {"status": "running"}               # the earlier split's sessions are still going
            if url.endswith("/cancel"):
                self.cancelled.append(url.split("/")[-2])
                return {}
            raise AssertionError(f"{method} {url}")

        def open_session(deployment, file_id):
            started.append(file_id)
            return {"id": f"ses_new{len(started)}"}
        manifest = {"delivery": [{"file": "delivery/d.csv"}], "timestamp_column": "t", "channels": ["v"]}
        with platform(fake, "https://try.archetypeai.app"), mock.patch.multiple(
                                 deliver, load_dotenv=lambda: None, check_auth=lambda log: None,
                                 load_manifest=lambda roles: manifest, same_deployment=lambda s: True,
                                 open_session=open_session,
                                 upload_file=lambda src, name: {"file_id": "fil_1"},
                                 poll=lambda session: "completed" if completed else "timeout",
                                 download=download, TRIAL_CHANNEL_WINDOWS_PER_RUN=100):
            deliver.main(["--roles", self.roles, "--out", self.out, *args])
        return started, json.load(open(sf))["sessions"]

    def test_the_free_trial_splits_a_long_file_from_the_start(self):
        started, runs = self.on_trial()
        self.assertEqual(len(started), 3)
        self.assertEqual(sorted(runs), ["delivery/d.csv rows 0-202", "delivery/d.csv rows 200-402",
                                        "delivery/d.csv rows 400-500"])

    def test_a_rerun_with_another_split_does_not_reuse_its_files(self):
        # an earlier run split at 50 windows and stopped waiting; a plain rerun splits at 100
        self.on_trial("--max-windows-per-run", "50")
        started, runs = self.on_trial(completed=True, keep_state=True)
        self.assertEqual(len(started), 2)            # rows 0-202 and 200-402; 400-500 is the same run in both
        # the 50-window split's other 4 sessions are cancelled, not left holding job slots
        self.assertEqual(sorted(self.cancelled), ["ses_new1", "ses_new2", "ses_new3", "ses_new4"])
        self.assertEqual(sorted(runs), ["delivery/d.csv rows 0-202", "delivery/d.csv rows 200-402",
                                        "delivery/d.csv rows 400-500"])
        whole = pd.read_csv(os.path.join(self.out, "delivery", "d.csv"))
        self.assertEqual(len(whole), 249)
        self.assertEqual(list(whole.start_timestamp), list(range(1000, 1497, 2)))

    def test_zero_turns_the_trial_split_off(self):
        started, runs = self.on_trial("--max-windows-per-run", "0")
        self.assertEqual((len(started), list(runs)), (1, ["delivery/d.csv"]))

    def test_a_whole_file_run_already_started_is_kept(self):
        started, runs = self.on_trial(running="agt_running")
        self.assertEqual((started, runs), ([], {"delivery/d.csv": "agt_running"}))

    def test_other_deployments_are_not_split(self):
        with mock.patch.object(deliver, "deployment", lambda e: "u1.archetypeai.app"):
            started, runs = self.on_trial()
        self.assertEqual(list(runs), ["delivery/d.csv"])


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
            atai_api.download("/api/files/fil_1/content", os.path.join(d, "out.csv"))
            self.assertEqual(open(os.path.join(d, "out.csv")).read(), "a,b\n")
        self.assertEqual(len(sent), 4)
        self.assertEqual(sent[-1][1], "https://x/api/files/fil_1/content")     # against the root, not /api/api
        for _, _, headers in sent:
            self.assertEqual((headers["Authorization"], headers["X-Atai-Client"]), ("Bearer k", "agent_skills"))

    def test_a_presigned_result_url_gets_no_key(self):
        with tempfile.TemporaryDirectory() as d, platform(lambda *a: b"x") as sent:
            atai_api.download("https://bucket.test/o?sig=1", os.path.join(d, "o"))
        self.assertEqual(sent[0][2], {})

    def test_an_upload_keeps_the_name_it_is_given(self):
        names = []

        def fake(method, url, body=None):
            names.append(body.fields["file"][0])
            return {"file_id": names[-1]}
        with tempfile.NamedTemporaryFile(suffix=".csv") as f, platform(fake):
            self.assertEqual(atai_api.upload_file(f.name, "ad-x.csv")["file_id"], "ad-x.csv")
        self.assertEqual(names, ["ad-x.csv"])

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
            atai_api.agents().optimizations.create("blp_1", objective=None, primary="anomaly.macro_f1", name="n",
                                                   search_space={"parameters": {}}, max_trials=2, overrides={"values": {}},
                                                   training_examples=[{"name": "t"}], validation_examples=[{"name": "v"}])
        self.assertEqual(posted, [("https://x/api/agents/optimizations", {
            "blueprint_id": "blp_1", "primary": "anomaly.macro_f1", "name": "n", "search_space": {"parameters": {}},
            "budget": {"max_trials": 2}, "overrides": {"values": {}},
            "training_examples": [{"name": "t"}], "validation_examples": [{"name": "v"}]})])


class LibraryEmbeddings(unittest.TestCase):
    """The library's windows cut as the platform cuts them, embedded over /query, and PCA 1-2."""

    def test_windows_tile_from_row_0(self):
        self.assertEqual(len(library_embeddings.starts(600, 32, 4)), 143)     # SKAB's valve1_0 library file
        self.assertEqual(library_embeddings.starts(10, 4, 3), [0, 3, 6])
        self.assertEqual(library_embeddings.starts(3, 4, 1), [])

    def test_pca2_rows_project_the_reference(self):
        rng = np.random.default_rng(0)
        for n, dim in ((40, 100), (300, 20)):            # through the Gram matrix, and the covariance
            X = rng.normal(size=(n, dim)) * np.linspace(3, 0.1, dim)
            mean, rows, ref, explained = library_embeddings.pca2(X)
            np.testing.assert_allclose(ref, (X - mean) @ rows.T, atol=1e-9)
            np.testing.assert_allclose(ref.std(axis=0, ddof=1), [1, 1], rtol=1e-6)
            self.assertGreater(explained[0], explained[1])

    EMB = {"id": "blp_emb", "key": "bp-embeddings"}

    def serve(self, rec, *args, session_bp="blp_emb", out=None, failing_query=False, key="bp", serving=True):
        """main (--serving unless serving=False) against a fake platform; returns out, the windows
        asked, the other calls. The embeddings blueprint is already made (in library_state.json)."""
        roles, out = tempfile.mkdtemp(), out or tempfile.mkdtemp()
        os.makedirs(os.path.join(roles, "library"))
        manifest = {"timestamp_column": "timestamp", "channels": ["a", "b"], "library": []}
        for name, rows in (("l1", 20), ("l2", 11)):
            pd.DataFrame({"timestamp": np.arange(rows) * 1.0, "a": np.arange(rows), "b": -np.arange(rows)}).to_csv(
                os.path.join(roles, "library", f"{name}.csv"), index=False)
            manifest["library"].append({"file": f"library/{name}.csv", "rows": rows})
        json.dump({"endpoint": "https://x", "blueprint": {"key": key, "id": "blp_" + key, "values": {
            "window_size": 4, "step_size": 2, "threshold": 1.5, "n_neighbors": 5}}},
            open(os.path.join(out, "test_state.json"), "w"))
        lib = os.path.join(out, "library_state.json")
        if not os.path.exists(lib):
            json.dump({"endpoint": "https://x", "embeddings_blueprint": self.EMB}, open(lib, "w"))
        asked, calls = [], []

        def fake(method, url, body=None):
            if url.endswith("/query"):
                if failing_query:
                    raise Refused(500, "agent_failed")
                asked.append(body["events"][0]["event_data"]["contents"])
                return {"response": {"data": [rec(body["events"][0]["event_data"]["contents"][0][0])]}}
            path = url.split("/api/agents")[1]
            calls.append((method, path))
            if method == "POST" and path in ("/packages", "/deployments", "/sessions"):
                return {"id": {"/packages": "pkg_s", "/deployments": "dpl_s", "/sessions": "ses_s"}[path]}
            if method == "GET" and path.startswith("/packages/"):
                return {"id": path.split("/")[-1], "status": "ready",
                        "blueprints": [{"blueprint_id": session_bp, "resolved_models": {}}]}
            if method == "GET" and path.startswith("/deployments/"):
                return {"id": path.split("/")[-1], "status": "ready", "package_id": "pkg_app"}
            if method == "GET" and path.startswith("/sessions/"):
                return {"id": path.split("/")[-1], "status": "running", "deployment_id": "dpl_app"}
            return {}
        with platform(fake), \
                mock.patch.multiple(library_embeddings, load_dotenv=lambda: None, check_auth=lambda log: None,
                                    load_manifest=lambda roles: manifest):
            library_embeddings.main(["--roles", roles, "--out", out, *(["--serving"] if serving else []), *args])
        return out, asked, calls

    def test_serving_route_writes_the_batch_shape_and_the_view(self):
        out, asked, _ = self.serve(self.rec, "--session", "ses_app")
        self.assertEqual(len(asked), 9 + 4)                        # (20-4)//2+1 and (11-4)//2+1 windows
        self.assertIn([[2, 3, 4, 5], [-2, -3, -4, -5]], asked)      # a list per channel, the window at row 2 (queries run 4 at a time)
        one = pd.read_csv(os.path.join(out, "library_embeddings", "l1.csv"))
        self.assertEqual(list(one.start_timestamp), [0, 2, 4, 6, 8, 10, 12, 14, 16])
        self.assertEqual(list(one.finish_timestamp)[:2], [3, 5])
        summary = json.load(open(os.path.join(out, "library_embeddings.json")))
        self.assertEqual((summary["route"], summary["windows"], summary["dim"]), ("serving", 13, 6))
        view = json.load(open(os.path.join(out, "library-view.json")))
        self.assertEqual(view["layout"]["ref"]["shape"], [13, 2])

    @staticmethod
    def rec(first):
        return {"anomaly_score": 1.0 + first / 100, "invalid": False,
                "embedding_a": [first, 1.0, 0.0], "embedding_b": [0.0, first * 2, 1.0]}

    def test_its_own_session_deployment_and_package_are_deleted_however_the_run_ends(self):
        out, _, calls = self.serve(self.rec)
        self.assertIn(("POST", "/packages"), calls)
        self.assertEqual([c[1] for c in calls if c[0] == "DELETE"], ["/sessions/ses_s", "/deployments/dpl_s", "/packages/pkg_s"])
        self.assertFalse(os.path.exists(os.path.join(out, "library_serving_state.json")))
        out2 = tempfile.mkdtemp()                         # a query fails: they are deleted all the same
        with self.assertRaises(atai_api.ApiError):
            self.serve(self.rec, out=out2, failing_query=True)
        self.assertFalse(os.path.exists(os.path.join(out2, "library_serving_state.json")))

    def test_a_left_serving_session_or_another_blueprint_stops_it(self):
        out = tempfile.mkdtemp()
        json.dump({"package": "pkg_old", "deployment": "dpl_old", "session": "ses_old"},
                  open(os.path.join(out, "library_serving_state.json"), "w"))
        with self.assertRaises(SystemExit) as e:
            self.serve(self.rec, out=out)
        self.assertIn("cleanup.py", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            self.serve(self.rec, "--session", "ses_other", session_bp="blp_another")
        self.assertIn("not the embeddings blueprint", str(e.exception))
        out = tempfile.mkdtemp()
        json.dump({"endpoint": "https://x", "blueprint": "old-bp", "package": "pkg_l"},
                  open(os.path.join(out, "library_state.json"), "w"))
        with self.assertRaises(SystemExit) as e:
            self.serve(self.rec, "--session", "ses_app", out=out)
        self.assertIn("old-bp", str(e.exception))

    def test_a_session_without_embeddings_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            self.serve(lambda first: {"anomaly_score": 1.0}, "--session", "ses_app")
        self.assertIn("output_embeddings", str(e.exception))

    def test_after_cleanup_another_blueprint_still_stops_it(self):
        out, _, _ = self.serve(self.rec, "--session", "ses_app")
        os.remove(os.path.join(out, "library_state.json"))    # moved aside; the outputs stay
        with self.assertRaises(SystemExit) as e:
            self.serve(self.rec, "--session", "ses_app", out=out, key="new-bp")
        self.assertIn("library_embeddings.json", str(e.exception))

    def test_a_rerun_with_nothing_to_embed_starts_nothing_and_keeps_the_route(self):
        out, _, _ = self.serve(self.rec, "--session", "ses_app")
        for serving in (True, False):                       # --serving without --session, then batch
            _, asked, calls = self.serve(self.rec, out=out, serving=serving)
            self.assertEqual((asked, calls), ([], []))
            self.assertEqual(json.load(open(os.path.join(out, "library_embeddings.json")))["route"], "serving")


if __name__ == "__main__":
    unittest.main()


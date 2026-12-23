"""Synthetic tests for the State Discovery data-prep scripts, plus a run on the shipped sample.

    pytest skills/atai-state-discovery-agent-data-prep/tests/ -v
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
sys.path.insert(0, REF)
import preflight  # noqa: E402
import preflight_raw  # noqa: E402
import prepare  # noqa: E402
import sd_prep  # noqa: E402

SAMPLE = [os.path.join(REF, "sample_data", f"excavator_session_{k}.csv.gz") for k in (1, 2)]
SAMPLE_ARGS = ["--input", *SAMPLE, "--timestamp-col", "epoc", "--step-s", "0.02", "--channels",
               "acc_x_axis,acc_y_axis,acc_z_axis,gyr_x_axis,gyr_y_axis,gyr_z_axis"]


def raw(path, n=6400, start=1_700_000_000, jitter=0.0, gap_at=None, frozen=None, shift=0.0, unit=1, **extra):
    """n rows at 10 Hz: two channels, a switch, and whatever is asked for."""
    rng = np.random.default_rng(n)
    t = start + np.arange(n) / 10 + rng.uniform(-jitter, jitter, n)
    if gap_at:
        t[gap_at:] += 60
    x = rng.normal(0, 1, (n, 2)) + [shift, 0]
    if frozen:
        x[slice(*frozen)] = 0
    d = pd.DataFrame({"timestamp": t * unit, "a": x[:, 0], "b": x[:, 1], "switch": np.arange(n) // 50 % 2, **extra})
    d.to_csv(path, index=False)
    return str(path)


def prep(tmp_path, *files, extra=()):
    out = tmp_path / "prepared"
    assert prepare.main(["--input", *files, "--step-s", "0.1", "--out", str(out), *extra]) == 0
    return out


@pytest.mark.parametrize("unit", [1, 1e3, 1e6])
def test_epoch_units_are_told_apart(tmp_path, unit):
    df = sd_prep.read_raw(raw(tmp_path / "r.csv", n=50, unit=unit), "timestamp")
    assert df["_t"].iloc[0] == pytest.approx(1_700_000_000, abs=1e-3)


def test_text_timestamps(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("timestamp,a\n2023-11-14 22:13:20.5,1\n2023-11-14 22:13:21.5,2\n")
    assert list(sd_prep.read_raw(p, "timestamp")["_t"] - 1_700_000_000) == [0.5, 1.5]


def test_default_channels_leave_out_switches_and_labels(tmp_path):
    df = sd_prep.read_raw(raw(tmp_path / "r.csv", n=500, state=np.arange(500) % 7), "timestamp")
    assert sd_prep.pick_channels(df, "timestamp", None) == (["a", "b"], ["switch", "state"])
    with pytest.raises(SystemExit):
        sd_prep.pick_channels(df, "timestamp", "nope")


def test_grid_is_exact_fills_short_holes_and_keeps_gaps(tmp_path):
    df = sd_prep.read_raw(raw(tmp_path / "r.csv", n=1000, jitter=0.02, gap_at=500), "timestamp")
    df = df.drop(index=[100, 101]).reset_index(drop=True)                      # a two-sample hole
    g = sd_prep.grid(df, ["a", "b"], 0.1, max_fill=5)
    dt = np.diff(g.timestamp)
    assert (dt > 0.15).sum() == 1 and dt.max() == pytest.approx(60, abs=0.2)
    assert np.allclose(dt[dt < 0.15], 0.1, atol=1e-5)
    assert (g.a.iloc[100:102] == g.a.iloc[99]).all()                           # the last value, not a line across


def test_a_missing_value_becomes_a_hole(tmp_path):
    df = sd_prep.read_raw(raw(tmp_path / "r.csv", n=100), "timestamp")
    df.loc[10:40, "a"] = np.nan
    g = sd_prep.grid(df, ["a", "b"], 0.1, max_fill=5)
    assert g.notna().all().all() and len(g) == 69


def test_window_rule_is_sds():
    t = np.arange(640) * 0.02
    assert sd_prep.window_ok(t, 64).all()
    edge = np.cumsum(np.tile([0.019, 0.02, 0.021, 0.02], 160))                 # exactly 5%: accepted
    assert sd_prep.window_ok(edge, 64).all()
    over = np.cumsum(np.tile([0.018, 0.02, 0.022, 0.02], 160))                 # 10%: not
    assert not sd_prep.window_ok(over, 64).any()


def test_each_recording_keeps_its_own_file_and_labels_stay_apart(tmp_path):
    lab = np.where(np.arange(6400) < 3000, "idle", "run")
    a, b = raw(tmp_path / "a.csv", mode=lab), raw(tmp_path / "b.csv", start=1_700_100_000, mode=lab)
    out = prep(tmp_path, a, b, extra=["--label-col", "mode"])
    for name in "ab":
        assert list(pd.read_csv(out / f"{name}.csv").columns) == ["timestamp", "a", "b"]
        held = pd.read_csv(out / "labels" / f"{name}.csv")
        assert list(held.label) == ["idle", "run"] and held.timestamp.diff().iloc[1] == pytest.approx(300, abs=0.2)
    assert preflight.main(["--prepared", str(out), "--window", "32"]) == 0


def test_different_channels_are_refused(tmp_path):
    a, b = raw(tmp_path / "a.csv"), raw(tmp_path / "b.csv", c=np.arange(6400.0))
    with pytest.raises(SystemExit, match="channels"):
        prepare.main(["--input", a, b, "--step-s", "0.1", "--out", str(tmp_path / "p")])


def test_frozen_stretches_are_kept_unless_asked(tmp_path):
    p = raw(tmp_path / "r.csv", frozen=(1000, 3000))                           # 200 s
    rows = json.loads((prep(tmp_path, p) / "prepare_report.json").read_text())["files"][0]
    assert rows["frozen_rows_cut"] == 0 and rows["rows"] == 6400
    rows = json.loads((prep(tmp_path, p, extra=["--cut-frozen-min", "2"]) / "prepare_report.json").read_text())["files"][0]
    assert 1990 <= rows["frozen_rows_cut"] <= 2000


def test_preflight_fails_what_would_fail_or_confuse_a_run(tmp_path, capsys):
    out = prep(tmp_path, raw(tmp_path / "a.csv"), raw(tmp_path / "b.csv"))     # the same clock
    assert preflight.main(["--prepared", str(out), "--window", "32"]) == 1
    assert "same window times" in capsys.readouterr().out
    (tmp_path / "one").mkdir()
    one = prep(tmp_path / "one", raw(tmp_path / "c.csv", n=300))
    assert preflight.main(["--prepared", str(one), "--window", "32"]) == 1      # 9 windows: too few to fit
    assert preflight.main(["--prepared", str(one), "--window", "2000"]) == 1    # over Omega's 1,024


def test_preflight_raw_warns_on_a_moved_sensor_and_fails_a_wrong_step(tmp_path, capsys):
    a, b = raw(tmp_path / "a.csv"), raw(tmp_path / "b.csv", start=1_700_100_000, shift=50)
    assert preflight_raw.main(["--input", a, b, "--step-s", "0.1"]) == 0
    assert "a: the median moves between recordings" in capsys.readouterr().out
    assert preflight_raw.main(["--input", a, "--step-s", "1"]) == 1


def test_shipped_sample_end_to_end(tmp_path):
    out = tmp_path / "prepared"
    assert preflight_raw.main(SAMPLE_ARGS) == 0
    assert prepare.main([*SAMPLE_ARGS, "--label-col", "activity", "--out", str(out)]) == 0
    assert [f["rows"] for f in json.loads((out / "prepare_report.json").read_text())["files"]] == [38_157, 38_172]
    assert preflight.main(["--prepared", str(out), "--window", "256"]) == 0

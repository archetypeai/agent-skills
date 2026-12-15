"""Network-free tests for the OmegaRF data-prep references.

Run: pytest skills/atai-newton-omegarf-data-prep/tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REF = Path(__file__).resolve().parent.parent / "references"
sys.path.insert(0, str(REF))

import rf_prep  # noqa: E402
import preflight  # noqa: E402
import demo_prep  # noqa: E402

FS = 56e6
rng = np.random.default_rng(1)


def noise(n, sigma=1e-3):
    return (sigma * (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)).astype(np.complex64)


def tone(n, f, amp=0.1):
    return (amp * np.exp(2j * np.pi * f * np.arange(n) / FS)).astype(np.complex64)


def burst(f, n=20000, pre=5000):
    return np.r_[noise(pre), tone(n, f) + noise(n), noise(pre)].astype(np.complex64)


def peak_hz(x, fs):
    return np.fft.fftshift(np.fft.fftfreq(len(x), 1 / fs))[np.argmax(np.abs(np.fft.fftshift(np.fft.fft(x))))]


def test_sigmf_round_trip(tmp_path):
    x = noise(1000)
    rf_prep.write_sigmf(str(tmp_path / "a"), x, FS, 2.44e9, {"x:y": 1}, [{"core:sample_start": 0}])
    back, meta = rf_prep.read_sigmf(str(tmp_path / "a"))
    assert np.array_equal(back, x)
    assert meta["global"]["core:datatype"] == "cf32_le" and meta["captures"][0]["core:frequency"] == 2.44e9


def test_decode_ci16_and_sniff():
    iq = (rng.normal(size=4000) * 3000).astype("<i2")
    x = rf_prep.decode(iq.tobytes(), "ci16_le")
    assert x.dtype == np.complex64 and len(x) == 2000 and x[0] == iq[0] + 1j * iq[1]
    assert rf_prep.sniff_iq(iq.tobytes()) == "ci16_le"
    assert rf_prep.sniff_iq(np.ascontiguousarray(noise(5000), "<c8").tobytes()) == "cf32_le"


def test_find_centre_rounds_to_grid_and_keeps_power():
    x = burst(17.31e6)
    sig, n = x[5000:-5000], x[:4488]
    assert rf_prep.find_centre(sig, FS, n) == 17e6
    assert rf_prep.power_kept(sig, FS, n, 0.0, 28e6) < 0.05            # outside the middle 28 MHz
    assert rf_prep.power_kept(sig, FS, n, 17e6, 28e6) > 0.95


def test_shift_crop_rate_and_position():
    x = tone(8192, 17.31e6)
    y = rf_prep.shift_crop(x, FS, 17e6, 4096)                            # 4,096 samples at 28 MS/s
    assert len(y) == 4096 and y.dtype == np.complex64
    assert abs(peak_hz(y, 28e6) - 0.31e6) < 28e6 / 4096 * 1.5           # the 310 kHz offset survives
    assert np.mean(np.abs(y) ** 2) == pytest.approx(np.mean(np.abs(x) ** 2), rel=0.05)


def test_band_snr_sees_a_narrow_signal():
    x = burst(3e6)
    assert rf_prep.band_snr_db(x[5000:-5000], x[:4488], FS) > 30


def test_onset_near_truth_and_none_without_signal():
    x = burst(-8e6)
    t = rf_prep.onset(x, FS, x[:4488])
    assert t is not None and 0 <= t - 5000 <= 300
    quiet = noise(30000)
    assert rf_prep.onset(quiet, FS, quiet[:4488], k=50) is None


def test_spectrogram_and_spectrum_shapes():
    real = rng.normal(size=(2, 400_000)).astype(np.float32)
    s, dt, df = rf_prep.spectrogram_db(real, 40e6, frames=32, nfft=256)
    assert s.shape == (2, 32, 128) and dt == pytest.approx(48 * 256 / 40e6) and df == pytest.approx(40e6 / 256)
    c, _, _ = rf_prep.spectrogram_db(noise(32 * 256 * 2), FS, 32, 256)
    assert c.shape == (32, 256)
    sp, bw = rf_prep.spectrum_db(noise(4096), FS, 1024)
    assert sp.shape == (1024,) and bw == FS / 1024


def test_int16_round_trip():
    x = tone(4096, 1e6) + noise(4096)
    iq, scale = rf_prep.to_int16(x)
    assert iq.dtype == np.int16 and iq.shape == (4096, 2)
    assert np.allclose(rf_prep.from_int16(iq, scale), x, atol=float(scale))
    assert rf_prep.quantisation_db(x, scale) < -50


def test_dedupe_roles_blocks():
    a, b = noise(10), noise(10)
    keep, dup = rf_prep.dedupe([a, b, a.copy(), b])
    assert keep == [0, 1] and dup == 2
    group = np.array(["c1"] * 5 + ["c2"] * 5)
    order = np.array([4, 3, 2, 1, 0, 0, 1, 2, 3, 4])
    role = rf_prep.last_n_per_group(group, order, 2)
    assert list(role[:5]) == ["test", "test", "library", "library", "library"]
    assert list(role[5:]) == ["library"] * 3 + ["test"] * 2
    assert list(rf_prep.blocks(np.arange(21), 7)) == [0] * 7 + [1] * 7 + [2] * 7
    assert list(rf_prep.evenly(100, 4)) == [0, 33, 66, 99]


def test_check_events_flags_cap_batch_and_scale():
    lines = []
    r = preflight.Report("t", out=lines.append)
    ev = [preflight.iq_event(noise(8193), 28e6, 2.44e9)]
    preflight.check_events(r, ev, batch=40, fs=56e6)
    text = "\n".join(lines)
    assert "FAIL  values per event" in text and "FAIL  events per request" in text
    assert "FAIL  TIME axis" in text and "WARN  request time" in text
    assert r.finish() == 1


def test_demo_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert demo_prep.main() == 0
    out = capsys.readouterr().out
    assert "dropped 1 repeated" in out and "11 PASS, 0 WARN, 0 FAIL" in out
    d = np.load(tmp_path / "out/demo/prepared.npz")
    assert d["iq"].shape == (48, 4096, 2) and float(d["fs_hz"]) == 28e6
    assert (d["role"] == "test").sum() == 16

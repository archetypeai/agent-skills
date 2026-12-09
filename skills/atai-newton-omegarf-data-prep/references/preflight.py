#!/usr/bin/env python3
"""Read-only checks before OmegaRF: on the raw bursts, and on the events you are about to send.

    python preflight.py prepared.npz            # --batch 16: the prepared-events checks below

FAIL means the API would refuse it or the result would be meaningless (exit status 1); WARN is
a property of the data worth knowing; INFO is context. No API key, no network.

  check_raw(r, bursts, capture, fs, noise_len, keep_hz)   finite, clipping, duplicates, lengths,
                                                          band SNR, power kept with/without centring
  check_prepared(r, d)                                    roles per capture, 16-bit storage, repeats,
                                                          how much level alone separates captures
  check_events(r, events, batch, fs)                      OmegaRF's rules: token cap, bytes, finite,
                                                          axes, TIME scale, labels, request size

A prepared file is an .npz with `iq` (int16 [n, samples, 2]), `scale` [n], `fs_hz`, `center_hz`
[n], `capture` [n] and `role` [n] ('library' / 'test'), as rf_prep.to_int16 and demo_prep.py
write it.
"""
from __future__ import annotations

import argparse
import base64
import collections
import json
import sys

import numpy as np

import rf_prep

MODEL = "newton-omegarf:1.0-large"
MAX_VALUES, MAX_EVENTS, MAX_BODY, SAFE_BATCH = 8192, 32, 2 * 1024 * 1024, 16
DTYPE_BYTES = {"rf32_le": 4, "rf64_le": 8, "ri16_le": 2, "ri8": 1, "cf32_le": 8, "cf64_le": 16, "ci16_le": 4, "ci8": 2}
SECONDS_PER_EVENT = 0.8           # 4,096 complex samples, 16 a request, staging, December 2026


class Report:
    def __init__(self, title: str, out=print):
        self.levels, self.out = [], out
        out(f"== {title}")

    def add(self, level: str, check: str, detail: str) -> None:
        self.levels.append(level)
        self.out(f"  {level:<4}  {check:<34} {detail}")

    def check(self, ok: bool, check: str, good: str, bad: str, level: str = "FAIL") -> None:
        self.add("PASS" if ok else level, check, good if ok else bad)

    def finish(self) -> int:
        counts = {k: self.levels.count(k) for k in ("PASS", "WARN", "FAIL", "INFO")}
        self.out("  " + ", ".join(f"{v} {k}" for k, v in counts.items()))
        return 1 if counts["FAIL"] else 0


def check_raw(r: Report, bursts: list[np.ndarray], capture: list[str], fs: float, noise_len: int,
              keep_hz: float, full_scale: float = 1.0, need: int | None = None) -> None:
    """Checks on raw complex bursts, each with `noise_len` samples of noise before the signal."""
    r.check(all(np.isfinite(x).all() for x in bursts), "finite samples", f"every sample of {len(bursts)} bursts",
            f"{sum(not np.isfinite(x).all() for x in bursts)} bursts with NaN or inf")
    peak = max(float(np.abs(np.r_[x.real, x.imag]).max()) for x in bursts)
    r.check(peak < 0.99 * full_scale, "no clipping", f"largest |I| or |Q| {peak:.3g} of {full_scale:g}",
            f"largest |I| or |Q| {peak:.3g}: at full scale, bursts may be clipped", level="WARN")
    keep, dup = rf_prep.dedupe(bursts)
    r.check(not dup, "no duplicate bursts", f"{len(bursts)} bursts, all different",
            f"{dup} repeats: drop them before assigning roles (rf_prep.dedupe)")
    if need:
        short = [c for x, c in zip(bursts, capture) if len(x) < need]
        r.check(not short, "long enough for the window", f"every burst >= {need:,} samples",
                f"{len(short)} shorter than {need:,} (in {sorted(set(short))[:4]})", level="WARN")
    snr, raw_share, centred = [], [], []
    for x in bursts:
        noise, sig = x[:noise_len], x[noise_len:]
        snr.append(rf_prep.band_snr_db(sig, noise, fs))
        raw_share.append(rf_prep.power_kept(sig, fs, noise, 0.0, keep_hz))
        centred.append(rf_prep.power_kept(sig, fs, noise, rf_prep.find_centre(sig, fs, noise), keep_hz))
    snr, raw_share, centred = map(np.array, (snr, raw_share, centred))
    weak = collections.Counter(c for s, c in zip(snr, capture) if s < 10)
    r.check(not weak, "bursts above their noise", f"strongest 1 MHz band >= 10 dB over noise: min {snr.min():.1f}, "
            f"median {np.median(snr):.1f} dB", f"{int((snr < 10).sum())} under 10 dB, most in "
            + ", ".join(f"{c} ({n})" for c, n in weak.most_common(3)), level="WARN")
    r.add("INFO", "power inside the event, uncentred", f"median {np.median(raw_share):.0%} of a burst's power within "
          f"{keep_hz / 1e6:g} MHz of the recording's centre")
    r.check(np.median(centred) > 0.8 and (centred < 0.5).mean() < 0.02, "power inside the event, centred",
            f"median {np.median(centred):.0%} after find_centre; {int((centred < 0.5).sum())} under half",
            f"median {np.median(centred):.0%}: events would hold mostly noise", level="WARN")


def check_prepared(r: Report, d: dict) -> None:
    cap, role = np.asarray(d["capture"]), np.asarray(d["role"])
    per = collections.Counter(zip(cap, role))
    caps = sorted(set(cap))
    lib, tst = {per[(c, "library")] for c in caps}, {per[(c, "test")] for c in caps}
    r.check(0 not in lib | tst, "every capture in library and test",
            f"{len(caps)} captures; library {sorted(lib)}, test {sorted(tst)} each",
            f"{sum(per[(c, 'library')] == 0 or per[(c, 'test')] == 0 for c in caps)} captures missing a role")
    x = rf_prep.from_int16(d["iq"], d["scale"])
    q = rf_prep.quantisation_db(x, d["scale"])
    r.check(q < -50, "16-bit storage", f"rounding noise {-q:.0f} dB below the signal", f"only {-q:.0f} dB below")
    _, dup = rf_prep.dedupe(list(d["iq"]))
    r.check(not dup, "no repeated events", f"{len(cap)} events, all different", f"{dup} repeats")
    lv = np.array([rf_prep.level(v) for v in x])
    means = {c: lv[cap == c].mean() for c in caps}
    within = np.mean([lv[cap == c].std() for c in caps]) + 1e-12
    between = np.std(list(means.values()))
    r.add("INFO", "level per capture", f"between-capture spread {between / within:.1f}x the within-capture spread: "
          + ("loudness alone separates captures, so report a level-only reference" if between > within else
             "loudness says little on its own"))


def check_events(r: Report, events: list[dict], batch: int = SAFE_BATCH, fs: float | None = None) -> None:
    sizes = {int(np.prod(e["shape"])) for e in events}
    r.check(max(sizes) <= MAX_VALUES, "values per event <= token cap", f"{max(sizes):,} of {MAX_VALUES:,}",
            f"{max(sizes):,} > {MAX_VALUES:,}: refused (400) unless truncate: true")
    bad_bytes = nonfinite = bad_axes = 0
    for e in events:
        raw = base64.b64decode(e["data"])
        if len(raw) != int(np.prod(e["shape"])) * DTYPE_BYTES.get(e["dtype"], -1):
            bad_bytes += 1
        elif e["dtype"].startswith(("cf", "rf")) and not np.isfinite(
                np.frombuffer(raw, "<f4" if "32" in e["dtype"] else "<f8")).all():
            nonfinite += 1
        bad_axes += len(e["axes"]) != len(e["shape"])
    r.check(not bad_bytes, "bytes match shape x dtype", "every event", f"{bad_bytes} events (or an unknown dtype)")
    r.check(not nonfinite, "finite values", "every value of every event", f"{nonfinite} events with NaN or inf")
    r.check(not bad_axes, "one axis per dimension", "every event", f"{bad_axes} events")
    if fs:
        times = [a for e in events for a in e["axes"] if a.get("kind") == "TIME"]
        ok = times and all(a.get("unit") == "s" and abs(a["scale"] * fs - 1) < 1e-6 for a in times)
        r.check(bool(ok), "TIME axis = 1 / sample rate", f"{1e9 / fs:.2f} ns a sample in every event",
                f"TIME scale doesn't match {fs / 1e6:g} MS/s: accepted, but the model reads the wrong time scale")
    lab = [e.get("labels", {}) for e in events]
    r.check(all(l.get("fc_hz", 0) > 0 and l.get("bw_hz", 0) > 0 for l in lab), "centre frequency, bandwidth",
            "centre frequencies (MHz): " + ", ".join(f"{f / 1e6:g}" for f in sorted({l.get('fc_hz', 0) for l in lab})[:6]),
            "fc_hz or bw_hz missing or zero in some events", level="WARN")
    batches = [events[i:i + batch] for i in range(0, len(events), batch)]
    body = max(len(json.dumps({"model": MODEL, "events": b, "readout": "mean"})) for b in batches)
    r.check(batch <= MAX_EVENTS, "events per request", f"{batch} of {MAX_EVENTS}", f"{batch} > {MAX_EVENTS}: refused (400)")
    r.check(body < MAX_BODY, "request body < 2 MiB", f"largest {body / 1e6:.2f} MB", f"largest {body / 1e6:.2f} MB: 413")
    if batch > SAFE_BATCH:
        r.add("WARN", "request time", f"{batch} events a request has timed out on staging (504); {SAFE_BATCH} has not")
    r.add("INFO", "embedding time", f"{len(batches)} requests, about {len(events) * SECONDS_PER_EVENT / 60:.0f} min "
          f"at {SECONDS_PER_EVENT} s an event (4,096 complex samples; other sizes differ)")


def iq_event(x: np.ndarray, fs: float, fc: float) -> dict:
    x = np.ascontiguousarray(x, "<c8")
    return {"type": "array", "data": base64.b64encode(x.tobytes()).decode(), "dtype": "cf32_le", "shape": [len(x)],
            "axes": [{"kind": "TIME", "unit": "s", "scale": 1.0 / fs}], "labels": {"fc_hz": float(fc), "bw_hz": float(fs)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prepared")
    ap.add_argument("--batch", type=int, default=SAFE_BATCH)
    a = ap.parse_args(argv)
    d = dict(np.load(a.prepared))
    fs = float(d["fs_hz"])
    r = Report(f"prepared events: {a.prepared} (--batch {a.batch})")
    check_prepared(r, d)
    x = rf_prep.from_int16(d["iq"], d["scale"])
    check_events(r, [iq_event(v, fs, fc) for v, fc in zip(x, d["center_hz"])], a.batch, fs)
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())

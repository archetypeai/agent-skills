#!/usr/bin/env python3
"""Raw bursts -> OmegaRF events, end to end, on a synthetic corpus. No download, no API key.

    python demo_prep.py                # writes out/demo/raw/ (SigMF) and out/demo/prepared.npz

The corpus imitates WIDEFT: 56 MS/s recordings, each burst framed by 5,000 samples of noise.
Four devices, 12 bursts each:
  - two Bluetooth-like units of one model, 1 MHz wide, hopping to a new channel every burst;
  - two WiFi-like devices, 18 MHz wide, on a fixed channel.
One burst is stored twice, as real corpora do.

Steps (each one a function in rf_prep.py):
  1. write SigMF and read it back;
  2. check the raw bursts (preflight.check_raw);
  3. drop repeats;
  4. find each switch-on (narrowband onset) and centre each burst's power to the nearest MHz;
  5. cut 8,192 samples from 512 before the switch-on, crop the middle 28 MHz -> 4,096 at 28 MS/s;
  6. store as int16 + scale, with a role per burst: each capture's last 4 are the test;
  7. check the prepared events against OmegaRF's rules (preflight.main).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import preflight
import rf_prep

FS, PREFIX, LEAD, N_RAW, N_EVENT = 56e6, 5000, 512, 8192, 4096
FC = 2.44e9
OUT = "out/demo"


def burst(rng, kind: str, cfo: float, ramp: float, amp: float, channel: float) -> np.ndarray:
    """Noise, a switch-on with a device-specific ramp, 20,000 samples of signal, noise."""
    n = 20000
    t = np.arange(n) / FS
    if kind == "bt":                                   # GFSK-like: +-250 kHz at 1 Mbit/s
        bits = np.repeat(rng.integers(0, 2, n // 56 + 1) * 2 - 1, 56)[:n]
        phase = 2 * np.pi * np.cumsum(250e3 * np.convolve(bits, np.ones(20) / 20, "same")) / FS
        sig = np.exp(1j * (phase + 2 * np.pi * (channel + cfo) * t))
    else:                                              # WiFi-like: 18 MHz of shaped noise
        spec = np.fft.fft(rng.normal(size=n) + 1j * rng.normal(size=n))
        f = np.fft.fftfreq(n, 1 / FS)
        sig = np.fft.ifft(spec * (np.abs(f) < 9e6)) * np.exp(2j * np.pi * (channel + cfo) * t)
        sig /= np.sqrt(np.mean(np.abs(sig) ** 2))
    sig *= amp * (1 - np.exp(-t / ramp)) * (1 + 0.3 * np.exp(-t / (3 * ramp)) * np.cos(2 * np.pi * 2e6 * t))
    noise = lambda k: 1e-3 * (rng.normal(size=k) + 1j * rng.normal(size=k)) / np.sqrt(2)
    return np.r_[noise(PREFIX), sig + noise(n), noise(PREFIX)].astype(np.complex64)


DEVICES = {  # capture: kind, model, carrier offset, switch-on ramp, amplitude, channel (None = hops)
    "d01": ("bt", "BT model A", 31e3, 0.4e-6, 0.05, None),
    "d02": ("bt", "BT model A", -18e3, 0.9e-6, 0.05, None),
    "d03": ("wifi", "WiFi model B", 12e3, 0.3e-6, 0.04, -12e6),
    "d04": ("wifi", "WiFi model C", -40e3, 1.5e-6, 0.06, 13e6),
}


def make_corpus(rng) -> None:
    for cap, (kind, model, cfo, ramp, amp, channel) in DEVICES.items():
        bursts = [burst(rng, kind, cfo, ramp, amp, channel if channel is not None else rng.integers(-26, 27) * 1e6)
                  for _ in range(12)]
        if cap == "d01":
            bursts.insert(5, bursts[4].copy())          # a repeated file
        starts = np.cumsum([0] + [len(b) for b in bursts[:-1]])
        rf_prep.write_sigmf(f"{OUT}/raw/{cap}", np.concatenate(bursts), FS, FC,
                            {"demo:model": model, "demo:kind": kind},
                            [{"core:sample_start": int(s), "core:sample_count": len(b), "demo:burst": i}
                             for i, (s, b) in enumerate(zip(starts, bursts))])


def read_corpus() -> dict[str, tuple[list[np.ndarray], dict]]:
    out = {}
    for cap in DEVICES:
        x, meta = rf_prep.read_sigmf(f"{OUT}/raw/{cap}")
        out[cap] = [x[a["core:sample_start"]:a["core:sample_start"] + a["core:sample_count"]]
                    for a in meta["annotations"]], meta
    return out


def main() -> int:
    rng = np.random.default_rng(0)
    make_corpus(rng)
    corpus = read_corpus()
    print(f"wrote and read back {len(corpus)} SigMF captures in {OUT}/raw/ "
          f"({sum(len(b) for b, _ in corpus.values())} bursts)")

    flat = [(cap, x) for cap, (bs, _) in corpus.items() for x in bs]
    r = preflight.Report("raw bursts")
    preflight.check_raw(r, [x for _, x in flat], [c for c, _ in flat], FS, PREFIX, keep_hz=FS / 2,
                        need=PREFIX - LEAD + N_RAW)
    r.finish()

    rows = []
    for cap, (bs, meta) in corpus.items():
        keep, dup = rf_prep.dedupe(bs)
        if dup:
            print(f"{cap}: dropped {dup} repeated burst(s)")
        for rank, i in enumerate(keep):
            x = bs[i]
            noise = x[:PREFIX - LEAD]
            t0 = rf_prep.onset(x, FS, noise)
            shift = rf_prep.find_centre(x[PREFIX:-PREFIX], FS, noise)
            start = PREFIX - LEAD                       # the corpus fixes the switch-on; onset() checks it
            ev = rf_prep.shift_crop(x[start:start + N_RAW], FS, shift, N_EVENT)
            rows.append((cap, rank, meta["global"]["demo:model"], t0, shift, ev, rf_prep.level(x[PREFIX:-PREFIX])))

    found = np.array([np.nan if r[3] is None else r[3] for r in rows])
    err = found[np.isfinite(found)] - PREFIX
    print(f"switch-on found by onset() in {len(err)} of {len(rows)} bursts: median {np.median(err):+.0f} samples "
          f"from the true {PREFIX} (90% within {np.percentile(err, 5):+.0f} to {np.percentile(err, 95):+.0f})")

    cap = np.array([r[0] for r in rows])
    rank = np.array([r[1] for r in rows])
    iq, scale = zip(*(rf_prep.to_int16(r[5]) for r in rows))
    d = {"iq": np.stack(iq), "scale": np.array(scale, np.float32), "fs_hz": np.float64(FS * N_EVENT / N_RAW),
         "center_hz": np.full(len(rows), FC), "shift_hz": np.array([r[4] for r in rows]),
         "level": np.array([r[6] for r in rows], np.float32), "capture": cap, "rank": rank,
         "model": np.array([r[2] for r in rows]), "role": rf_prep.last_n_per_group(cap, rank, 4)}
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/prepared.npz", **d)
    json.dump({"events": len(rows), "fs_hz": float(d["fs_hz"]), "samples": N_EVENT,
               "roles": {k: int((d["role"] == k).sum()) for k in ("library", "test")},
               "note": "center_hz is the receiver's tuning; shift_hz is never sent"},
              open(f"{OUT}/manifest.json", "w"), indent=1)
    print(f"wrote {OUT}/prepared.npz: {len(rows)} events of {N_EVENT} samples at {d['fs_hz'] / 1e6:g} MS/s")
    return preflight.main([f"{OUT}/prepared.npz"])


if __name__ == "__main__":
    sys.exit(main())

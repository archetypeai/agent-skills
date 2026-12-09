#!/usr/bin/env python3
"""Embed the WIDEFT sample with OmegaRF: 180 radio bursts from 12 devices, one event each.

    python embed_bursts.py            # --batch 16; --force to embed again

Each event is one burst's switch-on, already prepared (see sample_data/README.md): 4,096
complex samples at 28 MS/s (146 us), centred on the burst. It is sent as cf32_le with a TIME
axis of 1/28 MHz and the capture's tuned centre frequency. Every event is checked against the
route's rules before any call. The vectors are cached in out/wideft_sample_embeddings.npz; a
stopped run resumes where it stopped. About 2.5 minutes at 0.8 s an event.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

import omegarf_api as api

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "sample_data" / "wideft_sample.npz"
CACHE = "out/wideft_sample_embeddings.npz"


def load_sample(path: Path = SAMPLE) -> dict:
    """The sample, with each burst's samples back as complex64 (stored as int16 I/Q x a scale)."""
    d = dict(np.load(path))
    d["samples"] = (d["iq"][..., 0] + 1j * d["iq"][..., 1]).astype(np.complex64) * d["scale"][:, None]
    return d


def build_events(d: dict) -> list[dict]:
    return [api.iq_event(x, float(d["fs_hz"]), fc) for x, fc in zip(d["samples"], d["center_hz"])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", type=int, default=api.BATCH, help=f"events per request (1-{api.MAX_EVENTS})")
    ap.add_argument("--force", action="store_true", help="embed again, discarding the cache")
    a = ap.parse_args()
    d = load_sample()
    events = build_events(d)
    bad = {i: p for i, e in enumerate(events) if (p := api.check_event(e))}
    if bad:
        for i, p in list(bad.items())[:5]:
            print(f"event {i} ({d['event'][i]}): {'; '.join(p)}")
        return 1
    client = api.make_client()
    print(f"endpoint {client.api_endpoint}  model {api.MODEL}", flush=True)
    api.check_host(client)
    print(f"{len(set(d['capture']))} captures -> {len(events)} events of {events[0]['shape'][0]} complex samples "
          f"at {d['fs_hz'] / 1e6:g} MS/s; all pass check_event", flush=True)
    os.makedirs("out", exist_ok=True)
    emb = api.embed_all(client, events, CACHE, batch=a.batch, force=a.force, log=lambda m: print(m, flush=True))
    print(f"embeddings {emb.shape} in {CACHE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

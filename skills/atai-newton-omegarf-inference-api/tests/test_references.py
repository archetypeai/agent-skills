"""Network-free tests for the OmegaRF reference scripts.

The official client's transport is mocked, so these run with no credentials and no network.
They lock in what the scripts rely on:
  * events: cf32_le / rf32_le bytes, one axis per dimension, TIME scale = 1 / sample rate;
  * check_event catches what the route refuses (token cap, bytes, NaN, axes, kinds, units);
  * embed sends one JSON body to /inference/signals/embeddings, as idempotent, and returns
    vectors in event order whatever order `data` comes in; it refuses > 32 events or > 2 MiB;
  * embed_all batches, saves progress, resumes after a stop, reuses a matching cache without a
    call, refuses a cache made from other events, and stops at once on a refusal (4xx);
  * the endpoint gets exactly one /api; both credentials are required;
  * the sample data loads and every event passes check_event.

Run: pytest skills/atai-newton-omegarf-inference-api/tests/ -v
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

REF = Path(__file__).resolve().parent.parent / "references"
sys.path.insert(0, str(REF))

import omegarf_api as api  # noqa: E402
import embed_bursts  # noqa: E402
import classify_bursts  # noqa: E402
from archetypeai.api_client import ApiError, ArchetypeAI  # noqa: E402


def tone(n=4096, f=0.01):
    return np.exp(2j * np.pi * f * np.arange(n)).astype(np.complex64)


class FakeRoute:
    """Plays POST /inference/signals/embeddings: answers each event with a vector made from its index."""

    def __init__(self, fail_at=None, error=None, shuffle=False):
        self.calls, self.fail_at, self.error, self.shuffle = [], fail_at, error, shuffle

    def __call__(self, api_endpoint, data_payload, additional_headers={}, idempotent=False):
        body = json.loads(data_payload)
        self.calls.append((api_endpoint, body, idempotent))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise self.error
        first = body["inputs"][0]["events"][0]["labels"]["fc_hz"]          # tests put each event's number in fc_hz
        data = [{"object": "embedding", "index": i, "event": i,
                 "embedding": [float(e["labels"]["fc_hz"])] * api.DIM} for i, e in enumerate(body["inputs"][0]["events"])]
        if self.shuffle:
            data = data[::-1]
        return {"object": "list", "model": body["model"], "dim": api.DIM, "readout": "mean", "data": data,
                "usage": {"events": len(data), "first": first}}


def events(n):
    return [api.iq_event(tone(), 28e6, float(i + 1)) for i in range(n)]


@pytest.fixture
def client():
    return ArchetypeAI("sk_test", api_endpoint="https://example.test/api", client="agent_skills")


# --- events -------------------------------------------------------------------------------------

def test_iq_event_shape_bytes_and_axis():
    x = tone(100)
    e = api.iq_event(x, 28e6, 2.44e9)
    assert e["dtype"] == "cf32_le" and e["shape"] == [100]
    assert e["axes"] == [{"kind": "TIME", "unit": "s", "scale": 1 / 28e6}]
    assert e["labels"] == {"fc_hz": 2.44e9, "bw_hz": 28e6}
    back = np.frombuffer(base64.b64decode(e["data"]), "<c8")
    assert np.array_equal(back, x)
    assert api.check_event(e) == []


def test_array_event_real_and_axes_count():
    s = np.zeros((2, 32, 128), np.float64)
    axes = [{"kind": "CHANNEL"}, {"kind": "TIME", "unit": "s", "scale": 3e-4}, {"kind": "FREQUENCY", "unit": "Hz", "scale": 1.5e5}]
    e = api.array_event(s, axes, phys={"amp_log": "DB", "amp_role": "PSD", "lanes": [{"unit": "", "scale": 1.0}]})
    assert e["dtype"] == "rf32_le" and e["shape"] == [2, 32, 128] and e["phys"]["amp_role"] == "PSD"
    assert api.check_event(e) == []
    with pytest.raises(ValueError):
        api.array_event(s, axes[:2])


@pytest.mark.parametrize("change, expect", [
    (lambda e: e.update(shape=[8193], data=base64.b64encode(np.zeros(8193, "<c8").tobytes()).decode()), "token cap"),
    (lambda e: e.update(data=base64.b64encode(np.zeros(10, "<c8").tobytes()).decode()), "bytes"),
    (lambda e: e.update(data=base64.b64encode(np.full(100, np.nan, "<c8").tobytes()).decode()), "NaN"),
    (lambda e: e["axes"].append({"kind": "TIME"}), "axes for"),
    (lambda e: e["axes"][0].update(kind="time"), "kind"),
    (lambda e: e["axes"][0].update(unit="sec"), "unit"),
    (lambda e: e["axes"][0].update(scale=0), "scale"),
    (lambda e: e.update(dtype="sc16"), "dtype"),
])
def test_check_event_catches_what_the_route_refuses(change, expect):
    e = api.iq_event(tone(100), 28e6, 2.44e9)
    change(e)
    assert any(expect in p for p in api.check_event(e))


def test_api_base_has_one_api():
    for given in ("https://x.test", "https://x.test/", "https://x.test/api", "https://x.test/api/"):
        assert api.api_base(given) == "https://x.test/api"


def test_make_client_requires_both(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ATAI_API_ENDPOINT", raising=False)
    monkeypatch.setenv("ATAI_API_KEY", "sk")
    with pytest.raises(SystemExit):
        api.make_client()
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.test")
    assert api.make_client().api_endpoint == "https://x.test/api"


def test_check_host_exits_on_unknown_name():
    with pytest.raises(SystemExit, match="cannot resolve"):
        api.check_host(ArchetypeAI("sk", api_endpoint="https://no-such-host.invalid/api"))


# --- embed --------------------------------------------------------------------------------------

def test_embed_body_route_and_order(client):
    route = FakeRoute(shuffle=True)
    with mock.patch.object(client, "requests_post", route):
        v = api.embed(client, events(5), readout={"layers": {"blocks": [11]}})
    url, body, idempotent = route.calls[0]
    assert url == "https://example.test/api/inference/signals/embeddings" and idempotent
    assert body["model"] == api.MODEL and body["readout"] == {"layers": {"blocks": [11]}} and "truncate" not in body
    assert v.shape == (5, api.DIM) and list(v[:, 0]) == [1, 2, 3, 4, 5]


def test_embed_limits(client):
    with pytest.raises(ValueError):
        api.embed(client, events(33))
    with pytest.raises(ValueError):
        api.embed(client, [])
    big = [api.iq_event(tone(8192), 28e6, 1.0)] * 32                 # 32 x 8,192 complex ~ 2.8 MB of base64
    with pytest.raises(ValueError, match="2 MiB"):
        api.embed(client, big)


# --- embed_all ----------------------------------------------------------------------------------

def test_embed_all_batches_caches_and_reuses(client, tmp_path):
    cache = str(tmp_path / "e.npz")
    route = FakeRoute()
    with mock.patch.object(client, "requests_post", route):
        v = api.embed_all(client, events(40), cache, batch=16, log=lambda m: None)
        assert [len(b["inputs"][0]["events"]) for _, b, _ in route.calls] == [16, 16, 8]
        assert list(v[:, 0]) == list(range(1, 41))
        again = api.embed_all(client, events(40), cache, log=lambda m: None)
    assert len(route.calls) == 3 and np.array_equal(v, again)
    assert not os.path.exists(cache.replace(".npz", ".partial.npz"))
    with pytest.raises(SystemExit, match="other events"):
        api.embed_all(client, events(41), cache, log=lambda m: None)


def test_embed_all_resumes_after_a_stop(client, tmp_path):
    cache = str(tmp_path / "e.npz")
    lost = ApiError("HTTP 503", status_code=503)
    route = FakeRoute(fail_at=2, error=lost)
    with mock.patch.object(client, "requests_post", route), \
            pytest.raises(SystemExit, match="resume"):
        api.embed_all(client, events(40), cache, batch=16, wait_minutes=0, log=lambda m: None)
    assert np.load(cache.replace(".npz", ".partial.npz"))["embedding"].shape == (16, api.DIM)
    route = FakeRoute()
    with mock.patch.object(client, "requests_post", route):
        v = api.embed_all(client, events(40), cache, batch=16, log=lambda m: None)
    assert [len(b["inputs"][0]["events"]) for _, b, _ in route.calls] == [16, 8]       # picks up at 16
    assert list(v[:, 0]) == list(range(1, 41))


def test_embed_all_force_discards_partial(client, tmp_path):
    cache = str(tmp_path / "e.npz")
    with mock.patch.object(client, "requests_post", FakeRoute(fail_at=2, error=ApiError("x", status_code=504))), \
            pytest.raises(SystemExit):
        api.embed_all(client, events(40), cache, batch=16, wait_minutes=0, log=lambda m: None)
    route = FakeRoute()
    with mock.patch.object(client, "requests_post", route):
        api.embed_all(client, events(40), cache, batch=16, force=True, log=lambda m: None)
    assert [len(b["inputs"][0]["events"]) for _, b, _ in route.calls] == [16, 16, 8]


def test_embed_all_stops_on_refusal(client, tmp_path):
    bad = ApiError("HTTP 400: item 3: too many tokens", status_code=400)
    with mock.patch.object(client, "requests_post", FakeRoute(fail_at=1, error=bad)), \
            pytest.raises(ApiError, match="item 3"):
        api.embed_all(client, events(20), str(tmp_path / "e.npz"), log=lambda m: None)
    assert api.refused(bad) and not api.refused(ApiError("x", status_code=429))


# --- sample data and scripts ---------------------------------------------------------------------

def test_sample_loads_and_every_event_passes():
    d = embed_bursts.load_sample()
    ev = embed_bursts.build_events(d)
    assert len(ev) == 360 and len(set(d["capture"])) == 12
    assert {str(r) for r in d["role"]} == {"library", "test"}
    assert all(api.check_event(e) == [] for e in ev)
    assert ev[0]["shape"] == [4096] and ev[0]["axes"][0]["scale"] == pytest.approx(1 / 28e6)
    # 16 events per request stays under the 2 MiB body limit
    assert len(api.body(ev[:16])) < api.MAX_BODY


def test_baseline_features_shape():
    x = np.stack([tone(), tone(f=0.02)])
    assert classify_bursts.baseline(x).shape == (2, 1024)

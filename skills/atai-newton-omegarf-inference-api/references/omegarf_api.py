"""Client for OmegaRF 1.0 on the Archetype AI Inference API, built on the official python client.

One route: `POST {API_BASE}/inference/signals/embeddings`. Each event is one RF sample (a slice
of IQ, a spectrum, a spectrogram, ...) with labelled axes; the answer is one 1,024-d vector per
event, in order. No session, project or upload.

    events = [iq_event(x, sample_rate_hz=28e6, center_hz=2.44e9) for x in slices]
    client = make_client()
    vectors = embed_all(client, events, cache="out/embeddings.npz")    # batches of 8, resumable

Credentials: ATAI_API_KEY and ATAI_API_ENDPOINT, both required (no default endpoint). A `.env`
found by walking up from the working directory fills them in if python-dotenv is installed; a
variable already set in the shell wins.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import sys
import time
from urllib.parse import urlparse

import numpy as np
from archetypeai.api_client import ApiError, ArchetypeAI

MODEL = "newton-omegarf:1.0-large"
DIM = 1024                   # embedding width
DEPTH = 24                   # encoder blocks, for readout {"layers": {"blocks": [0..23]}}
MAX_EVENTS = 32              # per request; more is refused (400)
MAX_VALUES = 8192            # positions per event (a complex sample is one), all axes multiplied
MAX_BODY = 2 * 1024 * 1024   # request body; larger is refused before the model (413)
BATCH = 8                    # events per request; 16 used most of the ~1 min time budget (504 past it)
RETRIES = 6                  # attempts per request; the client retries 408/429/5xx with backoff

# SigMF sample types the route accepts: numpy dtype of one scalar, scalars per position.
DTYPES = {"rf32_le": ("<f4", 1), "rf64_le": ("<f8", 1), "ri16_le": ("<i2", 1), "ri8": ("i1", 1),
          "cf32_le": ("<f4", 2), "cf64_le": ("<f8", 2), "ci16_le": ("<i2", 2), "ci8": ("i1", 2)}
AXIS_KINDS = {"TIME", "FREQUENCY", "SPACE", "CHANNEL"}
UNITS = {"", "s", "Hz", "m", "1/m", "m/s", "rad", "Pa", "V", "A", "T", "m/s2", "rad/s", "K", "N", "N*m",
         "J", "W", "S", "S/m", "ohm", "m3/s"}


def _load_dotenv() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return
    found = find_dotenv(usecwd=True)
    if found:
        load_dotenv(found, override=False)


def api_base(endpoint: str) -> str:
    """The endpoint with exactly one trailing /api, whichever form was given."""
    base = endpoint.rstrip("/")
    return (base[:-4] if base.endswith("/api") else base) + "/api"


def make_client() -> ArchetypeAI:
    """An official client for ATAI_API_ENDPOINT. Exits if either variable is missing."""
    _load_dotenv()
    key, endpoint = os.environ.get("ATAI_API_KEY"), os.environ.get("ATAI_API_ENDPOINT")
    if not key or not endpoint:
        sys.exit("set ATAI_API_KEY and ATAI_API_ENDPOINT (copy .env.example to .env); there is no default endpoint")
    return ArchetypeAI(key, api_endpoint=api_base(endpoint), client="agent_skills", num_retries=RETRIES)


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(arr.tobytes()).decode()


def iq_event(iq: np.ndarray, sample_rate_hz: float, center_hz: float, **extra) -> dict:
    """Complex baseband samples as an `array` event: cf32_le, one TIME axis of 1/sample_rate seconds.

    `labels.fc_hz` is the receiver's tuning and `bw_hz` the sample rate (complex baseband spans
    it). `extra` adds optional fields such as medium="EM_FAR_FIELD".
    """
    iq = np.ascontiguousarray(iq, dtype="<c8")
    if iq.ndim != 1:
        raise ValueError("iq_event takes one channel of samples; use array_event for [channels, samples]")
    return {"type": "array", "data": _b64(iq), "dtype": "cf32_le", "shape": [len(iq)],
            "axes": [{"kind": "TIME", "unit": "s", "scale": 1.0 / sample_rate_hz}],
            "labels": {"fc_hz": float(center_hz), "bw_hz": float(sample_rate_hz)}, **extra}


def array_event(arr: np.ndarray, axes: list[dict], **extra) -> dict:
    """Any real or complex array as an `array` event, one axis dict per dimension.

    Real arrays go as rf32_le, complex as cf32_le. `extra` holds the optional `labels`
    (fc_hz, bw_hz), `medium` and `phys` (amplitude scale: amp_log "DB", amp_role "PSD", lanes).
    """
    arr = np.asarray(arr)
    if np.iscomplexobj(arr):
        arr, dtype = np.ascontiguousarray(arr, dtype="<c8"), "cf32_le"
    else:
        arr, dtype = np.ascontiguousarray(arr, dtype="<f4"), "rf32_le"
    if len(axes) != arr.ndim:
        raise ValueError(f"{arr.ndim}-d array needs {arr.ndim} axes, got {len(axes)}")
    return {"type": "array", "data": _b64(arr), "dtype": dtype, "shape": list(arr.shape), "axes": axes, **extra}


def check_event(e: dict) -> list[str]:
    """What the route would refuse in this event (400), as readable problems; empty when it would pass."""
    problems = []
    if e.get("type") != "array":
        return [f"type {e.get('type')!r}: this client builds 'array' events"]
    if e.get("dtype") not in DTYPES:
        return [f"dtype {e.get('dtype')!r} is not one of {sorted(DTYPES)}"]
    shape = e.get("shape") or []
    if not shape or any(int(n) <= 0 for n in shape):
        return [f"shape {shape}: at least one dimension, none of them zero"]
    scalar, per = DTYPES[e["dtype"]]
    positions = int(np.prod(shape))
    raw = base64.b64decode(e["data"])
    if len(raw) != positions * per * np.dtype(scalar).itemsize:
        problems.append(f"{len(raw)} bytes, but shape {shape} x {e['dtype']} needs "
                        f"{positions * per * np.dtype(scalar).itemsize}")
    elif scalar.startswith("<f") and not np.isfinite(np.frombuffer(raw, scalar)).all():
        problems.append("NaN or inf in data")
    if positions > MAX_VALUES:
        problems.append(f"{positions:,} values > {MAX_VALUES:,} (token cap): refused unless truncate=true")
    axes = e.get("axes") or []
    if len(axes) != len(shape):
        problems.append(f"{len(axes)} axes for a {len(shape)}-d shape")
    for i, ax in enumerate(axes):
        if "kind" in ax and ax["kind"] not in AXIS_KINDS:
            problems.append(f"axis {i}: kind {ax['kind']!r} not in {sorted(AXIS_KINDS)} (case matters)")
        if "unit" in ax and ax["unit"] not in UNITS:
            problems.append(f"axis {i}: unit {ax['unit']!r} unknown (case matters)")
        if "scale" in ax and not ax["scale"] > 0:
            problems.append(f"axis {i}: scale must be positive")
        if "coords" in ax and len(ax["coords"]) != shape[i]:
            problems.append(f"axis {i}: {len(ax['coords'])} coords for {shape[i]} positions")
    return problems


def body(events: list[dict], readout: str | dict = "mean", truncate: bool = False) -> bytes:
    b = {"model": MODEL, "inputs": [{"events": events}], "readout": readout}
    if truncate:
        b["truncate"] = True
    return json.dumps(b).encode()


def check_host(client: ArchetypeAI) -> None:
    """Exit at once if the endpoint's host name doesn't resolve: a typo, not an outage, so don't retry for an hour."""
    host = urlparse(client.api_endpoint).hostname or ""
    try:
        socket.getaddrinfo(host, 443)
    except socket.gaierror:
        sys.exit(f"cannot resolve {host!r}: check ATAI_API_ENDPOINT. A value exported in the shell wins over "
                 f".env; `env | grep ATAI` shows it")


def refused(error: Exception) -> bool:
    """A 4xx other than 408/429: the same request will be refused again, so don't retry it."""
    code = getattr(error, "status_code", None)
    return code is not None and 400 <= code < 500 and code not in (408, 429)


def embed(client: ArchetypeAI, events: list[dict], readout: str | dict = "mean",
          truncate: bool = False) -> np.ndarray:
    """Embed 1..32 events in one request; returns (n, 1024) float32 in event order.

    The client retries 429, 503 and 504 with backoff. A refusal raises ApiError with the
    platform's message, which names the bad event by its index (`item <index>: ...`).
    """
    if not 0 < len(events) <= MAX_EVENTS:
        raise ValueError(f"{len(events)} events: send 1 to {MAX_EVENTS} per request")
    data = body(events, readout, truncate)
    if len(data) > MAX_BODY:
        raise ValueError(f"body {len(data) / 1e6:.2f} MB > 2 MiB: send fewer events per request")
    answer = client.requests_post(f"{client.api_endpoint}/inference/signals/embeddings", data_payload=data,
                                  additional_headers={"Content-Type": "application/json"}, idempotent=True)
    rows = sorted(answer["data"], key=lambda d: d["index"])
    if len(rows) != len(events):
        raise RuntimeError(f"{len(rows)} embeddings for {len(events)} events")
    return np.array([d["embedding"] for d in rows], dtype=np.float32)


def fingerprint(events: list[dict], readout: str | dict = "mean") -> str:
    """A hash of exactly what would be sent, so a cache is reused only for the same events."""
    h = hashlib.sha256(json.dumps([MODEL, readout], sort_keys=True).encode())
    for e in events:
        h.update(json.dumps(e, sort_keys=True).encode())
    return h.hexdigest()[:16]


def embed_all(client: ArchetypeAI, events: list[dict], cache: str, batch: int = BATCH, readout: str | dict = "mean",
              force: bool = False, wait_minutes: int = 60, log=print) -> np.ndarray:
    """Embed every event, `batch` per request, one request at a time, with a resumable cache.

    The result is saved to `cache` (.npz with `embedding` and `fingerprint`); progress after every
    request to `<cache>.partial.npz`, so a stopped run resumes where it stopped. An existing cache
    for the same events is returned without any API call; one for other events is an error
    (pass force=True to embed again, which also discards any partial progress). Lost connections
    and errors the client gave up on are retried once a minute for up to `wait_minutes`; a
    refusal (4xx) stops at once.
    """
    key = fingerprint(events, readout)
    part = cache.removesuffix(".npz") + ".partial.npz"
    if force:
        for p in (cache, part):
            if os.path.exists(p):
                os.remove(p)
    if os.path.exists(cache):
        c = np.load(cache)
        if str(c["fingerprint"]) == key:
            log(f"kept {cache}: these {len(events)} events are already embedded, no API calls made")
            return c["embedding"]
        raise SystemExit(f"{cache} holds other events (or another readout): embed again with force=True (--force in the scripts)")
    done = np.zeros((0, DIM), np.float32)
    if os.path.exists(part):
        p = np.load(part)
        if str(p["fingerprint"]) == key:
            done = p["embedding"]
            log(f"resuming at {len(done)}/{len(events)}")
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    t0, start = time.time(), len(done)
    for i in range(start, len(events), batch):
        for minute in range(wait_minutes + 1):
            try:
                vectors = embed(client, events[i:i + batch], readout)
                break
            except ApiError as ex:
                if refused(ex):
                    raise
                if minute == wait_minutes:
                    raise SystemExit(f"no answer for {wait_minutes} min ({ex}); run again later to resume")
                log(f"  no answer ({type(ex).__name__}); trying again in 60 s")
                time.sleep(60)
        done = np.concatenate([done, vectors])
        np.savez(part, embedding=done, fingerprint=key)
        if (i // batch) % 10 == 9 or len(done) == len(events):
            rate = (time.time() - t0) / (len(done) - start)
            log(f"  {len(done)}/{len(events)} events, {time.time() - t0:.0f} s, "
                f"{rate:.2f} s an event, about {(len(events) - len(done)) * rate / 60:.0f} min to go")
    np.savez(cache, embedding=done, fingerprint=key)
    os.remove(part)
    return done

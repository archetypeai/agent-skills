---
name: atai-newton-omegarf-inference-api
description: >
  Get embeddings of radio-frequency signals from OmegaRF 1.0 on the Inference API
  (`newton-omegarf:1.0-large`, `POST /api/inference/signals/embeddings`) — send IQ
  samples, a spectrum or a spectrogram as an event with labelled physical axes, get
  back one 1,024-d vector per event — and build a small classifier on them
  (transmitter identification, drone detection, signal type), checked against
  references with no OmegaRF. Use when the user has RF recordings (SigMF, IQ, `.sc16`,
  `.cfile`, spectrograms) and asks for OmegaRF, RF embeddings or RF fingerprinting on the
  Inference API. Covers the event shape (dtype, axes, labels, phys, medium), the limits
  (8,192 values an event, 32 events and 2 MiB a request, 504 time budget), readouts,
  resumable batch embedding and an honest library/test protocol with a
  baseline and a level-only reference. Prepare raw recordings into events first with
  `atai-newton-omegarf-data-prep`. Do NOT use for real-valued sensor time-series
  (`atai-newton-omega-inference-api`), or for text, images or video
  (`atai-newton-fusion-inference-api`).
---

# OmegaRF 1.0 — RF Embeddings on the Inference API

OmegaRF is an **encoder for physical signals**. You send it an *event*: one array of numbers, real or complex, with each axis labelled by kind, unit and step. Typical events are a slice of IQ samples, a spectrum or a spectrogram. It returns one 1,024-number vector per event. You don't train or fine-tune the model: a few labelled events per class fit a small classifier on the vectors, on a laptop, in seconds.

This takes **one stateless call**: no session, project, upload or blueprint.

## When to Apply

- Identify **which transmitter** sent a burst (RF fingerprinting), **whether a drone is there** and which one, or **what kind of signal** it is.
- Embed RF captures for similarity search, clustering or 2-D maps.
- The user names OmegaRF, `newton-omegarf`, or `/inference/signals/embeddings`.

**Do not use this skill when:**
- The data is real-valued sensor channels (vibration, current, temperature): use [`atai-newton-omega-inference-api`](../atai-newton-omega-inference-api/SKILL.md).
- The recordings aren't yet cut into events: do that first with [`atai-newton-omegarf-data-prep`](../atai-newton-omegarf-data-prep/SKILL.md). It covers finding the signal in time and frequency, the input form, duplicates, splits and preflights.

**Availability (December 2026):** OmegaRF is served on **production** (`https://platform.u1.archetypeai.app/api`) and on the **free trial** (`https://try.archetypeai.app/api`; verified 2026-12-11). Only `newton-omegarf:1.0-large` is served: the other OmegaRF variants in the model catalog (`newton-omegarf:1.0`, `1.0-nano-all`, …) answer `404` "not available", as does any model not offered in an environment.

## The call

`ATAI_API_ENDPOINT` may end in `/api` or not. Build `API_BASE` with exactly one `/api` (a doubled or missing one gives 404). Then:

```
POST {API_BASE}/inference/signals/embeddings
Authorization: Bearer <ATAI_API_KEY>
X-Atai-Client: agent_skills
Content-Type: application/json

{"model": "newton-omegarf:1.0-large", "inputs": [{"events": [ <1 to 32 events> ]}], "readout": "mean"}
```

Answer: `{"object": "list", "dim": 1024, "readout": "mean", "data": [{"index": i, "input": 0, "event": i, "embedding": [1024 floats]}, ...], "usage": {...}}`. Sort `data` by `index`.

**The events go inside `inputs`.** Since platform v2.0.4 a body with a top-level `events` is refused (`400`, "missing field `inputs`"; production and free trial, 2026-12-29). One input with all the events, or one input per event, gives the same vectors.

### One event

```json
{
  "type": "array",
  "data": "<base64 of the raw little-endian bytes>",
  "dtype": "cf32_le",
  "shape": [4096],
  "axes": [{"kind": "TIME", "unit": "s", "scale": 3.5714e-08}],
  "labels": {"fc_hz": 2.44e9, "bw_hz": 28e6}
}
```

| Field | Values |
|---|---|
| `dtype` | SigMF types: `rf32_le`, `rf64_le`, `ri16_le`, `ri8` (real); `cf32_le`, `cf64_le`, `ci16_le`, `ci8` (complex, I and Q interleaved). `data` must hold exactly the bytes `shape` × `dtype` need, every value finite. |
| `shape` | at least one dimension, none zero. **At most 8,192 positions** (a complex sample counts once; all axes multiplied). Larger events are refused with `400` unless `"truncate": true`. |
| `axes` | one per dimension, in order. `kind`: `TIME`, `FREQUENCY`, `SPACE`, `CHANNEL`. `unit`: `s`, `Hz`, `m`, `""`, ... (exact case). `scale`: the step, which must be positive. Optional: `origin`, `name`, `coords`. |
| `labels` | `fc_hz` (centre frequency), `bw_hz` (bandwidth; for complex baseband, the sample rate). Optional: `norm_mu`, `norm_std`. |
| `phys` | how the values are expressed. For a spectrum in dB: `{"amp_log": "DB", "amp_role": "PSD" or "MAGNITUDE", "lanes": [{"unit": "", "scale": 1.0}]}`. `lanes` is required when `phys` is given. |
| `medium` | e.g. `EM_FAR_FIELD`, `EM_CONDUCTED`, `ACOUSTIC_AIR`. Optional. |

Three forms we have sent:

| Form | `dtype`, `shape` | `axes` | Extra |
|---|---|---|---|
| IQ slice | `cf32_le`, `[4096]` | `TIME` `s` 1/fs | `labels` fc, bw |
| two receivers' waveform | `rf32_le`, `[2, 4096]` | `CHANNEL`, `TIME` | — |
| spectrogram, dB | `rf32_le`, `[2, 32, 128]` | `CHANNEL`, `TIME` `s` frame step, `FREQUENCY` `Hz` bin width | `phys` `DB`/`PSD` |

`iq_event()` and `array_event()` in [`omegarf_api.py`](references/omegarf_api.py) build these. `check_event()` lists anything the route would refuse, before you spend a call.

### Readout

- `"mean"` (default): the mean over tokens of the last block.
- `"attn_pool"`.
- `{"layers": {"blocks": [11, 23], "per_block_l2": false}}`: chosen blocks of the 24, counted from 0, joined in order. The result is 1,024 × the number of blocks, scaled to unit length as a whole, or per block with `per_block_l2: true`.

Blocks past 23, empty lists or repeated blocks are refused (`400`). On every task we tried (RF fingerprinting on ORACLE, line-of-sight on UWB), no block beat `mean` by more than a couple of points, so **start with `mean`**.

## Limits and errors

| Limit | What happens |
|---|---|
| 8,192 positions per event | `400`. The model's message names the event: `item <index>: ...` |
| 32 events per request | `400` naming the limit |
| 2 MiB request body | `413`, in plain text, before the model. 16 events of 4,096 complex samples is about 0.9 MB |
| the model's time budget | `504 query_timeout`, *"send less data per query, or fewer queries at once"* |
| model at capacity | `429 agent_at_capacity` or `503 node_at_capacity`: retry with backoff |
| model failed it | `500 agent_failed`. The same request fails the same way |

**Send 8 events per request, one request at a time.** A request has a time budget of about a minute (`504 query_timeout` past it). 16 events of 4,096 complex samples took most of it on their own, and with a second request running at the same time every request timed out. Events that cost more (8,192 samples, a two-channel waveform) need fewer per request.

## Cost

Cost grows faster than the number of values: 8,192 complex samples cost about three times 4,096. So **halve the samples when the signal allows it**: crop the band to what the signal occupies (see the data-prep skill).

Thousands of events take a while, and the time depends on load. `embed_all()` saves progress after every request, resumes where it stopped, and reuses a finished result without any call.

## The client

[`omegarf_api.py`](references/omegarf_api.py) runs on the [official python client](https://github.com/archetypeai/python-client) (`pip install archetypeai`).

The client has no OmegaRF method, so the script builds the body itself. It sends it with `client.requests_post(..., idempotent=True)`, and embedding is safe to repeat, so the client retries 429/5xx with backoff.

```python
import omegarf_api as api

client = api.make_client()                          # ATAI_API_KEY + ATAI_API_ENDPOINT, both required
events = [api.iq_event(x, 28e6, fc) for x, fc in zip(slices, centre_freqs)]
assert all(not api.check_event(e) for e in events)
vectors = api.embed_all(client, events, cache="out/emb.npz")   # (n, 1024); resumable, cached
```

- `embed(client, events)`: one request of 1 to 32 events.
- `embed_all`: batches of 8, one request at a time. It saves `<cache>.partial.npz` after every request, so a stopped run resumes.
  - It waits out a lost connection, retrying once a minute for up to an hour.
  - It stops at once on a refusal (4xx).
  - The cache holds a fingerprint of exactly what was sent. Changed events or readout are an error, not a silent reuse; `force=True` starts over.

## From embeddings to answers — and how to know they're worth it

OmegaRF vectors become useful through a small **readout**. Without **references** you can't tell what OmegaRF adds, so always fit those too.

1. **L2-normalise** each vector.
2. **Readouts:** a linear probe (`StandardScaler` + `LogisticRegression`, C ∈ {0.01, 0.1, 1, 10}) and kNN (cosine, k ∈ {1, 5, 10}).
3. **Two references, given the same readouts and tuned the same way:**
   - a **baseline** on the very numbers OmegaRF was sent, with no model (for IQ: the log power spectrum plus the amplitude envelope; for a spectrogram: the flattened spectrogram);
   - **level only**: log rms, one number per receiver. Recordings are often made at one level per class, and a classifier can name the class by loudness alone.
4. **Choose on the library, score the test once.**
   - Cross-validate only on the library, with folds that keep a capture's neighbouring events together: blocks of consecutive bursts, or grouped by segment.
   - Pick the readout and freeze it. Then fit on the whole library and score the test once.
   - Report chance, and the per-class or per-type breakdown.

[`classify_bursts.py`](references/classify_bursts.py) does this on the sample data (12 WIDEFT devices, 30 bursts each, 21 library and 9 test):

```
library 252 bursts (choose: CV over folds of 7 consecutive bursts), test 108 (scored once)
                                                                device     unit   (library CV of the chosen readout)
  OmegaRF (linear C=10 / linear C=10)                            96.3%    93.1%   (84.1% / 78.6%)
  baseline: spectrum + envelope (linear C=1 / linear C=10)       82.4%    77.8%   (78.2% / 75.6%)
  level only (linear C=10 / linear C=10)                         50.0%    62.5%   (50.0% / 59.5%)
  chance                                                          8.3%    12.5%
```

`unit` asks which of 8 units of the same AirPods model sent the burst.

### What OmegaRF has done, measured the same way

| Task (data) | OmegaRF | Baseline, same numbers | Level only | Verdict |
|---|---|---|---|---|
| Which of 147 devices (WIDEFT, 1,323 test bursts) | **79.8%** | 64.5% | 7.3% | clear gain |
| Which unit of its model, 14 models (WIDEFT) | **89.2%** | 81.3% | 67.3% | gain |
| Is a drone there (DroneRF, spectrogram) | 100% | 100% | 82.9% | both solve it |
| Which drone (4) / which drone doing what (10) | **78.7% / 53.2%** | 74.1% / 43.5% | 54.2% / 28.2% | gain |
| Which of 16 identical USRP radios, trained on one run, tested on another (ORACLE, 5 MS/s IQ) | 19.3% | **51.2%** (raw spectrum) | — | **baseline wins** |
| Line of sight vs blocked, on a held-out site (UWB impulse responses) | 86.0% | 85.5% (the chip's diagnostics) | — | no gain |

Reading it:
- **OmegaRF is strong on what kind of signal or device this is.** In a sanity check, noise, a tone, BPSK, QPSK and WiFi had cosine similarities of 0.00–0.46 between kinds; two WiFi slices scored 0.997.
- **It also tells apart units of one consumer model from their switch-on transients** (WIDEFT).
- **It did not carry the tiny steady-state differences between identical lab radios across recording runs** (ORACLE): there a raw spectrum beat it at every encoder block.
- **Where hardware already summarises the answer** (UWB line of sight), it matched the chip and added nothing.
- **The gain grows with the number of classes and with the training set.** With 3, 7, 14 and 21 library bursts per device, the 147-device accuracy was:
  - OmegaRF: 45.7 / 62.7 / 75.0 / 79.8%;
  - baseline: 34.8 / 46.9 / 56.2 / 64.5%.

  The same 12 devices with only 10 library bursts each came out level with the baseline. **Size the library before you conclude.**

## Common Pitfalls

- **Shell variables beat `.env`.** An `ATAI_API_KEY` exported in the shell (say, a free-trial key in `~/.zshrc`) wins over `.env` (`load_dotenv(override=False)`). The call then fails with `403 org_trial_expired` or `401` even though `.env` is right. Run `env -u ATAI_API_KEY -u ATAI_API_ENDPOINT python ...`, or unset them. Print the endpoint before a long run.
- **Never send the answer.** Labels and roles stay client-side.
  - `labels.fc_hz` is the receiver's *tuning*, not the channel the burst was found on. A device that hops channels would otherwise be named by its channel: on WIDEFT, channel alone named the capture 9% of the time and channel plus level 33%.
  - Shift the signal to the centre if you must, but keep that shift out of the event.
- **The TIME `scale` must match the samples you send.** After resampling or cropping the band, it is `1 / new_rate`, not the recording's rate. A wrong scale is accepted and quietly misleads the model.
- **More than 32 events, or over 2 MiB, is refused.** More than 8 events, or requests sent in parallel, can time out. Use `BATCH = 8`, one request at a time.
- **An 8,192-value cap means short time spans.** Raw IQ at 40 MS/s is 0.2 ms; drone bursts are several ms apart, so most raw slices hold no drone. Choose the input form for the signal (data-prep skill): a spectrogram fit 9.8 ms into the same budget and beat the paper's 0.05 ms spectrum by 24 points.
- **A cache must be keyed by what was sent.** A changed event, readout or model must not reuse old vectors (`embed_all` fingerprints the body). After an interrupted `force` run, resume *without* force.
- **Scoring on a random split of events leaks.** Neighbouring events of one capture share its conditions. Split by capture and time, and cross-validate in blocks.
- **Don't skip the references.** A classifier on OmegaRF that scores 98% means little if signal level alone scores 83%, as for "is a drone there" on DroneRF.

## In Python, or in another language

**Python:** use the official client, as [`omegarf_api.py`](references/omegarf_api.py) does (above). Without that file, the call is:

```python
import json
from archetypeai import ArchetypeAI

client = ArchetypeAI(ATAI_API_KEY, api_endpoint=API_BASE, client="agent_skills")
out = client.requests_post(
    f"{API_BASE}/inference/signals/embeddings",
    data_payload=json.dumps({"model": "newton-omegarf:1.0-large", "inputs": [{"events": events}]}),
    additional_headers={"Content-Type": "application/json"}, idempotent=True)
vectors = [d["embedding"] for d in sorted(out["data"], key=lambda d: d["index"])]
```

**Any other language:** there is no official client. Send the HTTP call in this file, with the three headers. In JavaScript, on a server:

```js
// iq: Float32Array of interleaved I, Q samples (little-endian, as on x86 and ARM)
const event = {
  type: 'array', dtype: 'cf32_le', shape: [iq.length / 2],
  data: Buffer.from(iq.buffer, iq.byteOffset, iq.byteLength).toString('base64'),
  axes: [{ kind: 'TIME', unit: 's', scale: 1 / sampleRateHz }],
  labels: { fc_hz: centerHz, bw_hz: sampleRateHz },
};
const res = await fetch(`${API_BASE}/inference/signals/embeddings`, {
  method: 'POST',
  headers: {
    Authorization: `Bearer ${ATAI_API_KEY}`,
    'X-Atai-Client': 'agent_skills',
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({ model: 'newton-omegarf:1.0-large', inputs: [{ events: [event] }] }),
});
if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
const { data } = await res.json();
const vectors = data.sort((a, b) => a.index - b.index).map((d) => d.embedding);
```

**Never guess client method names from these HTTP examples, and never guess HTTP bodies from the client.** [`tests/test_http_contract.py`](tests/test_http_contract.py) sends the call in this file as plain HTTP and checks what comes back.

## Local Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r skills/atai-newton-omegarf-inference-api/references/requirements.txt

cp skills/atai-newton-omegarf-inference-api/references/.env.example .env   # fill in your key
cd skills/atai-newton-omegarf-inference-api/references
python embed_bursts.py        # 360 events, cached in out/
python classify_bursts.py     # a few seconds, no API calls
```

## Worked examples

Two full quickstarts follow the same stages: download, data preflight, prepare, event preflight, embed, select on the library, test once, figures.
- **[archetypeai-device-fingerprint-demo-inference-api](https://github.com/archetypeai/archetypeai-device-fingerprint-demo-inference-api):** WIDEFT, 147 Bluetooth and WiFi devices, IQ events.
- **[archetypeai-drone-demo-inference-api](https://github.com/archetypeai/archetypeai-drone-demo-inference-api):** DroneRF, spectrogram events, three questions from one set of embeddings.

## File Layout

```
skills/atai-newton-omegarf-inference-api/
├── SKILL.md
├── references/
│   ├── omegarf_api.py       ← client: events, check_event, embed, embed_all (resumable cache)
│   ├── embed_bursts.py      ← embed the sample (checks every event first)
│   ├── classify_bursts.py   ← library CV → frozen readout → test once, with baseline and level-only
│   ├── sample_data/         ← 360 WIDEFT bursts from 12 devices (CC BY 4.0; README has the attribution)
│   ├── requirements.txt
│   └── .env.example
└── tests/
    ├── test_references.py   ← network-free (pytest)
    └── test_http_contract.py ← the HTTP call above, live (ATAI_LIVE=1)
```

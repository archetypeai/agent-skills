---
name: atai-omega-encoder-agent
description: >
  Get Omega 1.5 time-series embeddings from Archetype AI's Omega Encoder agent (the
  canonical `omega-embeddings` blueprint) through Agent Lifecycle 2.0 (project, blueprint,
  package, deployment, session) with a developer key, in batch and in serving, and build your
  own anomaly detector on them. Batch: copy the blueprint with the window and step set as
  copy overrides, package it, deploy it as batch, open a session per role over its files,
  follow the paged results and match each window back to its file. Serving: deploy a package
  as serving, open a session whose `values` set the window, send one segment per `/query`,
  and check the answers against batch. Detector: client-side kNN on per-channel joint states,
  with the window size, channels, PCA, k and window matching chosen on validation, a threshold
  at a false-alarm rate on held-out normal data, one test, a delivery. Use when the user wants
  Omega embeddings from a deployed agent (batch over many files, or a serving deployment), wants to choose the
  window, or wants a detector of their own on normal-only references with a few labelled
  faults. Covers the output schemas (batch: channels by name; serving: `channel_<i>`), the
  verified limits (a query shorter than its window is refused,
  results paged at 100, partial results right after `completed`), and cleanup order. Do NOT
  use for direct per-window embedding calls with no deployment (`atai-newton-omega-model`), for platform-fitted detectors
  and classifiers (`atai-anomaly-discovery-agent`, `atai-operational-state-monitoring-agent`,
  `atai-rare-event-detection-agent`), or for turning recordings into role files
  (`atai-omega-encoder-agent-data-prep`).
---

# Omega Encoder Agent: Omega Embeddings over Agent Lifecycle 2.0

> **Status:** verified on production (`https://platform.u1.archetypeai.app`) with a developer
> key, 2026-12-07, on the official python client: every embedding, batch and serving,
> identical to the earlier HTTP scripts' on the same day. To check another deployment:
> `GET {root}/api/agents/blueprints/omega-embeddings` answers 200.

The **Omega Encoder agent** is the canonical `omega-embeddings` blueprint: a records source,
a windowing node, the Omega 1.5 encoder and a JSONL sink. It answers one thing: for each
window of each channel, a **768-dimensional embedding**. It scores, classifies and checks
nothing. What you build on the embeddings is yours: here, an anomaly detector fitted on
normal operation only, the setting the [AD agent](../atai-anomaly-discovery-agent/SKILL.md)
covers on the platform, but with every choice (window, channels, distance, threshold) in your
hands and on your side of the API.

```
role files ─► batch: project → blueprint copy (window W) → package → batch deployment → session per role ─► embeddings
                                                                                                             │
                                          detect.py: kNN on joint states, chosen on validation, frozen ◄──────┘
                                                                                                             │
live segments ─► serving: package → serving deployment → session {values: window W} → /query per segment ─► same detector
```

For embeddings one call at a time, with no project, package or deployment, use
[`atai-newton-omega-model`](../atai-newton-omega-model/SKILL.md) instead. This skill is for a
deployed agent: batch sessions over many files, and a serving deployment whose answers match
batch, with the window under your control.

Worked example, the whole way, with a live app:
[AURSAD screwdriving quickstart](https://github.com/archetypeai/omega-encoder-example-aursad-quickstart).

## When to Apply

- You want **Omega embeddings over the Agents API**: many files at once (batch), or one
  segment per request (serving).
- You want to **choose the window**: 1,024 is the blueprint's default; any size that divides
  your segments works, set per blueprint copy (batch) or per session (serving).
- You want **your own detector**, fitted on normal operation, with its settings chosen on a
  few labelled faults and its threshold set on held-out normal data.

**Do not use this skill when:**
- The platform should fit and serve the detector for you, with Optimizations, promote and
  Evals: [`atai-anomaly-discovery-agent`](../atai-anomaly-discovery-agent/SKILL.md) (normal-only),
  [`atai-operational-state-monitoring-agent`](../atai-operational-state-monitoring-agent/SKILL.md)
  (labelled states), [`atai-rare-event-detection-agent`](../atai-rare-event-detection-agent/SKILL.md)
  (a named fault).
- Your recordings aren't role files yet:
  [`atai-omega-encoder-agent-data-prep`](../atai-omega-encoder-agent-data-prep/SKILL.md) first.

## What a developer key can do (measured on production, 2026-12-07, and earlier deployments)

| | |
|---|---|
| **Copy** `omega-embeddings` into a project | yes, with `overrides.values` (window, step, columns) |
| **Create** a new blueprint (`POST /api/agents/blueprints`) | yes on production, in your project (2026-12-29); not on the free trial (403 `capability_locked`). This skill doesn't need it: it copies |
| **Package, batch deployment, batch sessions** | yes. Set the window on the copy: every session then runs at it |
| **Serving deployment, serving sessions, `/query`** | yes. A serving session **takes** `values`: `window_size`, `step_size` (and the source's columns) for that session only |
| **Optimizations, Evals** on `omega-embeddings` | no: it has no trainable node or metrics ("no metrics schema"); choose settings client-side, as below |

## Endpoints

Every call: `Authorization: Bearer <ATAI_API_KEY>` and `X-Atai-Client: agent_skills`, under `{root}/api` (`ATAI_API_ENDPOINT` may
carry `/api` or not; `atai_api.api_base()` normalises it). The scripts make these calls with
the official python client: see [below](#in-python-or-in-another-language).

| step | call |
|---|---|
| project | `POST /api/projects` `{name}` (or find it in `GET /api/projects`) |
| blueprint copy | `POST /api/agents/blueprints/omega-embeddings/copy` `{project_id, blueprint_key, overrides: {values: {window_size, step_size}}}` |
| package | `POST /api/agents/packages` `{blueprint_ids: [id], target: {kind: "platform"}, name}`; poll until `ready` |
| deployment | `POST /api/agents/deployments` `{package_id, kind: "batch" \| "serving", sessions?: {max, idle_timeout_secs}}`; poll until `ready` |
| upload | `POST /api/files` (multipart); the file id is the file name |
| batch session | `POST /api/agents/sessions` `{deployment_id, connectors: {source: [{type: "file", id, format: "csv"}]}}`; poll until `completed` |
| results | `GET /api/agents/sessions/{id}/results?limit=…&after=…`: **paged** (100 by default, one output per input file); follow `next_cursor` |
| serving session | `POST /api/agents/sessions` `{deployment_id, values: {window_size, step_size}}`; poll until `running` |
| query | `POST /api/agents/sessions/{id}/query` `{query: "", events: [{type: "data.numeric_array", event_data: {contents: [[ch0…], [ch1…], …]}}]}` |
| end | `POST …/sessions/{id}/cancel`, `DELETE …/sessions/{id}`; `POST …/deployments/{id}/stop`, `DELETE …/deployments/{id}` |

## In Python, or in another language

**Python:** use the official client, [`archetypeai`](https://github.com/archetypeai/python-client)
(26.12.7.0 or later), as the scripts here do:

```python
from archetypeai import ArchetypeAI

endpoint = "https://platform.u1.archetypeai.app/api"
client = ArchetypeAI(api_key, api_endpoint=endpoint, client="agent_skills")
project = client.projects.create("Omega Encoder agent")["id"]
blueprint = client.agents.blueprints.copy("omega-embeddings", project, "omega-encoder-w256",
                                          overrides={"values": {"window_size": 256, "step_size": 256}})["id"]
package = client.agents.packages.create(blueprint, name="omega-encoder-w256")["id"]
client.agents.packages.wait_until_ready(package)

# batch: one session over many files, one output per file
batch = client.agents.deployments.create(package, kind="batch")["id"]
client.agents.deployments.wait_until_ready(batch)
file_id = client.files.local.upload("roles/library/library_0001.csv")["file_id"]   # uploaded under its own name
session = client.agents.sessions.create(batch, source=[{"type": "file", "id": file_id, "format": "csv"}])["id"]
client.agents.sessions.wait_until_done(session)
page = client.agents.sessions.get_results(session, limit=1000)                    # follow next_cursor as after

# serving: a session whose values set the window, then one query per segment
serving = client.agents.deployments.create(package, kind="serving")["id"]
client.agents.deployments.wait_until_ready(serving)
live = client.agents.sessions.post_json(f"{endpoint}/agents/sessions",            # no values argument: see below
                                        {"deployment_id": serving, "values": {"window_size": 256, "step_size": 256}})["id"]
client.agents.sessions.wait_until_running(live)
answer = client.agents.sessions.query(live, {"query": "", "events": [
    {"type": "data.numeric_array", "event_data": {"contents": [[...], [...]]}}]})   # a list per channel
```

A result's `ref` has no client method: fetch `{root}{ref}` with
`client.files.local.requests_download`, as `atai_api.download` does.

**Where the client differs from the HTTP calls above:**
- **Serving `values`:** `sessions.create` has no argument for them (nor `deployments.create`
  for `sessions: {max, idle_timeout_secs}`). Post the body with the same client's `post_json`,
  as `atai_api.open_session` does; it carries the key and the tag.
- **Errors:** a refusal raises `ApiError` (a `ValueError`) with `status_code` and the
  platform's `code`, e.g. `"not_found"`; no answer at all raises `ApiConnectionError`, a
  subclass with `status_code` `None`.
- **Retries:** a GET or DELETE is sent again on a 408, 429 or 5xx, or a dropped connection, up
  to 3 attempts, waiting about 1, 2, 4 s. A create is sent again only when it never reached
  the server, or was refused with a `Retry-After` (429 or 503); otherwise its error says
  whether it may have been applied (`may_have_succeeded`): a serving deployment created twice
  holds two workers, and `cleanup.py` finds both. `sessions.query` is sent again on a 429 or
  503 (busy, not ready yet). `atai_api.wait`, `poll_session` and `upload_file` try again
  through no answer or a 5xx, never through a 4xx.
- **Uploads** go up under the file's own name, which is the file id.

**Any other language** (a web app, a TypeScript or Go service): there is no official client.
Send the HTTP calls in [the endpoint table](#endpoints) as written, with `Authorization:
Bearer <key>` and `X-Atai-Client: agent_skills`. **Never guess client method names from these
HTTP examples, and never guess HTTP bodies from the client:** each is documented here or in
the client's source.

## Output schemas

**Batch:** one JSONL row per window, channels **by column name**:

```json
{"start_timestamp": 21200.36, "finish_timestamp": 21202.91, "invalid": "false", "torque_current": [768 floats], "tcp_force_z": [768 floats], …}
```

The first column of the input file is the timestamp; every other numeric column is embedded.
Windows are matched back to files by `start_timestamp`: window k of a file starts k × W rows
after its first timestamp. That only works when no two files' time ranges overlap, which the
data-prep skill guarantees.

**Serving:** `{"response": {"data": [record, …]}}`, one record per window, channels **by
position**, `channel_0 … channel_N` in the order the lists were sent, 768 floats each. The
agent numbers the samples itself; a query carries no timestamps. Map `channel_i` back with
your channel list.

**`invalid`** is in every batch and serving record since December 2026. It is a **string**,
`"false"`, not a boolean, so in Python `if row["invalid"]` is always true. Read channels by
name, not as "every key but the timestamps".

**Batch and serving agree:** on the same segments, cosine ≥ 0.9999 per window and channel,
and the same detector's alarms identical on every segment (AURSAD: 90/90).

## The pipeline

Role files come from the data-prep skill: `roles/manifest.json` (channels, step, rows per
segment, candidate windows, files) and `roles/labels/<role>.json`. Every script runs from a
directory under a `.env` (`ATAI_API_KEY`, `ATAI_API_ENDPOINT`; the nearest one upwards). A
variable already exported in the shell **wins** over it, as in the other agent skills; each
script prints the endpoint it uses first.

### 1. Library and validation, in batch, at each window size

```bash
python references/embed_batch.py --roles roles --role library validation --window 1024 512 256
```

For each window size: a copy `omega-encoder-w<W>` (window and step set at copy time), a
package, a batch deployment, then one session per role. Files are uploaded once and shared by
every window size. `embed_batch.py` follows the result pages, re-fetches until every window is
there, maps windows to files, and writes `out/embed/w<W>/<role>.npz`
(`emb [segments, windows, channels, 768]`).

**Expect** (the data-prep skill's sample: 88 AURSAD tightenings, 1,024 rows each;
production, 2026-12-07, the same as earlier runs), about 2.5 minutes a session:

```
library @ 1024: 32 windows (32, 1, 12, 768) in 150s
validation @ 1024: 19 windows (19, 1, 12, 768) in 147s
library @ 512: 64 windows (32, 2, 12, 768) in 150s
…
validation @ 256: 76 windows (19, 4, 12, 768) in 148s
```

### 2. Choose the detector on validation, freeze it

```bash
python references/detect.py select --roles roles --groups groups.json
```

- **Joint state of a window:** each channel's 768-d embedding, L2-normalised; a channel
  group's channels concatenated; optionally PCA, fitted on the library's windows.
- **Window score:** mean distance to the k nearest library windows, either any of them
  (`match any`) or only those at the same position in their segment (`match position`,
  meaningful when segments are aligned on an event). **Segment score:** its worst window.
- **Selection:** every embedded window size × channel group (`--groups`, a JSON
  `{"name": [channels]}`; default one group of every channel) × PCA {16, 32, 64, none} ×
  k {1, 3, 5, 10} × match, by validation AUROC (normal against every fault).
- **Threshold:** 5% false alarms on **validation's normal segments**, data the library has
  not seen. Thresholds on the library's own leave-one-out scores come out too high.
- Frozen in `eval_out/settings.json`; nothing after this changes it.

**Expect** (the sample, with a `groups.json` of `screwdriver`, `screwdriver+tool` and `all`):

```
library 32 segments, validation 19; windows [1024, 512, 256]; 192 settings tried
  window  1024  screwdriver+tool     best AUROC 0.795  (PCA 16, k 1)
  window   256  screwdriver          best AUROC 0.807  (PCA 16, k 1, match position)
chosen and frozen: window 256, channels screwdriver, PCA 16, k 1, match position (validation AUROC 0.807); threshold 1.0483 = 5% false alarms on validation's normal segments
```

With 11 normal and 8 faulty validation segments, these numbers show the mechanics, not the
detector: a 5% false-alarm threshold on 11 normals is set by one segment. For real numbers
(105 validation segments, 443 in all), see the
[AURSAD quickstart](https://github.com/archetypeai/omega-encoder-example-aursad-quickstart#results-and-they-reproduce).

### 3. Test once, deliver, in batch at the frozen window

```bash
python references/embed_batch.py --roles roles --role test delivery --window frozen
python references/detect.py test --roles roles
python references/detect.py deliver --roles roles
```

**Expect** (the sample, production 2026-12-07): test 0 of 8 faults caught, AUROC 0.635, no
false alarms; delivery 1 of 5 caught, AUROC 0.917. Small samples; in the quickstart, missing screws are caught 93–100%
and damaged screws and extra components mostly missed.

### 4. Serve it, one segment per query

```bash
python references/serve.py --roles roles             # the delivery, in time order
python references/detect.py deliver --roles roles --source serving
```

A serving deployment of the frozen window's package, a session with `values` set to the
frozen window, and one `/query` per segment, scored at once and checked against the batch
embeddings of the same segments. The session and deployment are ended however the run ends.

**Expect** (the sample's delivery, 17 segments at window 256; production, 2026-12-07):

```
serving deployment dpl_… of pkg_… ready                          (~4 s)
serving session ses_… with values window_size=256, step_size=256: running
17 delivery segments served in 17 queries, window 256 (4 per segment); 1 alarm(s)
  latency per query: median 606 ms, p95 623 ms, max 630 ms
  against batch: embeddings cosine min 1.000000 over 816 window-channels; alarm identical in 17/17; score max relative difference 1.3e-06
```

`detect.py deliver --source serving` then prints the batch delivery's table, number for number.

### 5. Clean up

```bash
python references/cleanup.py           # what would be deleted, and any serving deployment still up
python references/cleanup.py --yes
```

Sessions → deployments → packages → blueprints → project: a deployment must go before its
package and a package before its blueprint, or the delete is a 409. Uploaded files are kept.

## Verified platform behavior

| behavior | what to do |
|---|---|
| A batch session's `/results` is **paged at 100** items, one per input file | follow `next_cursor` (pass it back as `after`) |
| Right after `completed`, `/results` can briefly be **partial** | re-fetch until the window count is what the files imply |
| A session, batch or serving, **takes `values`** for itself only (batch since December 2026; it used to be a 422). A key the blueprint doesn't declare is a 422 (`invalid_session_values`) | batch: set window and step on the blueprint copy (`overrides.values`), so every file runs at the same ones. Serving: one deployment serves any window, a session per window size |
| A query **shorter than the session's window** answers **500** `agent_failed`, "the graph produced no output for this request" (a 503 "deployment could not be reached" until November 2026) | send whole windows; make segments a multiple of every window you'll try |
| Rows past the last whole window are **dropped** | the same: whole windows |
| Serving channels are **`channel_<i>`**, in the order sent | map them back with your channel list |
| A serving session **closes after 30 idle minutes** (default `idle_timeout_secs: 1800`); an idle serving deployment can be stopped by the platform too | reopen a session, or a deployment; end both when done |
| Serving deployment ready in **~5 s**; a 1,024-row, 12-channel query answered in **~0.6 s** at window 1,024 or 256 (2026-12-07; 1.3–2.1 s at window 256 on 2026-11-12), with the deployment's load | |
| Batch: **~2–2.5 min** a session, whether 20 files or 150 | |
| A file id **is its file name**; uploading a name again replaces it | distinct names (the data-prep skill's are) |

## Pitfalls

- **Choosing on validation, then re-choosing after the test.** The test number is only honest
  once. The AURSAD quickstart's chosen setting (window 256, k 1, no PCA) won validation but its
  threshold let 13% false alarms through on test against the 5% target: reported, not re-tuned.
- **A flexible setting on a small validation set** (k 1, no PCA, 45 anomalies) wins partly by
  luck. Prefer more validation data to a wider grid.
- **Matching batch windows by start time across overlapping files** silently swaps windows
  between files. The data-prep preflight checks it; don't skip it.
- **Leaving a serving deployment up.** It holds a worker. `serve.py` ends it in a `finally`;
  `cleanup.py` names any still up.

## Local Setup

```bash
cd skills/atai-omega-encoder-agent/references
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # archetypeai (26.12.7.0 or later), numpy, pandas
cp .env.example .env                     # ATAI_API_KEY, ATAI_API_ENDPOINT
```

Run the tests (offline: no key, no network; the client is faked):

```bash
pip install pytest
pytest skills/atai-omega-encoder-agent/tests/ -v
```

They check the kNN against brute force, that `select` picks the separating window and sets a
threshold on validation's normals, that batch outputs map back to files by start time (and fail
loudly when a window is missing), the serving query and answer shapes, the endpoint
normalisation, the client's tag and credentials, and the session bodies.

`tests/test_http_contract.py` sends the calls in the endpoint table as plain HTTP, no client,
on a live deployment, and checks both output schemas, the paged results, that a session
refuses an undeclared value, serving against batch, and the refusal of a short query; it cleans up after
itself:

```bash
ATAI_LIVE=1 pytest skills/atai-omega-encoder-agent/tests/test_http_contract.py -v -s
```

## File Layout

```
atai-omega-encoder-agent/
├── SKILL.md
├── references/
│   ├── atai_api.py          # the calls, on the official client: packages, deployments, sessions, polling
│   ├── embed_batch.py       # Steps 1 and 3: batch embeddings per role and window
│   ├── detect.py            # Steps 2-4: the kNN detector; select, test, deliver
│   ├── serve.py             # Step 4: serving, one segment per query, checked against batch
│   ├── cleanup.py           # Step 5
│   ├── requirements.txt
│   └── .env.example
└── tests/
    ├── test_references.py   # offline
    └── test_http_contract.py   # live: the HTTP calls as documented (ATAI_LIVE=1)
```

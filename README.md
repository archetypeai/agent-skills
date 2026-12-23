# Archetype AI Agent Skills

[![skills.sh](https://www.skills.sh/b/archetypeai/agent-skills)](https://www.skills.sh/archetypeai/agent-skills)

Agent skills for building applications with [Archetype AI's Newton](https://www.archetypeai.io/) — a real-time sensor intelligence platform that understands physical world data through foundation models.

Inspired by [mongodb/agent-skills](https://github.com/mongodb/agent-skills).

## Skills

Five groups: **Agents** run a maintained pipeline server-side over the Agents API, **Models** call Newton directly on `/api/lens/query` and leave the orchestration to you, **Fine-tuning** adapts a Newton model to your own data, **Integrations** pair a Newton model with a third-party model, and **Design** covers the demo front-end.

### Agents

Managed end-to-end pipelines — upload an input, run a platform blueprint, poll, download the output. No model to host. The sensor agents differ by **what you already have labelled**: every regime (OSM), a handful of examples of one named fault (RED), nothing but normal operation (AD), or nothing at all: what is unusual (Label-Free AD), or which operating states there are (State Discovery). OSM, RED and AD can also be **fitted to your own data** on the platform (Optimizations → promote → Evals → a package, deployed in batch or for serving), each with its data-prep skill in front.

| Skill | Description |
|-------|-------------|
| [atai-operational-state-monitoring-agent](skills/atai-operational-state-monitoring-agent/) | Run the OSM agent over the Agents API, two paths. **Path 1:** run the platform's demo blueprint `playground-osm-drilling` (a Volve six-state classifier + windowing already pinned): copy it into a project, package it, deploy it in batch, run a session per input CSV, and download per-window state predictions and embeddings. **Path 2:** build an agent on your own labelled data — fit and score settings with the Optimizations API, promote the best trial to a blueprint, test it once with the Evals API, package it and deliver it in batch sessions, score the delivery, serve it a window per query from a serving deployment's session, checked against the delivery, and draw the library's embeddings for a live app — all in one project, on packages, deployments and sessions. Worked example: the [LARCO washing-machine quickstart](https://github.com/archetypeai/operational-state-monitoring-agent-example-larco-quickstart) |
| [atai-operational-state-monitoring-agent-data-prep](skills/atai-operational-state-monitoring-agent-data-prep/) | Turn labelled sensor recordings into the role files the OSM platform accepts — exact sample grid split at gaps, a check that the sensor can tell the states apart, a group-aware split, library-only z-score, one training file per state, continuous scored files, held-back delivery labels — and preflight every platform rule before upload. Local, no API key |
| [atai-rare-event-detection-agent](skills/atai-rare-event-detection-agent/) | Run the Rare Event Detection agent over the Agents API, two paths. **Path 1:** run the platform's demo blueprint `playground-red` (a pump-breakdown nearest-prototype classifier + windowing already pinned): copy it into a project, package it, deploy it in batch, run a session per input CSV, and download per-window rare-event predictions and embeddings. **Path 2:** build an agent on your own labelled incidents — fit one prototype per class and choose the window and distance with the Optimizations API, promote the best trial, test it once with the Evals API, package it and deliver it in batch sessions, score each incident (caught, how soon) and the false alarms, serve it a window per query from a serving deployment's session, checked against the delivery, and draw the training windows' embeddings for a live app — all in one project, on packages, deployments and sessions. Worked example: the [pump quickstart](https://github.com/archetypeai/rare-event-detection-agent-example-pump-quickstart) |
| [atai-rare-event-detection-agent-data-prep](skills/atai-rare-event-detection-agent-data-prep/) | Turn one labelled recording into the role files the RED platform accepts — exact sample grid, labels mapped to a background and named event classes, numbered incidents, a check that the incidents and channels can make an agent (incident length against window size, channels that go dark during events, zero-saturation, separation that carries over to held-out incidents), build-time-only z-score, one training file per class piece, scored files around each incident with no row shared, held-back delivery labels — and preflight every rule before upload. Local, no API key |
| [atai-anomaly-discovery-agent](skills/atai-anomaly-discovery-agent/) | Run the Anomaly Discovery agent over the Agents API, two paths. **Path 1:** copy the platform's demo blueprint `playground-ad` into a project (fitted LOF detector + threshold already pinned), package it, deploy it in batch, run a session per input CSV, and download a per-window anomaly score and embeddings. **Path 2:** build a detector on your own data — fit it on normal-only recordings and choose its settings with the Optimizations API, promote the best trial, set its threshold for a false-alarm budget (N false alarms a week or a day) on known-normal data, test it once with the Evals API, package it and deliver it in batch sessions, score detection, delay and false alarms and check the budget held, and serve it a window per query from a serving deployment's session, checked against the delivery — all in one project, on packages, deployments and sessions. For assets with **no fault history**: fitted on normal data only, so everything it flags is something it was never shown. Worked example: the [Tennessee Eastman quickstart](https://github.com/archetypeai/anomaly-discovery-agent-example-tep-quickstart) |
| [atai-anomaly-discovery-agent-data-prep](skills/atai-anomaly-discovery-agent-data-prep/) | Turn normal-operation recordings (plus a few labelled incidents) into the role files the AD platform accepts — exact sample grid split at gaps, a check that the normal-only library is a trustworthy baseline (purity, stability, agreement, enough windows for the detector), library-only z-score, scored files that join recordings with a gap the platform rejects, held-back delivery labels, a calibration file — and preflight every rule before upload. Local, no API key |
| [atai-label-free-anomaly-discovery-agent](skills/atai-label-free-anomaly-discovery-agent/) | Run the Label-Free Anomaly Discovery agent (the `od` blueprint) in batch on **Agent Lifecycle 2.0** — copy `od` into a project with your columns and window, package it, deploy it in batch, and open one session per CSV file. `od` fits a Local Outlier Factor detector on each file's own windows (Omega 1.5 embeddings + per-channel statistics) and returns a score and a label per window: **no reference data, no labels, nothing trained ahead of time**. For a batch of unlabeled data and the question "what in here is unusual, and when?" Includes turning scores into reviewable episodes, a review budget (episodes a week) applied in post-processing or pinned in the agent as `od`'s `contamination`, and grading against maintenance records when they exist. Batch only; on production as of 2026-11. Worked example: the [MetroPT-3 quickstart](https://github.com/archetypeai/label-free-anomaly-discovery-agent-example-metropt-quickstart) |
| [atai-label-free-anomaly-discovery-agent-data-prep](skills/atai-label-free-anomaly-discovery-agent-data-prep/) | Turn raw, unlabeled sensor CSVs into the files `od` reads — check the raw data (cadence, gaps, missing values, constant channels, frozen-logger stretches), an exact sample grid with gaps kept, frozen stretches cut, the analog channels kept, files cut by span or date — and check each against `od`'s rules and what LOF needs (enough gap-free windows, few lost to gaps, anomalies short enough to stay a minority, a window inside Omega's range). Local, no API key |
| [atai-state-discovery-agent](skills/atai-state-discovery-agent/) | Run the State Discovery agent (the `sd` blueprint) in batch on **Agent Lifecycle 2.0** — copy `sd` into a project with your columns and window, package it, deploy it in batch, and open **one session over all your files together**. `sd` groups the windows' Omega 1.5 embeddings into recurring operating states and returns a state id per window, the same id meaning the same state in every file: **no labels, no reference data, nothing to train**. For unlabeled recordings and the question "what was this machine doing?" Includes describing what sets each state apart so it can be named, a map of the embeddings by state, and comparing with labels, and with simple clustering, when labels exist. Batch only; verified on dev as of 2026-12 |
| [atai-state-discovery-agent-data-prep](skills/atai-state-discovery-agent-data-prep/) | Turn raw sensor recordings into the files `sd` reads together — check each recording (cadence, clock jitter, gaps, missing values, stretches where nothing changes) and whether they are comparable, an exact sample grid with gaps kept, one file per recording with the same channels, labels held back — and check the set against `sd`'s rules (valid windows, embedding memory, size of the fit, files that can be told apart by time). Local, no API key |
| [atai-interpretation-agent](skills/atai-interpretation-agent/) | Explain a detection in words with the **Interpretation Agent** (the `interpretation-agent` blueprint) on Agent Lifecycle 2.0: copy it into a project, package it, deploy it for **serving**, and send one query per flagged window — the window, the predicted state, and its context (what each channel measures and what each command drives, what each state means, a normal reference window of the same equipment). Get back a few sentences with figures measured against the reference, in 1–6 s. Covers the request schema and its rules (checked locally before sending), building the context that makes answers useful, choosing which detections to send, how answers change as context is added, known failure modes, and cleanup. Pairs with the detection agents above. **On production.** Worked examples: the [air-handling unit quickstart](https://github.com/archetypeai/interpretation-agent-example-ctu-ahu-quickstart) and the [MetroPT-3 quickstart](https://github.com/archetypeai/interpretation-agent-example-metropt-quickstart) |
| [atai-omega-encoder-agent](skills/atai-omega-encoder-agent/) | Get Omega 1.5 embeddings from the **Omega Encoder agent** (the canonical `omega-embeddings` blueprint) through Agent Lifecycle 2.0 with a developer key, and build your own detector on them. **Batch:** a blueprint copy per window size (window and step set at copy time), a package, a batch deployment, a session per role; outputs paged and matched back to files. **Serving:** a serving deployment, a session whose `values` set the window, one segment per `/query`, checked against batch. **Detector:** client-side kNN on joint states, the window, channels, PCA, k and window matching chosen on validation, the threshold at a false-alarm rate on held-out normal data, tested once, delivered. Verified on production. Worked example: the [AURSAD screwdriving quickstart](https://github.com/archetypeai/omega-encoder-example-aursad-quickstart) |
| [atai-omega-encoder-agent-data-prep](skills/atai-omega-encoder-agent-data-prep/) | Turn recordings of a repeated operation into the role files the Omega Encoder agent embeds: one fixed-length segment per operation, aligned on the event that starts it, on an exact grid (gaps dropped, never interpolated), library-only z-score, `timestamp` + channels only, a whole number of windows at every window size you'll try, no two files' time ranges overlapping, labels held back, and a preflight of every rule. Local, no API key |
| [atai-manual-generation-agent](skills/atai-manual-generation-agent/) | Run the Manual Generation (MGA) agent over the Agents API on **Agent Lifecycle 2.0** — copy the canonical `mga` blueprint into a project with your prompt and token budget, package it, and run a batch session per procedure video, or deploy it for serving and send a video per query. Get back an ordered, timestamped manual with each step traceable to a time range in the source. Zero-shot: nothing to fit. Verified on production. Worked example: the [tire-change example](https://github.com/archetypeai/manual-generation-agent-example) |
| [atai-task-verification-agent](skills/atai-task-verification-agent/) | Run the Task Verification (TVA) agent over the Agents API on **Agent Lifecycle 2.0** — copy the canonical `tva` blueprint into a project with your frame count and token budget, package it, and run a batch session per recording **and** its reference procedure (an SOP), or deploy it for serving and send a recording per query. Get back a per-step PASSED / FAILED / MISSING verdict with a timestamp and a reason. The SOP travels with each session, so one deployment serves every procedure. A skipped step whose part stays on screen can come back PASSED: review those. Verified on production. Worked example: the [assembly verification example](https://github.com/archetypeai/task-verification-agent-example) |
| [atai-custom-agent](skills/atai-custom-agent/) | Build your **own** agent on Agent Lifecycle 2.0: write a blueprint YAML that wires the platform's existing agent nodes (Omega encoder, windowing and validation, channel features, anomaly / classifier heads, Newton C 2.6 / Fusion over video), check it offline against the production node registry, create it in a project, pin its values on a copy, package it, and run it in batch sessions or from a serving deployment. When the graph has a head to fit and you have labelled data, choose its settings with the Optimizations API, promote the best trial and test it once with the Evals API. Needs a **Developer or Admin** key. Four worked blueprints (embeddings + statistics, a video summary in batch and serving, a trainable AD detector), all verified on production |
| [atai-edge-package](skills/atai-edge-package/) | Run an agent **on your own device**: build it on the platform as an encrypted Docker image (an edge package, sealed to your age public key), download and sha256-check it, `docker load`, and `docker run` it with the private key — offline, no API key on the device. Omega Encoder and Anomaly Discovery on CPU or GPU (Mac, Raspberry Pi 5, DGX Spark, Jetson Thor); Newton Fusion, TVA and MGA on GPU. Covers arch and flavor per device, keys, transports (HTTP, file, WebSocket, MQTT), build-time settings, GPU memory on unified-memory devices, and the errors, through the `edge-package-example` repo's scripts |

### Models

**Direct Query API** — one stateless `POST /api/lens/query` per request, for when you want control over the pipeline or the raw vectors to build on. Pick the model by the data: numeric time-series (sensor CSVs) → `atai-newton-omega-model`, after `atai-newton-omega-model-data-prep`; text, images or video → `atai-newton-fusion-model`.

| Skill | Description |
|-------|-------------|
| [atai-newton-omega-model-data-prep](skills/atai-newton-omega-model-data-prep/) | Clean, split, and featurize multivariate time-series data before the Omega model on the Direct Query API — gap-aware blocking + imputation, out-of-time train/test split, and joint-state (X, y) featurization |
| [atai-newton-omega-model](skills/atai-newton-omega-model/) | Get time-series embeddings from the Omega encoder (`OmegaEncoder::omega_embeddings_1_4`) over the Direct Query API (`/api/lens/query`) — one stateless call per channel, fanned out in parallel — for client-side KNN classification, anomaly scoring, and similarity search |
| [atai-newton-fusion-model](skills/atai-newton-fusion-model/) | Call the Newton C 2.6 fusion model on `/api/lens/query` with text, image, or video in one stateless POST — the first C checkpoint to reason over video frames via the Direct Query API |

**Inference API** — platform-hosted models by name on `/api/inference/*`. During the move from the Direct Query API, these sit next to the Direct Query skills above; each says when to use the other. Pick the model by the data, so look in the data folder first: numeric time-series (sensor CSVs) → `atai-newton-omega-inference-api`, after `atai-newton-omega-model-data-prep`; text, images or video → `atai-newton-fusion-inference-api`; radio recordings (IQ, SigMF, spectrograms) → `atai-newton-omegarf-inference-api`, after `atai-newton-omegarf-data-prep`; a folder with both → both skills. As of November 15, 2026, some inputs still need the Direct Query API: see the [current limitations](https://docs.archetypeai.app/api-reference/inference/migrate-from-direct-query#current-limitations).

| Skill | Description |
|-------|-------------|
| [atai-newton-omega-inference-api](skills/atai-newton-omega-inference-api/) | Get time-series embeddings from Newton Omega 1.5 (`omega-embedding`) on the Inference API — a session per window length (16–1024), all channels in one query — for client-side KNN classification, anomaly scoring, and similarity search. Shares `atai-newton-omega-model-data-prep` and the bearing sample data with the Direct Query skill |
| [atai-newton-fusion-inference-api](skills/atai-newton-fusion-inference-api/) | Call Newton C 2.6 (`newton-c-2.6`) or Newton Fusion 1.0 (`newton-fusion-1.0`) on the Inference API with text, an image or a short video — on `/query`, OpenAI Chat Completions or OpenAI Responses — with media inline (no uploads), 224 px / 16-frame input, the ~60 s query limit, and Fusion's reasoning. Shares the sample assets with `atai-newton-fusion-model` |
| [atai-newton-omegarf-data-prep](skills/atai-newton-omegarf-data-prep/) | Turn raw RF recordings into OmegaRF events, locally — SigMF (and the real sample type when the extension lies), the event form that fits 8,192 values (IQ slice, spectrum, spectrogram), narrowband switch-on detection, centring a hopping burst on its channel and cropping the band, keeping channel and level from leaking the answer, dropping repeated captures, roles by capture and recording order, 16-bit storage, and two read-only preflights |
| [atai-newton-omegarf-inference-api](skills/atai-newton-omegarf-inference-api/) | Embed RF events with OmegaRF 1.0 (`newton-omegarf:1.0-large`) on `POST /api/inference/signals/embeddings` — labelled axes, 8,192 values an event, 32 events and 2 MiB a request, readouts, a resumable cache — and fit a small classifier checked against a baseline and a level-only reference. Ships 360 WIDEFT bursts from 12 devices |

### Fine-tuning

Train on your own labelled data: LoRA for Newton C, a classification head for Omega.

| Skill | Description |
|-------|-------------|
| [atai-newton-c-fine-tuning](skills/atai-newton-c-fine-tuning/) | LoRA-fine-tune Newton C 2.5.1-8b (the only Newton model fine-tunable on production) on labelled video clips with the `/fine-tuning` API, serve the checkpoint through a batch `activity-detection` job on the **`worker.checkpoint` port** (`config.checkpoint_id` is silently ignored), and compare against the base model closed-set and open-ended (LLM-judged against the label set). Covers the two data formats, multipart JSONL upload, the create body, statuses and checkpoints, cursor pagination, and what to expect (~3 h, fixed 1,024 steps). Developer key. Worked example: [fine-tuning-example-newton-c](https://github.com/archetypeai/fine-tuning-example-newton-c) |
| [atai-newton-omega-fine-tuning](skills/atai-newton-omega-fine-tuning/) | Fine-tune a classification **head** on frozen Newton Omega 1.5 embeddings of labelled sensor CSVs with the `/fine-tuning` API (the encoder's weights don't change), run it on new recordings in a `machine-state-classification` batch job (head on `worker.fine_tune_checkpoint`, `worker.n_shots` still required, same window as training), and score it. Covers the `n_shot` CSV format, the reader window, checkpoints (best = highest step; a lone 0.33 checkpoint means the head never learned), how much data a head needs vs KNN, and the `knn` method's status on production. Worked example: [fine-tuning-example-newton-omega](https://github.com/archetypeai/fine-tuning-example-newton-omega) |

### Integrations

Newton paired with a third-party model: Newton does the sensing, the other model reasons over what Newton found.

| Skill | Description |
|-------|-------------|
| [atai-newton-omega-nvidia-nemotron](skills/atai-newton-omega-nvidia-nemotron/) | Omega senses, NVIDIA Nemotron explains — Omega embeddings + client-side KNN decide the state of a sensor window, and Nemotron (NVIDIA hosted API) turns the verdict and window statistics into a validated fault brief or operator actions. Covers NVIDIA key types, model retirement, turning Nemotron 3's reasoning off, JSON-only prompts, and caching |

### Design

| Skill | Description |
|-------|-------------|
| [atai-design-system](skills/atai-design-system/) | Build a Newton demo front-end with the Archetype AI Design System — scaffold via the `ds` CLI (`@archetypeai/ds-cli`) and compose the published Svelte 5 primitives + OKLCH tokens (`@archetypeai/ds-{lib-tokens,ui-svelte-console,ui-svelte-labs}`) instead of hand-rolling UI |

More skills are in review and will be added as they land.

## Building with the Design System

When starting a new demo front-end, don't hand-roll the UI — scaffold with the [atai-design-system](skills/atai-design-system/) skill and build on top of what it generates. The `ds` CLI stands up a SvelteKit + Tailwind v4 project wired to the published Archetype AI Design System packages (branded tokens, fonts, and Svelte 5 primitives), and writes an agent config (`CLAUDE.md`/`AGENTS.md` + `ds-manifest.json`) that documents every available component, its usage recipes, and variant axes.

Use that scaffolded project as the baseline for your demo: the tokens, brand styling, and component library are already in place, so you can focus on the Newton integration (fusion or Omega calls via the model skills) and the demo-specific views.

## Example apps

End-to-end demos built on these skills, on the Direct Query API (SvelteKit unless noted):

| Demo | Skills | What it demonstrates |
|------|--------|----------------------|
| [Traffic Monitor](https://github.com/archetypeai/archetypeai-traffic-demo) | `atai-newton-fusion-model` | Live Caltrans CCTV feed → C 2.6 vision. Samples a short burst of frames per interval and sends it as one multi-frame Direct Query API clip to reason over traffic flow, incidents, and conditions. |
| [Wildfire Watch](https://github.com/archetypeai/archetypeai-wildfire-demo) | `atai-newton-fusion-model` | 1,200+ ALERTCalifornia cameras → C 2.6 vision. Per-camera smoke/fire/haze detection, a zone scan that batches frames per query, and text-only zone Q&A. |
| [Earthquake monitor](https://github.com/archetypeai/archetypeai-earthquake-demo) | `atai-newton-fusion-model` | Live USGS feed → C 2.6 **text reasoning**. Formats the current quakes as structured text and asks Newton (one stateless query) to surface aftershock sequences, spatial clustering, and ranked regional risk — alongside an interactive world map. |
| [SWaT water treatment](https://github.com/archetypeai/archetypeai-swat-demo-direct-query) | `atai-newton-omega-model` + `atai-newton-fusion-model` | Six-stage plant anomaly detection: Omega per-channel embeddings + client-side KNN, plus C 2.6 text reasoning for operator action suggestions. |
| [Wind turbine monitor](https://github.com/archetypeai/archetypeai-wind-turbine-demo) (Python/Flask) | `atai-newton-omega-model` + `atai-newton-omega-model-data-prep` | Penmanshiel wind-farm SCADA anomaly detection: Omega per-channel embeddings + local KNN against a leakage-free n-shot library precomputed offline. Replays 3 months of telemetry and detects a real frequency-converter fault on one turbine against its healthy peer. |
| [SWaT × NVIDIA Nemotron](https://github.com/archetypeai/archetypeai-swat-demo-nemotron) | `atai-newton-omega-model` + `atai-newton-omega-nvidia-nemotron` | The SWaT demo with NVIDIA Nemotron in place of C 2.6 for operator suggestions: Nemotron returns upstream / local / downstream action cards as JSON, checked in code against the plant topology and each stage's equipment, cached per anomaly set. |
| [Wind turbine × NVIDIA Nemotron](https://github.com/archetypeai/archetypeai-wind-turbine-demo-nemotron) (Python/Flask) | `atai-newton-omega-model` + `atai-newton-omega-nvidia-nemotron` | The Penmanshiel demo plus NVIDIA Nemotron fault briefs: when Omega flags a turbine, Nemotron compares the window with the healthy peer over the same hours and returns what changed, the likely cause and what to check. |
| [Drilling state monitor](https://github.com/archetypeai/archetypeai-drilling-demo) | `atai-newton-omega-model` + `atai-newton-omega-model-data-prep` | Equinor Volve North Sea well SCADA: per-channel Omega embeddings + local KNN classify each window as drilling / not-drilling, against a leakage-free n-shot library precomputed offline from held-out reference wells. Replays real well telemetry with live accuracy vs ACTC ground truth. |
| [Grid monitor](https://github.com/archetypeai/archetypeai-grid-demo) | `atai-newton-fusion-model` | Live CAISO power-grid feed → C 2.6 **text reasoning**. Formats 5-minute demand/supply data as structured text and asks Newton (one stateless query) about duck-curve dynamics, evening ramp, renewable share, and grid-stress risk, with supply/demand charts. |
| [WiFi occupancy monitor](https://github.com/archetypeai/archetypeai-wifi-demo) | `atai-newton-fusion-model` | Residential gateway WiFi telemetry → C 2.6 **text reasoning**. Sends an anonymized 15-minute per-device flow/byte/protocol snapshot as JSON via one stateless query; Newton infers home occupancy (OCCUPIED … EMPTY) from traffic patterns alone — no device-type labels, no online flag. |

On the Inference API, with `atai-newton-omega-inference-api` (each repo's MIGRATION.md compares it with the Direct Query version). To add NVIDIA Nemotron to one of these, use `atai-newton-omega-nvidia-nemotron`, which runs its Omega side the same way:

| Demo | Skills | What it demonstrates |
|------|--------|----------------------|
| [Wind turbine monitor (Omega 1.5)](https://github.com/archetypeai/archetypeai-wind-turbine-demo-inference-api) | `atai-newton-omega-inference-api` + `atai-newton-omega-model-data-prep` | The Penmanshiel demo on Omega 1.5: one session at a 128-sample window, all channels per query, KNN against a library from other turbines. Catches the frequency-converter fault with no alert on the healthy peer. |
| [SWaT water treatment (Omega 1.5)](https://github.com/archetypeai/archetypeai-swat-demo-inference-api) | `atai-newton-omega-inference-api` + `atai-newton-fusion-inference-api` | Six-stage plant: one Omega 1.5 query per stage instead of one per sensor (6 instead of 40 per window), plus C 2.6 operator suggestions from the server. No false alarms on held-out normal data. |
| [Drilling state monitor (Omega 1.5)](https://github.com/archetypeai/archetypeai-drilling-demo-inference-api) | `atai-newton-omega-inference-api` + `atai-newton-omega-model-data-prep` | Volve well logs: one Omega 1.5 query per 9-channel window, 0.3 s instead of 1–3 s. Accuracy on 8 held-out wells rises from 89% to 95%. |

RF, with `atai-newton-omegarf-inference-api` + `atai-newton-omegarf-data-prep` (staged quickstarts: data preflight, prepare, event preflight, embed, select on the library, test once):

| Demo | Skills | What it demonstrates |
|------|--------|----------------------|
| [Device fingerprinting (OmegaRF)](https://github.com/archetypeai/archetypeai-device-fingerprint-demo-inference-api) | `atai-newton-omegarf-inference-api` + `atai-newton-omegarf-data-prep` | WIDEFT, 147 Bluetooth and WiFi devices: which device sent this burst, from its switch-on. 79.8% on held-out bursts against 64.5% for the same numbers without OmegaRF (chance 0.7%). |
| [Drone detection (OmegaRF)](https://github.com/archetypeai/archetypeai-drone-demo-inference-api) | `atai-newton-omegarf-inference-api` + `atai-newton-omegarf-data-prep` | DroneRF: is a drone there, which one, doing what, from 9.8 ms spectrograms; one set of embeddings for all three questions. 100% / 78.7% / 53.2% against 100% / 74.1% / 43.5% without OmegaRF. |

## Agent examples

The agent lifecycle end to end on real data, over the Agents API (Python scripts, one per stage):

| Example | Skills | What it demonstrates |
|---------|--------|----------------------|
| [LARCO washing-machine quickstart](https://github.com/archetypeai/operational-state-monitoring-agent-example-larco-quickstart) | `atai-operational-state-monitoring-agent` + `atai-operational-state-monitoring-agent-data-prep` | LARCO washing-machine vibration (9 channels, 200 Hz) → an OSM agent fitted on the platform: an Optimizations search over windowing and kNN settings, the best trial promoted to a blueprint, one Evals test, then a package delivered in batch sessions to a second machine and scored against its held-back labels (fill / wash / spin / drain), and the same package deployed for serving, a window per query, and checked against the delivery (Agent Lifecycle 2.0). Test macro-F1 0.86, delivery 0.77. |
| [NPPAD nuclear-plant quickstart](https://github.com/archetypeai/operational-state-monitoring-agent-example-nppad-quickstart) | `atai-operational-state-monitoring-agent` + `atai-operational-state-monitoring-agent-data-prep` | A pressurized water reactor's control-room data (NPPAD, simulated: 12 channels every 10 s, 1,193 accident runs) → an OSM agent that names the accident in progress, one of 10 types, in its first 30 minutes: an Optimizations search, the best trial promoted to a blueprint, one Evals test on runs it has never seen, a package delivered in batch sessions over more runs and scored against their held-back labels, then the same package deployed for serving, a window per query, and checked against the delivery (Agent Lifecycle 2.0), with a live app. Test macro-F1 0.756, delivery 0.787; served identical to batch in 1,318 of 1,318 windows. Runs on the free trial. |
| [TEP chemical-plant quickstart](https://github.com/archetypeai/anomaly-discovery-agent-example-tep-quickstart) | `atai-anomaly-discovery-agent` | Tennessee Eastman Process (33 process variables, a sample every 3 minutes) → an AD agent fitted on **normal operation only**: an Optimizations search, the best trial promoted to a blueprint, its threshold set for a false-alarm budget on normal runs it has never seen, one Evals test on faults it has never seen, a package delivered in batch sessions over 84 more plant runs and scored against their held-back labels, then the same package deployed for serving, a window per query, and checked against the delivery (Agent Lifecycle 2.0: projects, packages, deployments, sessions). Test anomaly F1 0.88; delivery at 1 false alarm a week: 80% of fault windows flagged, every detectable fault type caught in every run, AUROC 0.90, and the budget held (1 false alarm in 27.7 days). |
| [MetroPT-3 air-compressor quickstart](https://github.com/archetypeai/label-free-anomaly-discovery-agent-example-metropt-quickstart) | `atai-label-free-anomaly-discovery-agent` + `atai-label-free-anomaly-discovery-agent-data-prep` | A metro train's air compressor (MetroPT-3, 7 sensors every 10 s) → the Label-Free Anomaly Discovery agent (`od`) in batch, with **no labels and no reference period**: one session per three-week file (Agent Lifecycle 2.0), the flagged hours turned into episodes described from the sensors, then graded against the operator's maintenance reports. Both reported leaks found, one 13 hours before the report (AUROC 0.997 and 0.974); a review budget of one episode a week still lists both. Pinned in the agent as `contamination` and checked on the next three weeks, the budget was not held (1.67 a week). |
| [Water-pump quickstart](https://github.com/archetypeai/rare-event-detection-agent-example-pump-quickstart) | `atai-rare-event-detection-agent` | A water pump's sensors (10 of 52 channels, a reading a minute, five months with seven breakdowns) → a RED agent fitted on the platform from **two labelled breakdowns**: an Optimizations search over the distance metric, the best trial promoted to a blueprint, one Evals test on four breakdowns it has never seen, a package delivered in batch sessions over two of them with their labels held back, then the same package deployed for serving, a window per query, and checked against the delivery (Agent Lifecycle 2.0). Test: 3 of 4 breakdowns caught, fault F1 0.97, 1.3% false alarms; delivery: 2 of 2 caught. |
| [Tire-change manual example](https://github.com/archetypeai/manual-generation-agent-example) | `atai-manual-generation-agent` | A 173 s tire-change video (CrossTask, 11 annotated reference steps) → an ordered, timestamped manual from the MGA agent, with **nothing to fit**: a copy of `mga` with the prompt and token budget set on it, a package run as a batch session, then the same package deployed for serving, the video sent as one query (Agent Lifecycle 2.0). Batch: 16 steps, all 11 reference steps found, 7 of 11 at IoU ≥ 0.5; serving: 15 steps, 9 of 11 found. |
| [Assembly verification example](https://github.com/archetypeai/task-verification-agent-example) | `atai-task-verification-agent` | Twelve recordings of a three-step o-ring cap assembly, some with a step skipped, and the procedure as a text SOP → a PASSED / FAILED / MISSING verdict per step from the TVA agent, with **nothing to fit**: a copy of `tva` with the frame count and token budget set on it, a package run as a batch session per recording, then the same package deployed for serving, a recording per query (Agent Lifecycle 2.0). Every clip's verdicts shown: 28 of 36 steps right in batch and in serving; the skipped wrench caught 3 of 3, the skipped o-ring (still on screen) passed 5 of 6 in batch. |
| [AURSAD screwdriving quickstart](https://github.com/archetypeai/omega-encoder-example-aursad-quickstart) | `atai-omega-encoder-agent` + `atai-omega-encoder-agent-data-prep` | A UR3e robot's screwdriver (12 channels, 100 Hz; normal tightenings, damaged and missing screws, extra components) → Omega embeddings from the Omega Encoder agent in **batch** at windows 1,024, 512 and 256, a kNN detector chosen on validation and frozen (window 256 won), one test, a delivery, then the delivery **served** one tightening per query and checked against batch (alarms identical 90/90), plus a live app. Missing screws caught 93–100% at the frozen threshold; damaged screws and extra components mostly missed; the 256 threshold let 13% false alarms through on test. Developer key only. |

## Quick Start

### Any coding agent (recommended)

Install via the [skills.sh](https://www.skills.sh/) CLI — it detects your coding agents (Claude Code, Cursor, Codex, Copilot, and 20+ others) and installs to the right location for each:

```bash
# Install into the current project
npx skills add archetypeai/agent-skills

# Or install globally (available in all projects)
npx skills add archetypeai/agent-skills -g
```

### Manual (Claude Code)

```bash
# Add as global skills (available in all projects)
cp -r skills/* ~/.claude/skills/

# Or add to a specific project
cp -r skills/* your-project/.claude/skills/
```

### Invoke a Skill

```
# Agents — managed pipelines over the Agents API
/atai-operational-state-monitoring-agent            # Every operating regime, from a full labelled library
/atai-operational-state-monitoring-agent-data-prep  # Labelled recordings -> OSM role files, preflighted
/atai-rare-event-detection-agent                    # One named fault, from a handful of labelled examples
/atai-rare-event-detection-agent-data-prep          # A labelled recording -> RED role files, preflighted
/atai-anomaly-discovery-agent                       # Normal-only fit; per-window anomaly score, no fault history needed
/atai-anomaly-discovery-agent-data-prep             # Normal-operation recordings -> AD role files, preflighted
/atai-label-free-anomaly-discovery-agent            # No labels, no reference: what in this batch is unusual, and when
/atai-label-free-anomaly-discovery-agent-data-prep  # Raw unlabeled CSVs -> files od reads, preflighted
/atai-state-discovery-agent                         # No labels: which operating states are in here, and when
/atai-state-discovery-agent-data-prep               # Raw recordings -> files sd reads together, preflighted
/atai-omega-encoder-agent                           # Omega embeddings from a deployed agent (batch, serving) + your own detector
/atai-omega-encoder-agent-data-prep                 # Recordings of a repeated operation -> role files, preflighted
/atai-manual-generation-agent                       # Procedure video -> ordered, timestamped manual
/atai-task-verification-agent                       # Recording + SOP -> per-step PASSED / FAILED / MISSING
/atai-custom-agent                                  # Your own blueprint from existing agent nodes (Developer or Admin key)

# Models — Direct Query API
/atai-newton-omega-model-data-prep                  # Clean / split / featurize time-series before the Omega model
/atai-newton-omega-model                            # Omega time-series embeddings + client-side KNN via /query
/atai-newton-fusion-model                           # Multimodal (text/image/video) queries on the C 2.6 fusion model

# Models — Inference API
/atai-newton-omega-inference-api                    # Omega 1.5 time-series embeddings + client-side KNN via sessions
/atai-newton-fusion-inference-api                   # C 2.6 / Fusion 1.0 text, image, video on /query, Chat Completions, Responses
/atai-newton-omegarf-data-prep                      # RF recordings -> OmegaRF events: find the burst, centre it, split, preflight
/atai-newton-omegarf-inference-api                  # OmegaRF 1.0 RF embeddings + a small classifier, against a baseline

# Fine-tuning
/atai-newton-c-fine-tuning                          # Fine-tune Newton C on labelled video; base vs fine-tuned, scored
/atai-newton-omega-fine-tuning                      # Fine-tune an Omega head on labelled sensor CSVs; run it in a batch job, scored

# Integrations
/atai-newton-omega-nvidia-nemotron                  # Omega + KNN verdicts explained by NVIDIA Nemotron (fault briefs, operator actions)

# Design
/atai-design-system                                 # Scaffold + build a Newton demo front-end with the Design System
```

## Architecture

Two API surfaces, one per skill family.

**Models — the Direct Query API.** One stateless POST to `/api/lens/query` per request: no session lifecycle, no batch jobs, no SSE plumbing.

```
Text:          POST /api/lens/query ───────────────────────────────► response
Image(s):      Upload file(s) → POST /api/lens/query (file_ids) ────► response
Video (.mp4):  Upload file → POST /api/lens/query + max_frames ─────► response
Video frames:  POST /api/lens/query (frames + query_metadata) ──────► response
```

**Models — the Inference API.** Omega 1.5 through a session that fixes the window length, all channels in one query (`atai-newton-omega-inference-api`); Newton C 2.6 and Fusion 1.0, one stateless POST per request, media inline (`atai-newton-fusion-inference-api`); OmegaRF, one stateless POST per batch of RF events (`atai-newton-omegarf-inference-api`):

```
Omega 1.5: POST /api/inference/sessions (window_size) ──► POST .../sessions/{id}/query per window ──► embeddings ──► local KNN
           POST .../sessions/{id}/cancel when done

Text / video:  POST /api/inference/query (file_ids: ["base64:<mp4>"]) ──────────────► response
Image / video: POST /api/inference/chat/completions or /responses (data URIs) ──────► response

OmegaRF 1.0:   POST /api/inference/signals/embeddings (1-32 events, labelled axes) ─► one 1,024-d vector per event ──► small classifier
```

**Integrations** use the Inference API for the Newton side and call the partner model on its own API — for Nemotron, NVIDIA's hosted `https://integrate.api.nvidia.com/v1/chat/completions`, with its own `NVIDIA_API_KEY`:

```
Omega 1.5: POST /api/inference/sessions/{id}/query per window ──► embeddings ──► local KNN ──► verdict
Nemotron:  verdict + window stats ──► POST chat/completions ──► validated brief
```

**Agents — the Agents API, on Agent Lifecycle 2.0.** Everything lives in a project: you copy a platform blueprint into it, package it, deploy the package, and run sessions on the deployment; the model runs server-side. (Bundles and agent instances, the earlier flow, are gone on production.)

```
Project:  POST /api/projects ────────────────────────────────► prj_…
Copy:     POST /api/agents/blueprints/<key>/copy {project_id} ► blp_…  (your values in overrides)
Package:  POST /api/agents/packages {blueprint_ids} ─────────► pkg_…  (poll until ready)
Deploy:   POST /api/agents/deployments {package_id, kind} ───► dpl_…  (batch, or serving)
Upload:   POST /api/files ───────────────────────────────────► file_id
Run:      POST /api/agents/sessions {deployment_id, connectors} ► ses_… (batch: one run over the files)
Poll:     GET  /api/agents/sessions/<ses_…> | /events  (status, error; there is no /logs)
Collect:  GET  /api/agents/sessions/<ses_…>/results ─────────► ref: /api/files/…/content (a root path)
Serve:    POST /api/agents/sessions {deployment_id} on a serving deployment, then
          POST /api/agents/sessions/<ses_…>/query, a window per query
Clean up: sessions, then the deployment (stop, delete), then the package

Fit (OSM, RED and AD Path 2: your own data):
          POST /api/agents/optimizations ────────────────────► opt_… (trials, scored)
          POST /api/agents/optimizations/<opt_…>/trials/<otr_…>/promote ► blp_…
          POST /api/agents/evals ────────────────────────────► evl_… (the test score)
```

A session can report `completed` before its last output file is fully written: check that an
output reaches its input's end before using it, as the agent skills' runners do.

The reference scripts need **Python 3.11+** (CI tests 3.11, 3.12 and 3.13). The Model and Integration skills are built on the [official Archetype AI python client](https://github.com/archetypeai/python-client) (`pip install archetypeai`), declared in each skill's `references/requirements.txt`. So are the Interpretation, Label-Free AD, State Discovery, Omega Encoder and MGA agent skills. The other agent skills (OSM, RED, AD and TVA) still use a small standard-library HTTP helper of their own, and are moving to the client.

## API Base URL

`ATAI_API_ENDPOINT` can take either form. The Console shows the `/api` form when you create a key:

```
https://platform.u1.archetypeai.app/api     # production (or the bare root, https://platform.u1.archetypeai.app)
https://try.archetypeai.app/api             # free trial (or https://try.archetypeai.app)
```

**Every surface lives under one versionless `/api` prefix** — `/api/agents`, `/api/files`, `/api/lens/query`, `/api/inference` — so a single client serves them all. The reference scripts reduce either form (and a `/v0.5` suffix) to the root and append `/api`, so one `.env` serves every skill here. Code you write should do the same: build `API_BASE` once, dropping a trailing `/` and `/api` and then adding `/api`, and write every path against it. A doubled or missing `/api` returns 404.

```js
const API_BASE = ATAI_API_ENDPOINT.replace(/\/+$/, '').replace(/\/api$/, '') + '/api';
```

**A wrong prefix is the most common way to lose a run, because it says nothing:** a 404 comes back with an empty body, which the client raises as `ApiError: {}` — no status, no URL, no message. To tell a wrong path from a wrong key, repeat the call **without the auth header**: 404 means the route isn't registered, 401 means it exists and your key or scope is the problem.

Note that `/api/query` is not a route. The Direct Query API keeps its `lens/` namespace at `/api/lens/query` — that is the current path, not a deprecated one. The python client deprecates the `client.lens` *accessor* in favour of `client.agents` for agent workflows; the HTTP route is unaffected.

## License

Apache-2.0

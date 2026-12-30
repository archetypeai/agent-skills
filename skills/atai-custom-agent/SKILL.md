---
name: atai-custom-agent
description: >
  Build and run a custom agent on Archetype AI's platform: write your own
  blueprint YAML that wires the platform's existing agent nodes (Omega encoder,
  windowing and validation, channel features, anomaly / classifier heads,
  Newton C 2.6 / Fusion, Whisper, video readers, prompt builders, parsers,
  sources and sinks) into a new graph, then create it in a project, pin its
  values on a copy, package it, deploy it in batch or for serving, and run
  sessions on Agent Lifecycle 2.0; and, when the graph has a head to fit and
  you have labelled data, optimize it, promote the best trial and eval it once.
  Needs a Developer or Admin key on a full account: the free trial can't
  create blueprints. Covers reading the node registry
  (`GET /agents/nodes/registry`: keys, ports, types, config fields), the
  blueprint layout (`values`, `models`, `connectors`, `nodes`, `graph.edges`,
  `metrics`, `${values.x}`, `${required}`), a local pre-check of keys and
  ports, what the platform refuses at create and why, batch vs serving (a
  `TextSink` graph fails in batch: end with a parser and a `RecordsSink`), the
  serving request shapes for sensor windows and for video, reading failures
  from job events, and the optimize / promote / eval calls for a custom
  trainable head. Worked examples: Omega embeddings + channel statistics, a
  Newton C 2.6 video summary, and a trainable Omega anomaly detector fitted on
  Tennessee Eastman. Do NOT use to run a canonical agent as published
  (`atai-manual-generation-agent`, `atai-task-verification-agent`,
  `atai-omega-encoder-agent`, the OSM / RED / AD / label-free AD skills), to
  fit a canonical agent on your data (the OSM / RED / AD skills, Path 2), to
  prepare role files (the `*-data-prep` skills), or to call a model directly
  without an agent (`atai-newton-omega-model`, `atai-newton-fusion-model`).
---

# Custom Agent — your own blueprint from the platform's agent nodes

A canonical agent (MGA, TVA, OSM, …) is a **blueprint**: a YAML graph of the platform's agent nodes with some settings exposed as `values`. A **custom agent** is a blueprint you write yourself from the same nodes: a different graph, different models, different outputs. Once created it runs through exactly the same lifecycle as a canonical one:

```
blueprint.yaml ─► check ─► create (in a project) ─► copy with values ─► package ─► deployment ─► session ─► results
                  local   developer/admin  │          (packages carry      batch | serving
                                           │           no values)              ▲
                                           └─► optimize ─► promote ─► eval ─────┘   (trainable graphs only)
```

> **Developer or Admin key.** `POST /agents/blueprints` needs the Developer or Admin role
> in a project you can modify; developers can create on production since December 2026
> (verified with a Developer key on 2026-12-02/03). Everything after create (copy, package,
> deploy, sessions) is ordinary.
>
> **Not on the free trial.** There the create answers 403 `capability_locked` ("Creating
> blueprints is not available in the free trial", 2026-12-28), and a graph of your own has no
> other route in. What does work there: copying one of the platform's own agents with your
> `values`, and fitting it on your data (the OSM, RED and AD skills, Path 2).

> **Verified on production** (`https://platform.u1.archetypeai.app/api`), **2026-11-20**,
> with `references/custom_agent.py` and an admin key:
>
> | Example | Batch | Serving |
> |---|---|---|
> | `omega-embed-stats.yaml` on `synthetic_2ch_100hz.csv` | 15 windows in 46 s; 768-d embedding and 3 statistics per channel | deployment ready in 6 s, 15/15 windows match batch, median 0.24 s / query |
> | `omega-ad-custom.yaml` on the TEP roles: optimize → promote → eval | `delivery_01.csv`: 835 windows in 46 s | validation macro-F1 0.8417, test 0.7462 (Step 6) |
> | `newton-c-video-summary(-batch).yaml` on `three_steps.mp4` | `-batch` variant: 368 s (C 2.6 download 2 min 36 s, load 44 s, on GPU), 3 timestamped steps | plain variant: deployment ready in 197 s, same 3 steps, 15.2 s / query |
>
> **Again on 2026-12-29**, with a Developer key, before and after the script moved to the
> official Python client: the embeddings (batch and serving), the anomaly detector
> (optimize → promote → eval → batch) and the video in batch gave the same results. Jobs
> took longer that day, waiting in the queue (batch 4–21 min).

## Quick start

```sh
cd references
pip install -r requirements.txt  # the official python client
cp .env.example .env            # ATAI_API_ENDPOINT + a Developer or Admin ATAI_API_KEY

python custom_agent.py registry                         # what you can build with
python custom_agent.py registry OmegaEncoderNode        # one node: ports, config fields, defaults
python custom_agent.py check blueprints/omega-embed-stats.yaml

python custom_agent.py create blueprints/omega-embed-stats.yaml --key my-omega-embed-stats \
    --values '{"timestamp_column": "timestamp", "data_columns": ["sensor_a", "sensor_b"]}'
python custom_agent.py batch --input sample_data/synthetic_2ch_100hz.csv --out results/
python custom_agent.py serve-records --input sample_data/synthetic_2ch_100hz.csv \
    --columns sensor_a,sensor_b --window 256 --step 128
python custom_agent.py cleanup
```

`create` makes a project the first time (or takes `--project prj_…`), and every step writes its IDs to `custom_agent_state.json`, so the next step picks them up. Use `--state other.json` per agent.

## In Python, or in another language

**Python:** use the official client, [`archetypeai`](https://github.com/archetypeai/python-client)
(26.12.7.0 or later), as `custom_agent.py` does:

```python
from archetypeai import ArchetypeAI

root = "https://platform.u1.archetypeai.app"
client = ArchetypeAI(api_key, api_endpoint=f"{root}/api", client="agent_skills")
agents = client.agents
nodes = agents.get_node_registry()["nodes"]                         # Step 1

# Step 3: create the blueprint, pin its values on a copy, package the copy
project = client.projects.create("Custom Agents")["id"]
template = agents.blueprints.create("my-agent-template", yaml_document=open("my-agent.yaml").read(), project_id=project)["id"]
values = {"timestamp_column": "timestamp", "data_columns": ["sensor_a", "sensor_b"]}
blueprint = agents.blueprints.copy(template, project, "my-agent", overrides={"values": values})["id"]
package = agents.packages.create(blueprint, name="my-agent")["id"]
agents.packages.wait_until_ready(package)

# Step 4: batch, a session per file
batch = agents.deployments.create(package, kind="batch")["id"]
agents.deployments.wait_until_ready(batch)
file_id = client.files.local.upload("sensors-20261229.csv")["file_id"]   # uploaded under its own name
session = agents.sessions.create(batch, source=[{"type": "file", "id": file_id, "format": "csv"}])["id"]
job = agents.sessions.get(session).get("job_id")                    # its events tell a failure first (Step 4)
events = agents.requests_get(f"{root}/api/batch/jobs/{job}/events", params={"limit": 100})["data"]   # no client method
agents.sessions.wait_until_done(session)
ref = agents.sessions.get_results(session)["data"][0]["data"]["ref"]     # a root path: no client method either
output = client.files.local.requests_download(f"{root}{ref}").content

# Step 5: serving, a window per query
serving = agents.deployments.create(package, kind="serving")["id"]
agents.deployments.wait_until_ready(serving)
live = agents.sessions.create(serving)["id"]
agents.sessions.wait_until_running(live)
answer = agents.sessions.query(live, {"query": "", "events": [
    {"type": "data.numeric_array", "event_data": {"contents": [[...], [...]]}}]})   # a list per channel

# Step 6: trainable graphs only
opt = agents.optimizations.create(template, objective=None, primary="anomaly.macro_f1", max_trials=4,
                                  search_space={"parameters": search_space}, overrides={"values": values},
                                  training_examples=training, validation_examples=validation)["id"]
agents.optimizations.wait_until_done(opt)
trials = agents.optimizations.list_trials(opt, limit=100)["data"]   # each one's objective_value
promoted = agents.optimizations.promote_trial(opt, best["id"], blueprint_key="my-agent-best", name="my agent")["id"]
ev = agents.evals.create(promoted, test, emit_predictions=True)["id"]
report = agents.evals.wait_until_done(ev)["metrics_report"]
```

**Where the client differs from the HTTP calls below:**
- **Errors:** a refusal raises `ApiError` (a `ValueError`) with `status_code` and the platform's
  `code`; no answer at all raises `ApiConnectionError`, a subclass with `status_code` `None`.
- **Retries:** a GET or DELETE is sent again on a 408, 429 or 5xx, or a dropped connection, up to
  3 attempts. A create is sent again only when it never reached the server or was refused with a
  `Retry-After`; otherwise `may_have_succeeded` says it may have been applied, so list before
  sending it again. `custom_agent.py`'s `call` waits out longer outages, up to 10 minutes.
- **`objective=None`:** `optimizations.create` requires the argument; pass `primary` for the metric.

**Any other language** (a web app, a TypeScript or Go service): there is no official client. Send
the HTTP calls in this file as written, under `{root}/api`, with `Authorization: Bearer <key>` and
`X-Atai-Client: agent_skills`. **Never guess client method names from the HTTP examples, or HTTP
bodies from the client.**

## Step 1 — Know what you can build with: the node registry

`GET /agents/nodes/registry` lists every node and connector on the platform you're on. Each entry has a `key`, a `description` and `usage` notes, a `contract` (named input and output **ports**, each with a **type**; `ports_from_config: true` when the config names them), a `config` (each field's `name`, `type`, `default`, whether it's `required`), and `requires_training` and `supports_serving`. (Until December 2026 the fields were `config_schema` and `default_config`.) **Registries differ between environments**, so build against the one you'll deploy to; `references/node-registry.prod.json` is production's on 2026-12-29 (55 nodes, 15 connectors; 2026-12-03 had 46 and 15).

| Group | Production keys (in → out types) |
|---|---|
| Sources | `RecordsSource` (→ Record), `MultiModalSource` (→ `text`: Text, `video`: VideoRef), `TextSource`, `ConversationSource` (serving chat), `DetectionSource` (→ Detection), `SignalsSource`, `AudioSource` (serving) |
| Sinks | `RecordsSink` (Record), `TextSink` (Text), `DetectionSink` (Detection, JSON files), `ModelOutputSink` (Text), `ConversationSink`, `SignalsSink`, `AudioSink`, `MultiheadClassifierSink` |
| Sensor prep | `ValueInterpolationNode` (Record → Record), `WindowingNode` (Record → Window), `InWindowsInterpolationNode`, `SamplingRateValidationNode`, `LimitValuesValidationNode` (Window → Window), `WindowNormalizeNode` (Window → Window, per-window z-score or min-max), `FlattenWindowsNode` (Window → Record) |
| Sensor models / features | `OmegaEncoderNode` (Window → Record, 768-d per channel), `ChannelFeaturesNode` (Window → Record), `OmegaTokenizerNode` (serving, SignalRequest → SignalAnswer), `OmegaSignalEncoderNode` (the same types), `EmbeddingPoolingNode` (Record → Record), `OmegaRfEncoderNode` (RF columns, Record → Record), `OmegaRfNode` (serving, SignalRequest → SignalAnswer) |
| Per-file, no training (batch only, Record → Record) | `StateDiscoveryNode`, `ClusteringNode`, `PcaNode`, `BlockScaleNode` |
| Classical heads | `ClassifierNode`, `MultiheadClassifierNode`, `ClassifierFittingNode`, `AnomalyDetectorNode`, `OutlierDetectorNode`, `AnomalyEventsFormatNode`, `InvalidSplitterNode`; after a head: `SignalSmoothingNode`, `TemporalSmoothingNode`, `SegmentAggregationNode` (Record → Record) |
| Capture + interpretation | `DetectionCaptureNode` (`in`: Record, `raw`: Window → `out`: Record, `capture`: Detection), `InterpretationPromptGeneratorNode` (Detection → MultiModalPrompt), `InterpretationAgentNode` (MultiModalPrompt → Text) |
| Video / audio | `VideoReaderNode` (VideoRef → VideoFrame), `VideoPreprocessorNode` (→ VideoPatch), `ImageReaderNode`, `CropRectangleNode` (DecodedImage → DecodedImage), `AudioReaderNode` (VideoRef → Audio), `WhisperModelNode` (→ AudioTranscript), `TranscribeNode` (serving) |
| Prompts | `ManualGenerationPromptGeneratorNode`, `TaskVerificationPromptGeneratorNode`, `ChatPromptGeneratorNode` (→ MultiModalPrompt), `PrepareSOPNode` |
| LLMs | `NewtonCModelNode` (C 2.5 / 2.6), `NewtonFusionModelNode` (MultiModalPrompt → Text), `NewtonGeneratorNode` (serving chat) |
| Parsers | `ManualGenerationResultsParserNode`, `TaskVerificationResultsParserNode` (Text → Record) |
| Plumbing | `TeeNode` (copy to N named ports), `ConcatColumnsNode` (row-zip N ports), `SelectColumnsNode` and `RenameColumnsNode` (Record → Record), `SplitterNode` (left/right), `RouteNode`, `MergeNode`, `InterleaveNode` (generic `'a`) |

`python custom_agent.py registry` prints this table live; `registry <Key>` prints one node in full, which is how you find its config fields (e.g. `WindowingNode`: `window_size`, `step_size`, `compaction_threshold`).

## Step 2 — Write the blueprint

A blueprint has six parts. `references/blueprints/omega-embed-stats.yaml` in full:

```
values:       # the knobs: everything a copy may override; null = must be pinned before it runs
models:       # model names, referenced as ${models.x}
connectors:   # source (one) and sink (one): where data comes from and goes
nodes:        # id -> { key: <registry key>, config: {...} }
graph.edges:  # { from: <id>.<output port>, to: <id>.<input port> }
```

```
source ─► interpolate ─► window ─► windowInterpolate ─► samplingRate ─► limitValues ─► tee ─┬─ emb ─► encoder (Omega) ──┐
                                                                                              └─ feat ─► features ───────┴─► fuse ─► sink (jsonl)
```

Rules that matter:

1. **One source; one sink for serving, one or more for batch.** Connectors go under `connectors`. Two sources register but cannot run: a batch session with two named sources is refused, and serving answers "needs exactly one source and one sink". Batch runs several sinks: a detector writing its per-window CSV and a `DetectionSink` of captures ran on production on 2026-12-02.
2. **Port names come from the contract**: `source.out`, `window.in`, `MultiModalSource`'s `text` and `video`, `SplitterNode`'s `left` and `right`. `TeeNode` and `ConcatColumnsNode` take their port names from `config.ports` (`ports: [emb, feat]` gives `tee.emb`, `tee.feat`, `fuse.emb`, `fuse.feat`).
3. **A port takes one edge**: split a stream with a `TeeNode`, join streams with a `ConcatColumnsNode`; a second edge on a port is refused ("already wired"). **Types must match along each edge**: Window into a Window input, Record into a Record input. The platform checks this at create and refuses mismatches, e.g. feeding a classifier's records into an LLM: `incompatible contracts on edge classifier.out -> newton_c.in: MultiModalPrompt cannot accept values of Record`. There is no records → prompt node on production, so an "Omega verdict → LLM explanation" agent can't be built as one graph today; do the second half client-side.
4. **`values` are the interface.** Reference them as `${values.x}` anywhere in config. Leave inputs you can't know in advance as `null` (`timestamp_column`, `data_columns`) and pin them on a copy (Step 3).
5. **Models by name** in `models:` (`newton-omega-1-5-safetensors`, `newton-c-2-6-8b`, `newton-fusion-1-0`, `whisper-base` on production), referenced as `${models.x}`.

Pre-check locally before you create; it catches unknown keys, unknown ports and the source/sink count (two sinks pass with a note: batch only), offline against the live registry:

```sh
python custom_agent.py check my-agent.yaml
#   ✗ node `features`: `ChannelStatsNode` is not in this platform's registry
#   ✗ edge fuse.out -> sink.input: `RecordsSink` has no input `input` (has in)
```

The platform's own validation at create is the authority (it also checks types and config schemas); the pre-check just saves round trips.

## Step 3 — Create, pin values, package

```sh
A=https://platform.u1.archetypeai.app/api
H=(-H "Authorization: Bearer $ATAI_API_KEY" -H "X-Atai-Client: agent_skills" -H "Content-Type: application/json")

PRJ=$(curl -s -X POST "$A/projects" "${H[@]}" -d '{"name":"Custom Agents"}' | jq -r .id)

jq -n --arg y "$(cat my-agent.yaml)" --arg p "$PRJ" \
   '{blueprint_key:"my-agent-template", project_id:$p, yaml_document:$y}' > bp.json
BP=$(curl -s -X POST "$A/agents/blueprints" "${H[@]}" --data @bp.json | jq -r .id)

# A package carries no values: pin them on a copy, then package the copy
CP=$(curl -s -X POST "$A/agents/blueprints/$BP/copy" "${H[@]}" -d '{"project_id":"'$PRJ'","blueprint_key":"my-agent",
     "overrides":{"values":{"timestamp_column":"timestamp","data_columns":["sensor_a","sensor_b"]}}}' | jq -r .id)
PKG=$(curl -s -X POST "$A/agents/packages" "${H[@]}" \
     -d '{"blueprint_ids":["'$CP'"],"target":{"kind":"platform"},"name":"my-agent"}' | jq -r .id)
```

| Refusal | Meaning |
|---|---|
| 403 `forbidden` | the key lacks the Developer or Admin role in that project |
| 403 `capability_locked` | a free-trial organization: it can't create blueprints |
| 400 `project_required` | no `project_id`: every blueprint lives in a project |
| 400 "incompatible contracts on edge …" | a type mismatch (rule 3) |
| 409 | `blueprint_key` already used in the org: keys are unique per org, so version them (`my-agent-v2`) |

Reading a copy back can show `values: null` even though the override applies at run time (verified: the pinned columns were used). Check behaviour by running it, not by the GET.

One template serves many inputs: copy it again with other columns or another window for each dataset, and package each copy.

## Step 4 — Run it in batch

```sh
python custom_agent.py batch --input data.csv --out results/        # CSV: RecordsSource
python custom_agent.py batch --input clip.mp4 --out results/        # video: MultiModalSource
```

What it does, and the details that bite:

1. **Batch deployment** `POST /agents/deployments {"package_id", "kind": "batch"}`: holds no worker; reuse it for every file.
2. **Upload.** Multipart `POST /files` for a CSV or a video; reference the returned `file_id`, which is the file's name. Names are unique per org, and a repeat replaces the first file, so add a timestamp.
3. **Session** `POST /agents/sessions {"deployment_id", "connectors": {"source": [{"type": "file", "id": <name or file_id>, "format": "csv" | "mp4"}]}}`.
4. **Watch the job, not just the session.** A batch session can stay `running` with `error: null` after its pod failed. Read `GET /batch/jobs/{job_id}/events`: any `ERROR` event means it's over (the script then cancels the session and prints the events).
5. **Results** `GET /agents/sessions/{id}/results`: each `data.ref` is a root path (`/api/…`); fetch it from the host root, not from `…/api`.
6. **`completed` doesn't mean the windows are valid.** Check the `invalid` column of the output. A job whose every window failed validation still completes, with `predicted_label: INVALID_STATE` and a `NaN` score on every row. The usual cause is **timestamps in epoch milliseconds**: the validation nodes read timestamps as seconds, so `sampling_rate` and `max_temporal_gap` never match. Write them as seconds (`1577883600.004`, not `1577883600004`). Seen on 2-lead ECG at 250 Hz: 3597 of 3597 windows invalid with milliseconds, 0 with seconds. The script refuses a CSV whose first timestamp looks like milliseconds, and warns when more than half the windows come back invalid.

**Batch needs a sink that writes per-request files.** A graph ending in `TextSink` fails in batch right after the model loads ("internal error", pod exit 1) on every environment we tried. For batch, end text-producing graphs the way the canonical MGA blueprint does: a results parser (`ManualGenerationResultsParserNode`) → `RecordsSink` with `format: json/per-request`. That's the only difference between `newton-c-video-summary.yaml` (serving) and `newton-c-video-summary-batch.yaml` (batch). The parser expects MGA's numbered-step format, so the batch variant keeps MGA's default system prompt.

## Step 5 — Serve it

`POST /agents/deployments {"package_id", "kind": "serving"}` → wait for `ready` → `POST /agents/sessions {"deployment_id"}` → wait for `running` → `POST /agents/sessions/{id}/query` → cancel and delete the session, stop and delete the deployment. A serving deployment holds a GPU worker: always remove it.

Sensor windows (a `RecordsSource` graph) — one window per query, channel-first, no timestamps:

```json
{"query": "", "events": [{"type": "data.numeric_array",
  "event_data": {"contents": [[...256 values of sensor_a...], [...256 values of sensor_b...]]}}]}
```

The answer's `response.data` holds the records the sink would have written for that window.

Video (a `MultiModalSource` graph) — the instruction and the clip inline:

```json
{"query": "Summarize what happens in this video as a short numbered list of steps.",
 "file_ids": ["base64:<the .mp4, base64-encoded>"]}
```

The text is at `response.response.response[0]` (Fusion prefixes it with an empty `<think>\n\n</think>` block).

```sh
python custom_agent.py serve-video --input clip.mp4 --prompt "Summarize what happens in this video."
```

Timing: an Omega serving deployment was ready in 6 s; a video deployment downloads its model the first time (C 2.6 ≈ 17.5 GB, Fusion ≈ 36.6 GB), so allow minutes to a quarter of an hour, and run one GPU serving deployment at a time if capacity is tight.

## Step 6 — Trainable agents: optimize, promote, eval (when it makes sense)

Optimize only applies when the graph has **something to fit** and you have **labelled data to score it on**. The Omega embed-stats and video summary agents have neither (they are zero-shot: run them as they are). An agent is trainable when its blueprint has:

1. **A head with fittable state**: `AnomalyDetectorNode` (LOF on normal data), `ClassifierNode` / `MultiheadClassifierNode` (prototypes per class), `OutlierDetectorNode`. Its `model` is a placeholder (`models: { detection_head: }` left empty): the optimizer fits it per trial, and promote fills it in.
2. **A `metrics:` section** naming what to score:

```yaml
metrics:
  targets:
    - name: anomaly                     # a target; ground truth is supplied under this name
      type: binary
      predicted: predicted_label        # the output column holding the prediction
      labels: [${values.anomaly_label}, ${values.normal_label}]
      positive: ${values.anomaly_label}
      pairing: by_time                  # match predictions to labels by timestamp
      objectives: [macro_f1, accuracy, foreground_macro_f1, detection_recall, detection_precision]
  primary: anomaly.macro_f1             # what optimize maximizes
```

3. **Values the search can set**, and `${required}` for one that must come from the copy or the search (`threshold: ${required}` in `omega-ad-custom.yaml`).

The data comes as role files: `library/` (fit), `validation/` (choose settings), `test/` (score once), each CSV with a `label` column where it's scored. Preparing them is what the AD / OSM / RED data-prep skills do; the worked example uses the Tennessee Eastman roles from [archetypeai/custom-agent-example](https://github.com/archetypeai/custom-agent-example) (`data/tep/`).

```sh
git clone https://github.com/archetypeai/custom-agent-example && ROLES=custom-agent-example/data/tep

python custom_agent.py --state ad.json create blueprints/omega-ad-custom.yaml --key my-ad --no-package
python custom_agent.py --state ad.json optimize --roles $ROLES --spec optimize/omega-ad-tep.json
python custom_agent.py --state ad.json promote --key my-ad-tep-best        # best trial -> blueprint + package
python custom_agent.py --state ad.json eval --roles $ROLES --spec optimize/omega-ad-tep.json
python custom_agent.py --state ad.json batch --input $ROLES/delivery/delivery_01.csv --out results/
```

The spec (`references/optimize/omega-ad-tep.json`) holds what's specific to the agent and the data:

| Field | What |
|---|---|
| `primary` | `<target>.<objective>` to maximize, from the blueprint's `metrics` |
| `values` | pinned for every trial (columns come from `manifest.json` in the roles dir when absent) |
| `search_space` | `{name: {"kind": "value", "spec": {"type": "categorical", "values": [...]}}}`; categorical values must be ints or strings (no booleans) |
| `max_trials` | budget |
| `ground_truth.training` / `.scored` | per target: `{"from": {"constant": "normal"}}` for a normal-only library, `{"from": {"column": "label"}}` for scored files; `"downsampling": "last_record"` labels a window by its last row |

What the calls are:

1. **Optimize** `POST /agents/optimizations` with the **template** `blueprint_id` (not a package), `overrides.values`, `search_space`, `budget`, `training_examples` and `validation_examples` (each `{"name", "inputs": [{"type": "file", "id": <file_id>, "format": "csv"}], "ground_truth": {...}}`). Files are uploaded with multipart `POST /files`. Trials run as jobs; `GET /agents/optimizations/{id}/trials` gives each trial's values, `objective_value` and `metrics_report`.
2. **Promote** `POST /agents/optimizations/{id}/trials/{trial}/promote {"blueprint_key", "name"}`: a new blueprint with the trial's values pinned and the fitted head as a registry artifact in `models`. Package it and deploy it like any other.
3. **Eval** `POST /agents/evals {"blueprint_id": <promoted>, "examples": [test files], "emit_predictions": true}`: scores the promoted agent once, at its own pinned values (no overrides).

Verified on production, 2026-11-20, with the commands above on the TEP roles (33 channels, 10 library files):

| Step | Result |
|---|---|
| Optimize (4 trials, ~3 min) | best validation macro-F1 **0.8417** at `n_neighbors` 5 (10: 0.8336); `interpolation_method` made no difference (tied pairs) |
| Promote | `skill-omega-ad-tep-best`, packaged |
| Eval (~1 min) | test macro-F1 **0.7462**, accuracy 0.7542, detection recall 0.7017, precision 1.0 |
| Batch on `delivery_01.csv` | 835 windows in 46 s |

When trials tie, as here, the search dimension doesn't matter for this data: drop it and spend the budget on one that does (window, threshold, PCA).

## Worked examples (`references/blueprints/`)

| File | Graph | Values to pin | Output |
|---|---|---|---|
| `omega-embed-stats.yaml` | CSV → interpolate → window → validate → tee → (Omega, channel features) → concat → jsonl | `timestamp_column`, `data_columns`; optional `window_size` (256), `step_size` (128), `feature_names` | per window: `start_timestamp`, `finish_timestamp`, `<channel>` (768-d), `<channel>_features` (`mean`, `std`, `slope`) |
| `newton-c-video-summary.yaml` | video + instruction → (frames → patches, audio → Whisper) → prompt → Newton C 2.6 → `TextSink` | optional `prompt`, `system_message`, `max_frames` (32), `max_new_tokens` | serving: the model's text answer |
| `newton-c-video-summary-batch.yaml` | same, then MGA parser → `RecordsSink` `json/per-request` | optional `prompt`, `max_frames` | batch: `{"id", "results": [{step, instruction, timestamp_start/end, frame_start/end}]}` |
| `omega-ad-custom.yaml` (trainable) | the embed-stats graph → `AnomalyDetectorNode` (LOF, PCA) → jsonl; `metrics` on `anomaly` | `timestamp_column`, `data_columns`, `threshold` (`${required}`); searched: e.g. `n_neighbors`, `interpolation_method` | per window: `predicted_label` (`normal` / `anomaly`), score |

For Fusion, swap the model node and model name (`NewtonFusionModelNode`, `newton-fusion-1-0`) and drop C 2.6's frame rules (`index_rule`, `timestamp_rule`) from the reader and preprocessor.

## Cleanup

```sh
python custom_agent.py cleanup              # delete the sessions (open ones cancelled first) and the batch deployment
python custom_agent.py cleanup --packages   # and delete the package
```

Download the results first: a deleted session's outputs can't be listed again. Blueprints, optimizations, evals, uploaded files and the project stay until you delete them.

## Checklist

- [ ] Developer or Admin key on a full account (not the free trial); `GET /agents/sessions?limit=1` answers 200 (Lifecycle 2.0)
- [ ] Every node key and port is in the registry of the environment you deploy to (`check`)
- [ ] One source; one sink for serving (batch may have more); batch graphs end in a `RecordsSink`
- [ ] Inputs left `null` in the template are pinned on the copy you package
- [ ] Blueprint keys and uploaded file names are unique
- [ ] Batch failures read from job events, not session status
- [ ] Timestamps in seconds; the output's `invalid` share checked after each batch
- [ ] Serving deployments stopped and deleted after use

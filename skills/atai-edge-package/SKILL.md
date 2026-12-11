---
name: atai-edge-package
description: >
  Build an Archetype AI agent as an edge package (an encrypted Docker image built on the
  platform) and run it on your own device, offline, with no API key on the device. Covers the
  whole path on Agent Lifecycle 2.0: an edge-ready copy of a blueprint (connectors that name a
  concrete transport), `POST /api/agents/packages` with `target: {kind: edge, arch, flavor}` and
  an age `recipient`, polling the build, downloading and sha256-checking the image, `docker load`,
  and `docker run` with the private key in `AGENT_ASSET_KEY`. Covers keys (age key pairs; the
  private half never goes to the platform), arch and flavor per device (Mac and Raspberry Pi 5 on
  CPU, NVIDIA DGX Spark and Jetson Thor on GPU, amd64), the transports (HTTP, file, WebSocket,
  MQTT), settings baked in at build time against per-container and per-session values, and the
  measured limits (a fitted detector's settings are fixed, GPU memory on unified-memory devices,
  the Fusion model's build settings). Works through the `archetypeai/edge-package-example` repo's
  scripts, which do every step. Use when the user wants an agent (Omega Encoder, Anomaly Discovery,
  Newton Fusion, Task Verification, Manual Generation, or a blueprint of their own) to run on a
  device instead of on the platform, or hits an edge build, download or start-up error. Do NOT
  use to run an agent on the platform's own workers (`target: {kind: platform}`: each agent's own
  skill), to fit a detector (`atai-anomaly-discovery-agent`), or to write a blueprint
  (`atai-custom-agent`).
---

# Edge Package: Run an Agent on Your Own Device

> **Status:** verified on production (`https://platform.u1.archetypeai.app`) with a developer
> key, 2026-12-09/10: build, download, install and run on an Apple Silicon Mac, a Raspberry Pi 5,
> an NVIDIA DGX Spark and an NVIDIA Jetson AGX Thor. Edge builds are switched on **per
> organization**: without it, `POST /api/agents/packages` with `kind: edge` is a 403 (below).

An **edge package** is an agent built by the platform as an **encrypted Docker image**: the
runtime, the blueprint and the model weights (and any fitted parts) in one `.tar`. The weights
and blueprint are sealed to **your public key**; the container opens them at start-up with your
**private key**, passed as `AGENT_ASSET_KEY`. Once the image is on the device, data and results
stay there: no API key, no connection to the platform.

```
blueprint (canonical or yours) ─► edge-ready copy ─► POST /packages {kind: edge, arch, flavor, recipient}
                                  (named transport)      │ building … ready (1–25 min)
                                                         ▼
                 GET /packages/{id} → output_artifacts (sha256, 20-min link) ─► download .tar ─► check sha256
                                                                                                │
  device: docker load ─► docker run -e AGENT_ASSET_KEY=<private key> [GPU flags] ─► :9091 health, :9093 HTTP …
```

The reference implementation is the
[edge package example](https://github.com/archetypeai/edge-package-example) repo (Apache-2.0):
`build.sh` does the copy and the build, `install.sh` the download, check and load on a device, and
one guide per agent shows the run. Use its scripts rather than re-deriving the calls; the raw API
is below for when you need it.

## When to Apply

- An agent should run **on a device**: on-premises, air-gapped, at the sensor, or next to a camera.
- The user has an edge build, download, `docker load` or start-up error.
- The user asks which image fits which device, or how keys work.

**Do not use this skill when:**
- The agent should run on the platform (batch or serving deployments): the agent's own skill,
  e.g. [`atai-omega-encoder-agent`](../atai-omega-encoder-agent/SKILL.md).
- The detector isn't fitted yet: [`atai-anomaly-discovery-agent`](../atai-anomaly-discovery-agent/SKILL.md)
  first, then build its app blueprint here.
- The blueprint doesn't exist yet: [`atai-custom-agent`](../atai-custom-agent/SKILL.md).

## Agents and devices (measured, 2026-12-09/10)

| agent | source blueprint | image | Mac / Pi 5 / x86-64 (CPU) | DGX Spark | Jetson Thor |
|---|---|---|---|---|---|
| **Omega Encoder** | `omega-embeddings` (canonical) | 0.8 GB CPU, 2.7 GB GPU | ✅ | ✅ | ✅ |
| **Anomaly Discovery** | your fitted app blueprint (`blp_…`) | 0.8 GB CPU, 2.7 GB GPU | ✅ | ✅ | ✅ |
| **Newton Fusion** | `newton-fusion-1-0` | 39.2 GB, GPU only | — | ✅ at `gpu_memory_utilization` 0.75 (run time) | ✅ with the build settings below (0.7) |
| **Task Verification** | `tva` | 39.5 GB, GPU only | — | ⚠️ fails at start-up | ✅ |
| **Manual Generation** | `mga` | 39.5 GB, GPU only | — | ⚠️ fails at start-up | ✅ |

- Omega embeddings from the device match the platform's to **cosine 1.000000**; Anomaly
  Discovery scores are **identical** on every device.
- On a DGX Spark, TVA and MGA images fail at start-up (`engine startup capture failed: decode
  bucket … captured graphs hold … past the … reserved for them`). The capture reserve depends on
  `gpu_memory_utilization`: Fusion at 0.85 failed the same way, at 0.7 and 0.75 it loads. TVA and
  MGA fix it at 0.9 in today's canonical blueprints; once they expose the value, build them with
  a lower one.
- The `amd64` CPU image (Omega, Anomaly Discovery) was checked on an x86-64 cloud instance
  (2026-12-10): every route, embeddings and scores identical to the Mac's.
- Newton-Fusion is in the CUDA runtimes only, and its ~37 GB of weights fit neither a Mac's
  Docker VM nor a Pi.

## Before you start

- An organization with **edge package creation enabled** (support@archetypeai.dev), and an API
  key with the **developer or admin** role (registering the edge copy creates a blueprint).
- Laptop: Python 3.10+, Docker, [`age`](https://age-encryption.org) (`brew install age`; on
  Apple Silicon put `/opt/homebrew/bin` on `PATH`).
- Device: Docker; for GPU images, the NVIDIA driver and the NVIDIA Container Toolkit.
- Disk per image: ~2 GB (CPU sensor), ~6 GB (GPU sensor), **~80 GB** (Fusion, TVA, MGA: a 39 GB
  tar plus the loaded image).

```bash
git clone https://github.com/archetypeai/edge-package-example.git && cd edge-package-example
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env.prod          # ATAI_API_KEY; ATAI_API_ENDPOINT=https://platform.u1.archetypeai.app
```

Every script takes `--env prod` and reads `.env.prod` **over** anything the shell exports, and
prints the endpoint first. Run them from the repo: a copy run elsewhere misses `.env.prod` and
falls back to whatever the shell profile exports.

## The pipeline

### 1. Build (laptop)

```bash
bash examples/omega-encoder-agent/build.sh --env prod \
  --source-key omega-embeddings --key omega-encoder-agent-http-minimal  cpu gpu
```

One command registers the **edge-ready copy** once (in a project "Edge Package - <agent>", found
or created) and builds one image per flavor: `cpu` (Mac, Pi) and `gpu` (Spark and Thor: one image;
`spark` and `thor` still work, as `gpu`). It records the ids in
`packages.prod.<key>.env` and each image's private key in
`delivery-prod-<key>-<flavor>/asset-key.txt`. Rerun with another flavor to add one; built ones are
skipped. It exits 1 if any flavor wasn't built.

Per agent (each has a guide under `docs/` in the repo):

| agent | build |
|---|---|
| Omega Encoder | `--source-key omega-embeddings --key omega-encoder-agent-http-minimal` |
| Anomaly Discovery | `--source blp_<your app blueprint> --key ad-<name>-http-minimal --set output_embeddings=true` |
| Newton Fusion | `--source-key newton-fusion-1-0 --key newton-fusion-1-0-http --transport http --set gpu_memory_utilization=0.7 --set transcribe_audio=false gpu` |
| Task Verification | `--source-key tva --key tva-http --transport http --set max_new_tokens=5760 gpu` |
| Manual Generation | `--source-key mga --key mga-http --transport http --set max_new_tokens=16384 --set min_temporal_similarity_threshold=0.0 gpu` |

**Expect:** CPU sensor image ~1 min; GPU sensor image 1.5–3.5 min; Fusion/TVA/MGA ~25 min.

Why the edge copy: a platform blueprint leaves its connectors' `kind` for the platform's runner
to fill per session. A delivery image has no runner, so the build's `agent_runtime check` fails
(`blueprint validation … failed`). The copy names a transport:

| `--transport` | what the image serves |
|---|---|
| `http-minimal` (default, sensor agents) | one image for every transport, picked at `docker run` by the mounted `config.yaml`: HTTP, file, WebSocket or MQTT |
| `http` (Fusion, TVA, MGA) | HTTP on :9093; the model loads once, then answers request after request |
| `file`, `websocket` | one fixed transport (`make_edge_blueprint.py`) |

### 2. Install (laptop → device)

```bash
bash examples/omega-encoder-agent/install.sh --env prod --key <name> --data <file or folder> \
  mac | pi user@pi | spark user@spark | thor user@thor   [--device-download] [--background] [--port-base N] [--as NAME] [--flavor cpu]
```

Download, sha256 check against the build's own, `docker load`, and the key, data, clients and
run scripts in `~/edge-<key>-<you>` on the device. `--device-download` has the device fetch the
image itself from short-lived links (never the API key): best for the 39 GB images.
`--background` detaches and logs. Both resume after a dropped connection: run the same command.

### 3. Run (device)

```bash
docker run -d --name my-agent -p 9091:9091 -p 9093:9093 \
  [--gpus all | --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all] \
  -e AGENT_ASSET_KEY="$(grep AGE-SECRET-KEY ./delivery/asset-key.txt)" agent-delivery:pkg_…
curl -s localhost:9091/readyz                         # /healthz, /readyz; not /health
curl -s localhost:9091/metrics | grep agent_state     # 0 idle, 1 loaded, 2 running, 3 stopped
```

| transport | sensor agents (Omega, AD) | TVA, MGA | Fusion | port |
|---|---|---|---|---|
| HTTP | a window per `POST /records` (named columns) or `/v0.5/query` | one video + text request per `POST /records` | `/v1/chat/completions`, `/v1/responses`, `/v0.5/query` | 9093 |
| file | reads `/data/input.csv` once, writes `/data/output.jsonl` | — | — | |
| WebSocket | rows to `ws://host:9092/ws/default`, results back | — | — | 9092 |
| MQTT | rows on a topic of your broker, a record per window back | — | — | 1883 |

The repo's run scripts do this: `examples/omega-encoder-agent/{http,file,websocket,mqtt}.sh`
(sensor agents), `examples/fusion-model/chat.sh`, `examples/tva/run.sh`, `examples/mga/run.sh`.

**Expect on a Jetson Thor** (memory freed first, see below): ready after **~6.5–8 min**
(kernels compile on each start), then TVA 7.6 s / 5.5 s per request, MGA 66 s for a 10-step
manual (18 s warm), Fusion text 1.8 s, image 11.3 s, video ~5 s.

## Keys

| half | looks like | where it goes |
|---|---|---|
| public | `age1…` | `recipient` in the package request; the build seals weights and blueprint to it |
| private | `AGE-SECRET-KEY-1…` | never to the platform; the container gets it as `AGENT_ASSET_KEY` |

- **Lose the private key and the image is scrap.** No recovery; back it up, never commit it.
- `build.sh` makes a new pair per image by default. For one key across images (a site, a device
  group), `age-keygen -o my-edge-key.txt; chmod 600 my-edge-key.txt` and `build.sh --key-file
  my-edge-key.txt`: only `age-keygen -y my-edge-key.txt` (the public half) is sent.
- Only the agent runtime opens the image; the `age` CLI can't, even with the right key.
- Sealed: weights, fitted parts, blueprint. Not sealed: the runtime and `config.yaml` (the
  bindings you edit).

## Flavors

An image runs only on its `arch`, with its `flavor`'s runtime:

| device | `arch` / `flavor` | `docker run` GPU flags |
|---|---|---|
| Apple Silicon Mac, Raspberry Pi 5, any arm64 Linux | `arm64` / `wolfi` | none |
| NVIDIA DGX Spark (GB10) | `arm64` / `wolfi-cuda` (`build.sh … gpu`) | `--gpus all` |
| NVIDIA Jetson AGX Thor | `arm64` / `wolfi-cuda`, the same image (`build.sh … gpu`) | `--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all` (Jetson refuses `--gpus`) |
| x86-64 Linux | `amd64` / `wolfi` | none |
| x86-64 Linux + NVIDIA GPU | `amd64` / `wolfi-cuda` | `--gpus all` |

- `ubuntu` is the CPU agent on an Ubuntu base, for an old glibc outside Docker; in Docker use `wolfi`.
- **One GPU flavor per architecture.** Since release 2.0.3 (production, December 2026) the CUDA
  kernels compile on the device at run time, so one `wolfi-cuda` image serves every NVIDIA board
  of its architecture: the same arm64 image for a DGX Spark and a Jetson Thor. The old names
  `wolfi-cuda90`, `wolfi-cuda110` and `wolfi-cuda120` are still accepted on a request, build
  `wolfi-cuda`, and the response says `wolfi-cuda`. Packages built earlier keep reporting the name
  they were built with. Only the `docker run` flags still differ by device.
  Checked on a Jetson Thor on 2026-12-10 with `wolfi-cuda` images: the Omega Encoder passed every
  route with embeddings identical to the `wolfi-cuda110` image's (cosine 1.000000); Anomaly
  Discovery gave the same scores; Fusion, TVA and MGA the same kind of answers, the same verdicts
  and manual, with the same load times. The same images passed Omega and Anomaly Discovery on a
  Spark.
- A `wolfi-cuda*` image without a GPU exits at once (`libcuda.so.1` missing) and the supervisor
  restarts it, so `docker ps` still says "running". Check `docker logs`.
- `amd64` on an Apple Silicon Mac runs only under emulation (slow); test on an x86 machine. The
  CPU image passed on an x86-64 instance; the `amd64` GPU image is untested.

## Settings

| where | how | scope |
|---|---|---|
| build time | `build.sh --set NAME=VALUE` | the image's default, sealed with it |
| per container | `values: {NAME: VALUE}` in a `config.yaml` mounted over `/app/config.yaml` | that container |
| per session | `POST /agents/instances/{id}/sessions {"values": {…}}` on :9091 | that session (`GET …/sessions/schema` lists what's allowed) |

- The Omega Encoder's `window_size`/`step_size` change per container or session: one image serves
  256, 512 and 1,024.
- **A fitted detector's settings are fixed.** Anomaly Discovery refuses `window_size`,
  `step_size`, `threshold` and `output_embeddings` in `values:` or a session (`blueprint resolve
  error: step_size: the model fitted in detection_head depends on it`) and doesn't start. Set
  `threshold` or `output_embeddings` with `--set` in a new image (no refit); another window
  needs a new fit.

## GPU memory on a Spark or Thor (unified memory)

The Newton-Fusion engine reserves `gpu_memory_utilization` × **total** device memory for its
KV cache and refuses to start if that much isn't free. On unified memory, page cache counts as
used and GPU allocations can't take it back:

- **Stop other GPU workloads, then flush the page cache before each start:**
  `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`. Memory a stopped GPU container held
  comes back only after a flush. On a shared device, agree a window with its owner first, and
  restore what you stopped.
- **Fusion:** the canonical blueprint leaves `gpu_memory_utilization` unset, so the engine uses
  0.92, which doesn't fit beside the OS. Build with 0.7 and set it per container
  (`values: {gpu_memory_utilization: …}`, no rebuild):

  | device | 0.7 | 0.75 |
  |---|---|---|
  | Jetson Thor | ✅ serves 128 requests at once | ✅ 128; holds 6.6 GB more for nothing |
  | DGX Spark | loads, but `max_num_seqs lowered` to **1** | ✅ serves **104** |

  So 0.7 on a Thor, 0.75 on a Spark. 0.45 leaves no KV pool (the load footprint is counted as
  ~78 GB, because reading the weights fills page cache); 0.85 and 0.92 fail on a Spark.
- **TVA and MGA** fix 0.9 in today's canonical blueprints; they ran at that on a Thor with memory
  free. Newer blueprints expose `gpu_memory_utilization` for them too; use the same values.
- **Fusion `transcribe_audio`:** with `true` (the default) the image calls the platform's
  speech-to-text service, which a device doesn't have: build with `--set transcribe_audio=false`.
- **Keep the compiled GPU kernels.** Without a cache, every new GPU container compiles its kernels
  before it's ready (~5 min on a Thor; the log warns `Unable to open Turso cache`). Mount one and
  run as the folder's owner: `--user "$(id -u):$(id -g)" -e HOME=/cache -v ~/.cubecl-cache:/cache`
  (create the folder first). The first start fills it (~450 MB); later starts were ready in ~20 s
  instead of 282 s (AD `gpu` image, Thor). The example repo's sensor scripts do this by default
  (`KERNEL_CACHE=0` turns it off).
- **While a Newton-Fusion model loads, port 9091 doesn't answer at all** (no 503): Docker's port
  proxy holds the connection, so a bare `curl …/readyz` hangs for the whole load. Use `--max-time 5`.
- TVA's image carries `whisper-base` and transcribes on the device; only Fusion's `transcribe_audio`
  needs the platform. A per-container `values: {transcribe_audio: false}` also works (Fusion isn't
  fitted), if the image wasn't built with it.

## Raw API

Under `{root}/api` with `Authorization: Bearer <ATAI_API_KEY>`
([reference](https://docs.archetypeai.app/api-reference/agents/packages); a curl walkthrough:
[Edge Packages](https://docs.archetypeai.app/core-concepts/agents/edge-packages)):

| step | call |
|---|---|
| edge copy | `GET /agents/blueprints/{key or blp_}`, edit `connectors.*.config` (`format`, `kind`, `protocols`), `POST /agents/blueprints` in a project (`make_edge_blueprint.py`) |
| create | `POST /agents/packages` `{blueprint_ids: [blp_…], target: {kind: "edge", arch, flavor}, recipient: "age1…", name}` → **202**, `status: building`, `encrypted: true` |
| poll | `GET /agents/packages/{id}` until `ready` (or `failed`, `cancelled`, `interrupted`) |
| artifact | the same GET when `ready`: `output_artifacts[0]` = `{ref, expires_at, filename, num_bytes, sha256, file_type}`; `ref` is a presigned link valid 20 min, minted per read |
| download | `GET` the `ref` **without** the API key (or `GET /agents/packages/{id}/download` → 302); resume with `Range` on a fresh link; check `sha256` |
| list | `GET /agents/packages?status=ready&query=…&limit=…`, paged by `next_cursor` |
| delete | `DELETE /agents/packages/{id}`: the package and its stored image |

- One blueprint per package (`blueprint_ids` of length 1); the blueprint must be in a project
  (else `400 project_required`: copy it into one).
- `arch` and `recipient` are required for `edge` and refused for `platform`.
- Check `encrypted: true` on the 202 before you ship anything from that build.
- A package can be downloaded again weeks later: keep it until you no longer need the image.

## Errors

| status | means | do |
|---|---|---|
| 403 `capability_locked` "building `edge` packages is not enabled for this organization" | per-org switch off | support@archetypeai.dev; then rerun `build.sh` (it reuses the edge copy) |
| 403 `capability_locked` (other message) | the blueprint isn't available to the org | the same |
| 400 | `arch` missing or unsupported, flavor not built for that arch, `recipient` not `age1…`, blueprint can't resolve | the message names what's valid |
| build ends `failed`: `blueprint validation (agent_runtime check …) failed` | a platform blueprint built directly | build an edge-ready copy |
| 501 `not_supported` | this deployment doesn't build edge (or GPU) images | another deployment, or support |
| 409 on download | still `building`, or `failed` | wait for `ready` |
| 404 | the package, blueprint or project isn't visible to the key | the key's org and endpoint |
| `/readyz` answers 503; log: blueprint `is encrypted, but no asset key was supplied` | no `AGENT_ASSET_KEY` (the container keeps running) | pass the private key line |
| `could not unwrap the content key` at start | the image was sealed to another key | the `asset-key.txt` from that build's folder |
| `libcuda.so.1` in logs, endless restarts | GPU image, no NVIDIA runtime | the GPU flags above |
| `KV budget` / `leave no KV pool` at start | not enough free memory | free and flush memory; `gpu_memory_utilization` (above) |
| `max_num_seqs lowered … served=1` (Fusion on a Spark) | 0.7 leaves the KV pool at its floor | `gpu_memory_utilization` 0.75 for that container |

## Pitfalls

- **An endpoint from the shell profile.** A hand-run script or copy outside the repo uses
  whatever `ATAI_API_ENDPOINT` is exported; `set -a; . ./.env.prod; set +a` first.
- **Reusing a delivery folder for a new build.** Each folder holds one image's key. Copying a
  new image into an old folder by resume-on-size (`rsync --append`) can leave the old key next to
  it; `install.sh` copies the key separately.
- **zsh and `scp`/`rsync` targets:** `$H:path` is a zsh modifier; write `${H}:path`.
- **Removing a GPU container while it loads** on a shared device: let it finish or stop it with
  `docker stop`, then flush memory.
- **`docker rmi` on a Mac** doesn't shrink Docker Desktop's disk at once: Troubleshoot → Clean /
  Purge data.

## Clean up

```bash
docker rm -f my-agent; docker rmi agent-delivery:pkg_…          # device
curl -s -X DELETE "${ATAI_API_ENDPOINT%/api}/api/agents/packages/pkg_…" -H "Authorization: Bearer $ATAI_API_KEY"
```

The edge copies stay in the "Edge Package - <agent>" projects until deleted. Keep the private
keys as long as any image built to them is in use.

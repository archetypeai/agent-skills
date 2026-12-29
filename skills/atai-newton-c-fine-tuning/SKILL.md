---
name: atai-newton-c-fine-tuning
description: >
  LoRA-fine-tune Archetype AI's Newton C model (`newton/c:2.5.1-8b-base`,
  the only Newton model fine-tunable on production) on labelled video
  clips with the `/fine-tuning` API, serve the checkpoint through a JOS
  batch job (`activity-detection`), and measure the fine-tuned model
  against the base model on the same held-out clips. Use when the user
  wants to adapt Newton C to their own video classes or vocabulary, check
  whether fine-tuning helps, or debug a fine-tune whose "after" looks
  identical to its "before". Covers which models can be fine-tuned, the
  two data formats (chat `messages` for training, `InferenceRecord` for
  inference), the JSONL upload, the create-job body, job statuses
  and checkpoints, attaching the checkpoint on the `worker.checkpoint`
  port (`config.checkpoint_id` is silently ignored), cursor pagination,
  closed-set and LLM-judged scoring, and what to expect (~3 h, fixed
  1,024 steps). Works with a developer key. Do NOT use for one-off
  multimodal questions (`atai-newton-fusion-inference-api`,
  `atai-newton-fusion-model`), for fine-tuning C 2.6 or Fusion (not
  possible today), or for time-series embeddings (`atai-newton-omega-*`).
---

# Fine-Tuning Newton C

Baseline the base model, fine-tune it with LoRA, serve the checkpoint, and compare — all over the API, no GPU or weights. Worked example with full results: [fine-tuning-example-newton-c](https://github.com/archetypeai/fine-tuning-example-newton-c) (UCF101, 10 classes).

> **Data:** the example and the numbers below use a 10-class subset of UCF101 — K. Soomro, A. R. Zamir and M. Shah, "UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild", CRCV-TR-12-01, 2012 ([arXiv:1212.0402](https://arxiv.org/abs/1212.0402)). The clips aren't redistributed; the example downloads them.

## When to Apply

- The user has labelled video clips (or frames) and wants Newton C to name their classes, in their vocabulary
- The base model is close but confuses fine-grained classes (in the example: `BasketballDunk` called `Basketball`)
- The user wants a before/after number, not just a trained checkpoint
- A fine-tuned run scores exactly like the base model and the user wants to know why

**Do not use this skill when**:
- The user wants to fine-tune **C 2.6 or Fusion** — they can't be fine-tuned on production today (see [Which Model](#which-model)); serve them with [`atai-newton-fusion-inference-api`](../atai-newton-fusion-inference-api/SKILL.md)
- The task is per-call multimodal Q&A with no training
- The data is numeric time-series — use the Omega skills

## Which Model

As of 2026-11-23 on production (platform 2.0.1), checked against the batch pipeline registry, `/models` and a live job:

| Model (`/models` tag) | Fine-tunable | Servable in `activity-detection` |
|---|---|---|
| **C 2.5.1-8b** (`newton-c-2-5-1-8b`) | ✅ the only option | ✅ |
| C 2.5.1-2b (`newton-c-2-5-1-2b`) | ⚠️ a pipeline preset exists, but the API can't select it | ❌ |
| C 2.6-8b / 2.6-30b-a3b | ❌ | ✅ |
| Fusion 1.0 | ❌ no fine-tuning pipeline | via the Inference API |

The only training pipelines are `fine-tuning-newton` (C 2.5.1) and the Omega ones. The create body takes `model: "newton"` and has **no variant selector**; a `base_model_tag` in the body is ignored. Run the baseline on the same base (`newton/c:2.5.1-8b-base`) so the comparison is fair.

**Access:** a **developer** key is enough for every call here (upload, create, checkpoints, batch jobs) — verified on production, 2026-11-23. The free trial (`try.archetypeai.app`) has no fine-tuning.

## Two Surfaces

| Step | API | Endpoint |
|---|---|---|
| Upload | Files | `POST /files` (multipart form, up to 512 MiB) |
| Fine-tune | Fine-tuning (OpenAI-style; the Console uses it) | `POST /fine-tuning/jobs` |
| Inference, base **and** fine-tuned | JOS batch | `POST /batch/jobs`, `pipeline_key: "activity-detection"` |

All paths are under `{root}/api` (`https://platform.u1.archetypeai.app/api` on production). The 1.x hosts and `/v0.5`, `/v0.6` prefixes are gone. Every call, and any code you write from this skill, sends two headers:

```
Authorization: Bearer $ATAI_API_KEY
X-Atai-Client: agent_skills
```

## The Run

```bash
cd skills/atai-newton-c-fine-tuning/references
cat > .env <<EOF
ATAI_API_KEY=sk_...
ATAI_API_ENDPOINT=https://platform.u1.archetypeai.app/api
EOF

pip install -r requirements.txt                              # the official client, python-dotenv
python3 build_dataset.py --src clips --out dataset          # clips/{train,val,test}/<Class>/*.mp4
python3 run_fine_tune.py infer --baseline --mode closed      # before (~5–10 min)
python3 run_fine_tune.py infer --baseline --mode open
python3 run_fine_tune.py train                               # ~3 h
python3 run_fine_tune.py infer --mode closed                 # after
python3 run_fine_tune.py infer --mode open
python3 run_fine_tune.py score                               # closed-set, per class
```

**Baseline first.** It takes minutes and tells you whether there is anything to fix. If the base model is already near 100% closed-set, a fine-tune has little room to show.

Every id is written to `ft-state.json` as soon as it exists; `train --job <ftj_…>` and `infer --job <job_…>` re-attach after a disconnect. `build_dataset.py` also needs `ffmpeg`/`ffprobe` for frames.

## In Python, or in another language

**Python:** use the official client, [`archetypeai`](https://github.com/archetypeai/python-client) (26.12.7.0 or later), as the scripts here do. It uploads files, but has no method for fine-tuning or batch jobs yet, so send those calls through its `requests_post` and `requests_get`, which add the headers and the retries:

```python
import json
from archetypeai import ArchetypeAI

client = ArchetypeAI(ATAI_API_KEY, api_endpoint=API_BASE, client="agent_skills")   # API_BASE ends in /api

train = client.files.local.upload("train_3f2a91c0.jsonl")["file_id"]                 # the file's name
val = client.files.local.upload("val_77b01d4e.jsonl")["file_id"]
body = {"model": "newton", "name": "my-run", "method": {"type": "lora", "lora": {}},
        "training_files": [{"type": "plain", "file_id": train, "format": "jsonl"}],
        "validation_files": [{"type": "plain", "file_id": val, "format": "jsonl"}]}
job = client.requests_post(f"{API_BASE}/fine-tuning/jobs", data_payload=json.dumps(body),
                           additional_headers={"Content-Type": "application/json"})
job = client.requests_get(f"{API_BASE}/fine-tuning/jobs/{job['id']}")              # poll until COMPLETED
```

- **Don't pass `idempotent=True` on a create:** a repeated create is a second training job. When the error says `may_have_succeeded`, list the jobs before sending it again.
- Errors raise `ApiError` with `status_code` and `code`, or `ApiConnectionError` when no answer came. A polling loop should carry on after a 5xx or a dropped connection: the job runs for ~3 h.

**Any other language:** there is no official client. Send the HTTP calls in this file with these headers. In JavaScript:

```js
const headers = { Authorization: `Bearer ${ATAI_API_KEY}`, 'X-Atai-Client': 'agent_skills' };
const call = async (path, init) => {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) throw new Error(`${path}: ${res.status} ${await res.text()}`);
  return res.json();
};

const upload = (name, text) => {
  const form = new FormData();
  form.append('file', new Blob([text], { type: 'text/plain' }), name);
  return call('/files', { method: 'POST', headers, body: form });
};
const { file_id: train } = await upload('train_3f2a91c0.jsonl', trainJsonl);
const { file_id: val } = await upload('val_77b01d4e.jsonl', valJsonl);
const file = (file_id) => ({ type: 'plain', file_id, format: 'jsonl' });
const body = { model: 'newton', name: 'my-run', method: { type: 'lora', lora: {} },
  training_files: [file(train)], validation_files: [file(val)] };
const job = await call('/fine-tuning/jobs', {
  method: 'POST', headers: { ...headers, 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});
const { status } = await call(`/fine-tuning/jobs/${job.id}`, { headers });
```

**Never guess client method names from these HTTP examples, and never guess HTTP bodies from the client.** [`tests/test_http_contract.py`](tests/test_http_contract.py) sends the calls in this file as plain HTTP and checks what comes back, without starting a training job.

## Data

Two formats, one per API. Both carry the same N evenly spaced JPEG frames per clip (8 frames, longest side 448 px in the example).

**Training** (`training_files`, `validation_files`) — one OpenAI chat record per clip, the label as the assistant turn:

```json
{"messages": [
  {"role": "system", "content": "You are a video action-recognition assistant."},
  {"role": "user", "content": [
    {"type": "text", "text": "What action is the person performing in this video? Answer with the action name."},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
  ]},
  {"role": "assistant", "content": "BasketballDunk"}
]}
```

**Inference** (`worker.data`) — one `InferenceRecord` per clip:

```json
{"system": "...", "prompt": "... Answer with exactly one of these labels: A, B, C.",
 "inputs": [{"type": "image", "format": "base64", "data": "..."}]}
```

Output rows come back as `{"line_index": N, "prediction": "..."}`; sort by `line_index` to line them up with your labels.

**Splits.** `train/` trains, `val/` goes in `validation_files` and picks the checkpoint (lowest `eval_loss`), `test/` is scored once, for both models. Never put test clips in `val/`.

**The assistant turn is what the model learns to say.** Terse class names as targets make terse answers — good for closed-set, and it can cost open-ended credit (see [What to Expect](#what-to-expect)). If you want descriptive open-ended answers, write descriptive targets.

### Upload

- **`POST /files` takes JSONL**, as `text/plain` or `application/x-ndjson` (it used to refuse it; checked on production, 2026-12-29). Over 512 MiB, the presigned flow (`/files/uploads/initiate` → `PUT` parts → `complete`) is needed; the client switches to it by itself.
- **`file_id` is the file name**, in an org-wide namespace. `POST /files` with a name that exists **replaces** the file; the presigned flow answers **409** and keeps the old contents. **A job that is still queued then fails with `could not read input`** (production, 2026-12-29). Put a content hash in the name, and skip the upload when `GET /files/metadata/{file_id}` already finds it ([`upload()`](references/atai_ft.py) does both).
- Inline base64 frames grow fast: 300 clips × 8 frames at 448 px is ~47 MB.

## Fine-Tune Job

```json
POST /fine-tuning/jobs
{
  "model": "newton",
  "name": "newton-c-ucf101",
  "method": {"type": "lora", "lora": {"hyperparameters": {
    "n_epochs": "auto", "batch_size": "auto", "learning_rate_multiplier": "auto"}}},
  "training_files":   [{"type": "plain", "file_id": "<train>.jsonl", "format": "jsonl"}],
  "validation_files": [{"type": "plain", "file_id": "<val>.jsonl",   "format": "jsonl"}]
}
```

- **`name` and `validation_files` are required** — without them, `422 ... did not match any variant of untagged enum CreateFineTuningJobRequest`.
- **File ids aren't validated on create.** A typo fails later, inside the job. Check your ids before you create.
- **Creating is not idempotent.** A retried create is a second ~3 h job. Send it once; cancel strays with `POST /fine-tuning/jobs/{id}/cancel`.
- **Statuses:** `PENDING` → `ADMITTED` → `RUNNING` → `COMPLETED`. Success can also be reported as `SUCCEEDED`: accept both. `COMPLETED` only says the job ran: check that `outcome` is `SUCCESS` before reading checkpoints.
- **Read `/logs`, not `/events`, when a job fails.** `GET /fine-tuning/jobs/{id}/events` has only the job's lifecycle (`pod.terminated … exit=1`), and the job's `errors` can be empty; the worker's reason (`training.failed: …`) is in `GET /fine-tuning/jobs/{id}/logs`.
- **A job can sit in `RUNNING` for hours after its worker has failed.** On 2026-12-22 a platform fault stopped training 20 s after the start, and the job turned `FAILED` 6 h later. If `training.failed` shows in `/logs`, cancel and create a new job.
- **Steps are fixed at 1,024**, whatever the dataset size. `n_epochs` is accepted; there is no `max_steps`. On 300 clips that is ~56 epochs.
- **Checkpoints:** `GET /fine-tuning/jobs/{id}/checkpoints` → `[{id: "ckp_…", step, metrics: {eval_loss, epoch, …}}]`. Keep the lowest `eval_loss`. Both runs of the example produced a single checkpoint, at step 1024.
- **`fine_tuned_model` stays `null`.** There is no served model name; you serve the `ckp_…` id (next section), which only your org can use.
- **Budget ~3 h.** Measured on production: 10,460 s (2 h 54 min) on 2026-11-23 with 300 training clips. The Console shows live loss and steps.

## Serving the Checkpoint

Run the **base** variant and attach the checkpoint on the **`worker.checkpoint` input port**; the worker merges the LoRA adapter onto the base:

```json
POST /batch/jobs
{
  "name": "newton-c-finetuned",
  "pipeline_type": "batch",
  "pipeline_key": "activity-detection",
  "inputs": {
    "worker.data":       [{"kind": "file",       "file_id": "<test>.jsonl"}],
    "worker.checkpoint": [{"kind": "checkpoint", "checkpoint_id": "ckp_…"}]
  },
  "parameters": {"worker": {"parallelism": 1, "config": {
    "model_variant": "newton/c:2.5.1-8b-base",
    "generation": {"do_sample": false, "max_new_tokens": 64}
  }}}
}
```

The baseline is the same body **without** `worker.checkpoint`.

**A checkpoint belongs to the org that trained it.** Other orgs can't serve it, so there is no shared fine-tuned model to borrow: every org runs its own fine-tune on its own data, and serves its own `ckp_…`.

> **⚠️ `config.checkpoint_id` is accepted and silently ignored** — the job runs the base model and the before/after comes out identical. A checkpoint id as `model_variant` is rejected. **If your fine-tuned run matches the baseline clip for clip, check the port first.**

**Confirm the adapter loaded from the job's events, not from the scores.** A job that applied the checkpoint logs `inference.checkpoint.loaded: Serving a fine-tuned checkpoint` before `inference.init.started`; a base-model run doesn't. Identical predictions alone prove nothing: on 10 easy clips, base and fine-tuned answered the same on every one, with the checkpoint loaded.

- `kind` is required on every input.
- **Check the files before you start a job:** `POST /batch/jobs/inputs/validation` with only `pipeline_key`, `inputs` and `parameters` from the body above (any other field is a 400) says per file whether it is `valid`, and creates nothing.
- Outputs: `GET /batch/jobs/{id}/outputs` → entries with `data.ref = "/api/files/fil_…/content"`. The ref is a root path: strip `/api` before joining it to an endpoint that already ends in `/api`, or you get `/api/api/…` and a 404.
- Success for a batch job is `COMPLETED`. Score only after it: a `RUNNING` job returns partial or empty outputs.
- ~5–10 min for 75 clips, closed or open; ~4–5 min even for 10 clips, since most of it is loading the model (production, 2026-11-23: 253 s base, 301 s fine-tuned).

## Pagination

Every list on platform 2.0 — jobs, events, checkpoints, batch outputs — is `{data, has_more, next_cursor, prev_cursor}`, **newest first**. Fetch the next (older) page with `after=<next_cursor>`. `offset` is ignored and there is no `total`. Reading only the first page truncates outputs and makes a polling loop reprint the same events. See [`list_all()`](references/atai_ft.py).

## Scoring

Run each model twice: **closed-set** (the prompt lists the labels) and **open-ended** (no labels). Closed-set is the headline; the gap to open-ended shows how much of the score is vocabulary rather than recognition.

**Closed-set: take the longest class name in the answer, then compare it to the label.** Plain substring matching is wrong when labels nest: "BasketballDunk" contains "Basketball", so a dunk answer would count as correct for a `Basketball` clip. In the example this inflated the baseline from 68 to 70 of 75. See [`predicted_class()`](references/run_fine_tune.py).

**Open-ended: grade with an LLM judge, and give it the label set.** Free-text answers ("applying eye makeup", "dunk") need semantic matching. Without the label set the judge passes vague answers: "playing basketball" for `BasketballDunk`, "applying makeup" for `ApplyEyeMakeup` when `ApplyLipstick` is also a class. Rubric that worked (Claude Opus 5.5, structured `{correct, reason}` output):

> A paraphrase or a more specific description is correct. A more general answer is correct only if it still points to the ground-truth class: if it would fit another class in the label set just as well, it is incorrect. A different action is incorrect.

Judge both models with the **same** judge model and rubric. The example's [`llm_judge.py`](https://github.com/archetypeai/fine-tuning-example-newton-c/blob/main/5_evaluate/llm_judge.py) is a working implementation.

## What to Expect

The example, 75 held-out clips, 10 classes, production 2026-11-23:

| | Base | Fine-tuned |
|---|---|---|
| Closed-set | 68/75 (90.7%) | 69/75 (92.0%) |
| Open-ended, LLM-judged | 65/75 (86.7%) | 64/75 (85.3%) |

- **The targeted confusion got fixed.** `BasketballDunk` went 1/6 → 2/6 closed-set and 4/6 → 6/6 open-ended. An earlier run (June 2026) showed the same fix (1/6 → 3/6, 4/6 → 6/6).
- **Answers became terse**, like the training targets: "Dunk", "Applying makeup". That cost `ApplyEyeMakeup` open-ended credit (4/6 → 2/6), because "applying makeup" also fits `ApplyLipstick`.
- **Errors the training data doesn't address stay.** `BalanceBeam` was answered "vault" open-ended on every clip, before and after.
- **On 75 clips, ±1–2 clips is noise.** Report the per-class change, not just the total. Fine-tunes aren't bit-reproducible (8B LoRA on GPUs), and the base model's open-ended answers drifted between platform versions.

## Common Pitfalls

- **Identical before/after.** The checkpoint went in `config.checkpoint_id`. Use the `worker.checkpoint` port.
- **`422` on create.** Missing `name` or `validation_files`.
- **Wrong training data.** A file re-uploaded under the same name was replaced, or kept its old contents (presigned flow). Hash the name.
- **A failed job with no reason.** Read `/fine-tuning/jobs/{id}/logs`.
- **Script stops at `SUCCEEDED`.** It only accepted `COMPLETED`. Accept both.
- **Missing outputs or repeated events.** Only the first page was read. Follow `next_cursor`.
- **404 fetching outputs.** `/api` doubled when joining `data.ref`.
- **Wrong environment.** `ATAI_API_*` exported in the shell override `.env`. Unset them.
- **A vague open-ended answer counted as correct.** The judge didn't see the label set.
- **A nested label counted as correct.** Closed-set used plain substring matching.

## File Layout

```
skills/atai-newton-c-fine-tuning/
├── SKILL.md                 ← this file
├── references/
│   ├── atai_ft.py           ← on the official client: config, upload, pagination, job bodies, outputs, polling
│   ├── build_dataset.py     ← clips → train/val `messages` JSONL + closed/open InferenceRecord JSONL (ffmpeg)
│   ├── run_fine_tune.py     ← infer (baseline / fine-tuned) · train · score · status · cancel
│   ├── requirements.txt
│   └── .env.example
└── tests/
    ├── test_references.py   ← network-free unit tests
    └── test_http_contract.py ← the HTTP calls above, live (ATAI_LIVE=1), no training started
```

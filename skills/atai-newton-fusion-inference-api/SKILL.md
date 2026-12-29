---
name: atai-newton-fusion-inference-api
description: >
  Call Newton's multimodal models on the Inference API — Newton C 2.6
  (`newton-c-2.6`, default) and Newton Fusion 1.0 (`newton-fusion-1.0`)
  — with text, an image, or a short video in one stateless request, on
  `/inference/query`, OpenAI Chat Completions, or OpenAI Responses. Use
  for per-call multimodal reasoning on the Inference API —
  including a web app over images or videos (build its UI with
  `atai-design-system`) — for Newton
  Fusion 1.0, or to call Newton through an OpenAI SDK. Covers the request
  shape per modality and endpoint, inline and uploaded media, the default
  448 px / 16-frame input and the session that raises it, the ~60 s limit, Fusion's reasoning, and model choice.
  Do NOT use when the user asks for the Direct Query API, or needs
  answers that take over ~60 s (`atai-newton-fusion-model`). Do NOT use for numeric time-series
  (sensor CSVs), even when the user only asks for the Inference API: that's
  `atai-newton-omega-inference-api`. For a folder with both, use the two
  skills together.
---

# Newton C 2.6 and Fusion 1.0 on the Inference API

One stateless POST per request, for text, an image, or a short video, against Newton C 2.6 or Newton Fusion 1.0. No batch pipeline, no SSE; a session only to [read more frames or bigger images](#sessions-more-frames-bigger-images).

## Which Fusion skill?

During the move from the Direct Query API to the Inference API, there are two skills for Newton's multimodal models:

| | This skill | [`atai-newton-fusion-model`](../atai-newton-fusion-model/SKILL.md) |
|---|---|---|
| API | Inference API (`/api/inference/*`) | Direct Query API (`/api/lens/query`) |
| Models | Newton C 2.6 (`newton-c-2.6`), Newton Fusion 1.0 (`newton-fusion-1.0`) | Newton C 2.6 (`Newton::c2_6_8b_fp8_260424d7a55d5e`) |
| Images | Inline or uploaded, on all three endpoints; resized to 448 × 448, or not resized in a [session](#sessions-more-frames-bigger-images) | Uploaded files or inline events, at full resolution |
| Video | Inline (under ~1.4 MB) or uploaded; 16 frames at 448 × 448, up to 128 in a session | Uploaded clip; `max_frames` up to 64 |
| Uploaded files | By `fil_` uid | By filename |
| Long answers | Stopped at ~60 s (about 3,600 tokens) | No limit seen |
| Use when | The user asks for the Inference API, Model Serving, Fusion 1.0 or an OpenAI SDK, and the inputs fit the limits above | The user asks for the Direct Query API, or needs longer answers |

These are the **limitations we measured on production on December 29, 2026**. The platform guide, [Migrating from the Direct Query API](https://docs.archetypeai.app/api-reference/inference/migrate-from-direct-query#current-limitations), covers the same ground.

**Accounts:** production only. The free trial (`try.archetypeai.app`) doesn't serve these models: `/inference/query` answers `503 unavailable`, "no ready replica", for both (2026-12-29), and retrying doesn't help. It doesn't serve the Direct Query API either. (Omega does work there: [`atai-newton-omega-inference-api`](../atai-newton-omega-inference-api/SKILL.md).)

## When to Apply

- Describe / classify / extract structure from an image or a short video in one API call
- Stateless multimodal Q&A in a serverless or per-request handler
- JSON output from a multimodal input (the prompt is the schema)
- Choosing between C 2.6 and Fusion for a workload
- Calling Newton through an OpenAI SDK (Chat Completions or Responses)

**Do not use this skill when**:
- The user asks for the Direct Query API, or the task needs answers that take over ~60 s — use [`atai-newton-fusion-model`](../atai-newton-fusion-model/SKILL.md)
- The workload is live, streaming video → text from a long-running camera feed (a session-based activity monitor is the right shape)
- The workload is a large multi-file batch job
- The task is time-series classification via embeddings ([`atai-newton-omega-inference-api`](../atai-newton-omega-inference-api/SKILL.md))

## Which Model

| | `newton-c-2.6` | `newton-fusion-1.0` |
|---|---|---|
| Size | 8B, dense (every parameter used for every token) | 35B mixture-of-experts, ~3B used per token |
| Reasoning step | None | Yes, when it decides to (see [Fusion Reasoning](#fusion-reasoning)) |
| Text-only latency | ~1–2 s | ~1–2 s when it answers directly, 30–50 s when it reasons |
| Image / video latency | ~1–4 s | ~1–3 s without reasoning |
| Extra handling | None | Separate the reasoning from the answer; larger budget |

1. **Default to C 2.6.** It is smaller and predictable, needs no reasoning handling, and is the same model as the Direct Query API's C 2.6, so switching code over is simplest.
2. **Try Fusion when the task needs judgement over several steps** — counting, comparing, following a procedure, explaining why — **and C 2.6's answers are wrong on your data.** Use its reasoning mode when accuracy matters more than speed.
3. **Decide on your own inputs, not on this table.** Run [`compare_models.py`](references/compare_models.py) on 10–20 inputs that look like your workload and read the answers side by side.

What we saw on the assembly clips' step-by-step PASS/FAIL check (production, 2026-12-29, 16 frames, `/query`, 3–4 runs each):

| Steps judged correctly | All 3 steps done, clip 448 px high | Same clip, 360 px high | Step 3 skipped, clip 448 px high |
|---|---|---|---|
| `newton-c-2.6` | 3/3 every run | 2/3 every run | 3/3 every run |
| `newton-fusion-1.0` | 3/3 every run | 3/3, 2/3, 3/3 | 3/3 every run |
| Fusion, no `/no_think` | 3/3 every run | 3/3 every run | 3/3 every run |

- **Resolution decided it, not the model.** Keep clips at 448 px or more on the short side. On the smaller copy, C 2.6 said the wrench step was skipped when it wasn't.
- Sent one piece per step (448 px high), all three were also right every run. [Split the clip](#video) when a step is too brief for one frame every ~2 s.
- Two clips are not a benchmark — confirm on your own.

## Endpoints

```
POST {API_BASE}/inference/query               Direct Query shape (text, image, video)
POST {API_BASE}/inference/chat/completions    OpenAI Chat Completions shape (text, image, video)
POST {API_BASE}/inference/responses           OpenAI Responses shape (text, image, video)
Authorization: Bearer <API_KEY>
X-Atai-Client: agent_skills
Content-Type: application/json
```

`ATAI_API_ENDPOINT` may be the deployment root or end in `/api`; the Console shows the `/api` form (`https://platform.u1.archetypeai.app/api` on production). Build `API_BASE` once: drop a trailing `/` and `/api`, then add `/api`. Write every path against `API_BASE`, so both forms work: a doubled or missing `/api` returns 404.

```bash
API_BASE="${ATAI_API_ENDPOINT%/}"; API_BASE="${API_BASE%/api}/api"
```

```js
const API_BASE = ATAI_API_ENDPOINT.replace(/\/+$/, '').replace(/\/api$/, '') + '/api';
```

The body's `model` names the model: `newton-c-2.6` or `newton-fusion-1.0`. Streaming (`"stream": true`) is refused.

**Both `ATAI_API_KEY` and `ATAI_API_ENDPOINT` are required** — there is no default endpoint, so a wrong-deployment mistake fails loudly at startup. The scripts accept the bare root, `/api`, or `/api/inference`.

**OpenAI SDK:** point `base_url` at `{API_BASE}/inference` and use your Archetype key:

```python
from openai import OpenAI
client = OpenAI(base_url="https://platform.u1.archetypeai.app/api/inference", api_key=ATAI_API_KEY,
                default_headers={"X-Atai-Client": "agent_skills"})
reply = client.chat.completions.create(
    model="newton-c-2.6",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
        {"type": "text", "text": "What is in this image?"},
    ]}],
    max_tokens=200,
)
```

## In Python, or in another language

**Python:** use the official client, [`archetypeai`](https://github.com/archetypeai/python-client) (26.12.7.0 or later), as the scripts here do. It has no method for the Inference API yet, so send the calls above through its `requests_post`; uploads do have one:

```python
import json
from archetypeai import ArchetypeAI

client = ArchetypeAI(ATAI_API_KEY, api_endpoint=API_BASE, client="agent_skills", request_timeout_sec=180)

clip = client.files.local.upload("clip.mp4")["file_uid"]      # fil_...; or "base64:<data>" for a small file
out = client.requests_post(f"{API_BASE}/inference/query", data_payload=json.dumps({
    "model": "newton-c-2.6",
    "query": "What happens in this video? Two sentences.",
    "file_ids": [clip],
    "max_new_tokens": 200,
}), additional_headers={"Content-Type": "application/json"})["response"]
assert out["success"]
print(out["response"][0])
```

Errors raise `ApiError` with `status_code` and `code` (`bad_request`, `query_timeout`, …), or `ApiConnectionError` when no answer came. An OpenAI SDK works too (above).

**Any other language:** there is no official client; use an OpenAI SDK, or send the HTTP calls in this file with the three headers. From a server route in JavaScript:

```js
const res = await fetch(`${API_BASE}/inference/chat/completions`, {
  method: 'POST',
  headers: {
    Authorization: `Bearer ${ATAI_API_KEY}`,
    'X-Atai-Client': 'agent_skills',
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    model: 'newton-c-2.6',
    messages: [{ role: 'user', content: [
      { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${imageBase64}` } },
      { type: 'text', text: 'What is in this image? One sentence.' },
    ] }],
    max_tokens: 200,
  }),
});
if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
const answer = (await res.json()).choices[0].message.content;
```

**Never guess client method names from these HTTP examples, and never guess HTTP bodies from the client.** [`tests/test_http_contract.py`](tests/test_http_contract.py) sends the calls in this file as plain HTTP and checks what comes back.

## Wire Shapes

### Text + JSON

```json
{
  "model": "newton-c-2.6",
  "query": "Classify the operational state. Respond with ONLY the JSON object.",
  "system_prompt": "You output {\"state\": \"...\", \"confidence\": <0..1>}.",
  "max_new_tokens": 300
}
```

- **The system turn goes in `system_prompt`.** On the Inference API it is the real system message. `instruction_prompt` is only appended to the query text (the reverse of the Direct Query API, where only `instruction_prompt` worked).
- JSON output: put the schema in `system_prompt`, the input in `query`, and tell the model not to wrap it in markdown fences.
- **Text files can't be attached.** A `.txt` is refused by every route. Put the text in `query` — the 14-row flow log in [`text_query.py`](references/text_query.py) goes inline. `data.text` and `data.json` events are refused too.

Chat Completions and Responses take the same text as a `text` / `input_text` part; the system turn is a `system` message / `instructions`. [`text_query.py`](references/text_query.py) runs one question on all three APIs. Its flow log in example 3 is real data from the [GHOST-IoT dataset](https://github.com/gspathoulas/ghost-iot-dataset) (Anagnostopoulos et al., *Sensors* 2020, [DOI:10.3390/s20226600](https://doi.org/10.3390/s20226600)).

### Image

| API | How the image goes in |
|---|---|
| `/chat/completions` | `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}` |
| `/responses` | `{"type": "input_image", "image_url": "data:image/jpeg;base64,..."}` |
| `/query` | `file_ids: ["base64:<image data>"]` |

On any of the three, an uploaded image's `fil_` uid can take the place of the inline data (see [Uploads](#uploads)). `/query` still refuses `data.base64_img` events.

**By default every image reaches the model at 448 × 448**, whatever you send; the platform does the resizing. Measured on production, 2026-12-29, with 20 random 5-character codes per size on a 1024 × 1024 image:

| Image sent at | 24 px text read (C 2.6 / Fusion) | 16 px text read (C 2.6 / Fusion) |
|---|---:|---:|
| 1024 px | 20 / 18 of 20 | 12 / 13 of 20 |
| 448 px copy | 20 / 20 | 14 / 13 |
| 224 px copy | 6 / 5 | 0 / 0 |

`usage.prompt_tokens` was the same for all of them. So sending more than about 448 px gains nothing: **for small print, labels or gauges, crop to the region of interest before sending**, send several crops as separate images, or [turn the resizing off in a session](#sessions-more-frames-bigger-images).

**Several independent images** (before/after, multi-view): put several `image_url` parts in one chat message, or several entries in `file_ids` on `/query` (no `multi_image`: it is refused).

See [`image_query.py`](references/image_query.py): inline on `/chat/completions`, JSON extraction on `/responses`, and a before/after pair.

### Video

| API | How the clip goes in |
|---|---|
| `/query` | `file_ids: ["base64:<mp4 data>"]` |
| `/chat/completions` | `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` |
| `/responses` | `{"type": "input_video", "video_url": "data:video/mp4;base64,..."}` |

```json
{
  "model": "newton-c-2.6",
  "query": "Evaluate the assembly steps shown in the attached video.",
  "system_prompt": "<task / inspection prompt>",
  "file_ids": ["base64:AAAAIGZ0eXBpc29t..."],
  "max_new_tokens": 500
}
```

- **16 frames by default**, evenly spaced across the whole clip. On a 31 s clip that is one frame every ~2 s. `max_frames` in the request is refused; [a session](#sessions-more-frames-bigger-images) reads up to 128. **To see a brief action in detail, split or trim the clip** so the frames land on it — one piece per procedure step, or fixed ~8–10 s windows whose verdicts you combine.
- **Frames are resized to 448 × 448 too** by default, as images are: a clip pre-shrunk to 448 px read as well as the 1024 px original or better, and one at 224 px lost the small text (2026-12-29).
- **No frame lists.** `data.base64_img` frame events, `multi_image` and `query_metadata` are refused. If you have frames, mux them into an `.mp4` first: `ffmpeg -framerate 2 -i f%03d.jpg -c:v libx264 -pix_fmt yuv420p clip.mp4`.
- **A clip with no audio track is fine** (the sample has none).

See [`video_query.py`](references/video_query.py): the 470 KB assembly clip inline on all three APIs, with a PASS/FAIL prompt on `/query`.

### Uploads

Inline data counts toward the request body, which is capped at **2 MiB** (`413` above it), so keep an inline image or clip under about 1.4 MB. Upload anything bigger, or anything you'll ask about more than once, and send the `file_uid` from the answer (`fil_...`):

| API | An uploaded file |
|---|---|
| `/query` | `file_ids: ["fil_..."]` |
| `/chat/completions` | `"image_url": {"url": "fil_..."}`, `"video_url": {"url": "fil_..."}` |
| `/responses` | `"file_id": "fil_..."` on an `input_image`; `"video_url": "fil_..."` on an `input_video` |

Verified on production, 2026-12-29, with a 7.8 MB clip. The filename doesn't work here, only the uid. Uploads must be images, video or audio: a `.txt` is refused. Shrinking the clip also works, and keeping 448 px or more on the short side loses little:

```bash
ffmpeg -i input.mp4 -vf "scale=-2:448,fps=4" -c:v libx264 -crf 28 -an small.mp4
```

## Long Answers and the Time Limit

A query is stopped after about **60 seconds** and returns `504 query_timeout`, in a session too. Newton C 2.6 writes about 65 tokens a second and Fusion about 80, including its reasoning, so **about 3,600 tokens just fit** (production, 2026-12-29). A long input leaves room for less.

- Ask for a bounded answer in the prompt ("Keep the answer under 300 words") and set `max_new_tokens` to 3,000 or less.
- When listing numbers, C 2.6 can repeat itself ("M1.8, M1.9, M1.8, …") until it runs out of tokens or time. `repetition_penalty: 1.1` stops it, on `/query` and `/chat/completions`. `/responses` refuses the field with a 400.
- Fusion on text is the slowest case: when it reasoned, the bundled examples took 30–50 s, close to the limit.
- If an answer genuinely needs to be long, split the request, or use the Direct Query skill.

## Fusion Reasoning

Fusion is a reasoning model: it decides per request whether to reason first. Where the reasoning goes depends on the endpoint (production, 2026-12-29):

| Endpoint | Reasoning | Out of tokens while reasoning |
|---|---|---|
| `/query` | A `<think>…</think>` block that opens the text, empty when it didn't reason | An unclosed `<think>` |
| `/chat/completions` | `message.reasoning`, apart from `message.content` | `content` is `null`, `finish_reason` is `length` |
| `/responses` | A `reasoning` item in `output`, before the `message` item | No `message` item, `status` is `incomplete` |

The helpers return only the answer, and raise when there isn't one ([`extract_text()`, `split_thinking()`](references/_common.py)).

- **With an image or video, end the user text with ` /no_think`** for a fast answer. It usually works, not always: Fusion still reasoned in 3 of 12 tests that paired an image with a word problem.
- **On text only, reasoning can't be turned off.** With ` /no_think` it reasoned on 10 of 18 word problems, and without it on 10 of 18. `reasoning_effort: "none"` and `chat_template_kwargs: {"enable_thinking": false}` on Chat Completions are accepted and don't stop it either.
- `/think` does **not** force reasoning. To allow it, send no switch.
- **Reasoning can outrun the token budget**, and then there is no answer. Give it 4,096 tokens, and `repetition_penalty: 1.1` against loops where it's accepted. The helpers do both whenever Fusion may reason (reasoning mode, or any text-only request).
- **Reasoning counts against the ~60 s limit.** Long reasoning on long text can hit `504`.

## Generation Parameters

| Param | Notes |
|-------|-------|
| `max_new_tokens` (`max_tokens` / `max_output_tokens` on the OpenAI APIs) | Hard ceiling on generated tokens; keep it at 3,000 or less for C 2.6 (see the time limit) |
| `temperature` | 0.0 = greedy |
| `do_sample` | `false` = greedy decoding |
| `top_p`, `top_k` | Nucleus / top-k sampling |
| `repetition_penalty` | Try 1.1 if the model loops. Applied on `/query` and `/chat/completions`; `/responses` refuses it (400) |
| `presence_penalty` | **Refused** on `/query` (400) |

With the defaults, repeated calls on the same input returned identical answers in our runs. Don't rely on it for borderline verdicts: aggregate over a few calls if a verdict matters.

## Summarizing a classifier's results

A common pairing with [`atai-newton-omega-inference-api`](../atai-newton-omega-inference-api/SKILL.md): Omega and KNN label each window of a recording, and C 2.6 turns those labels into a few sentences for a non-technical reader. Send what the classifier concluded, never embeddings. Merge consecutive windows with the same label into a timeline first, and compute every number in code:

```json
{
  "model": "newton-c-2.6",
  "system_prompt": "You summarize a person's physical activity from an activity-recognition timeline. Write 3-5 short sentences of plain English for a non-technical reader: what the person did, in what order, and roughly how long. Mention brief misclassifications only if they look like noise. If an agreement score is given, end with one sentence on how reliable the predictions were. No lists, no markdown, no headings.",
  "query": "Predicted activity timeline (m:ss):\n- 0:00–1:10 standing\n- 1:10–2:30 walking\n...\nTotal predicted time per activity (seconds): standing 70, walking 80, ...\nAgreement with ground-truth labels: 105/127 windows (83%).\n\nWrite the summary now.",
  "max_new_tokens": 300,
  "do_sample": false
}
```

- About 2.4 s on production for the timeline of a 5–6 minute recording (2026-11-19).
- The model rewords the numbers rather than computing them, but it can relabel them: in one run it reported "91 out of 120 windows" as "91 out of 120 activity segments". Name the units in the prompt and check the wording before showing it.

## Building a web app

- **Build the UI with [`atai-design-system`](../atai-design-system/SKILL.md).** Load that skill before writing any front-end code; it scaffolds the app and installs the design system's own agent instructions. Don't hand-roll HTML/CSS.
- **Keep the API key out of the browser.** Call Newton from server routes (for example SvelteKit `+server.ts`) and never put `ATAI_API_KEY` in client code. If the app follows the design system's pattern of pasting the key into the UI, send it to your server routes with each request rather than calling the API from the page.
- **Give `.env` precedence over the shell** when the app reads it (see [Common Pitfalls](#common-pitfalls)).

## Latency

Measured on production, 2026-12-29, warm, with the bundled scripts (one run each). Fusion's times swing with whether it chose to reason:

| Input | `newton-c-2.6` | `newton-fusion-1.0` | Fusion `--reasoning` |
|---|---:|---:|---:|
| Short text question | 1.4 s | 1.3 s | 41 s |
| Text → JSON | 2.1 s | 2.3 s | 2.4 s |
| 14-row flow log (query / chat / responses) | 1.5 / 1.4 / 1.4 s | 1.8 / 44 / 50 s | 41 / 30 / 36 s |
| Image inline (chat / responses) | 1.2 / 1.0 s | 1.1 / 1.3 s | 1.2 / 0.9 s |
| Before/after image pair (chat) | 1.7 s | 1.9 s | 1.8 s |
| 470 KB clip inline, PASS/FAIL on `/query` | 2.7 s | 2.6 s | 2.2 s |
| 470 KB clip inline, describe (chat / responses) | 1.2 / 1.4 s | 3.9 / 1.3 s | 1.1 / 1.1 s |

- **Cold start:** the first call after a model has been idle can take ~40 s. Set client timeouts well above that.
- **Server budget:** a request still running at ~60 s comes back as `504`.

## Response Shapes

```json
// /inference/query
{"query_id": "...", "status": "completed", "response": {"response": ["<text>"], "success": true}}
// /inference/chat/completions
{"choices": [{"message": {"role": "assistant", "content": "<text>"}}]}
// /inference/responses
{"output": [{"type": "message", "content": [{"type": "output_text", "text": "<text>"}]}]}
```

On `/query`, `response.success: false` is a failure even with HTTP 200. [`extract_text()`](references/_common.py) handles all three shapes.

## Sessions: More Frames, Bigger Images

By default a call gets 16 frames and 448 × 448. To change that, open a session with `values` and send the same requests to it:

| Value | Default | Set it to |
|---|---|---|
| `num_frames` | 16 | 1–128 evenly spaced frames per video |
| `image_size`, `video_size` | 448 | 224–448, or `null` to turn the platform's resizing off |

```python
import json

def post(path, body):
    return client.requests_post(f"{API_BASE}/inference/{path}", data_payload=json.dumps(body),
                                additional_headers={"Content-Type": "application/json"})

session = post("sessions", {"model": "newton-c-2.6", "values": {"num_frames": 64, "video_size": None}})["id"]
try:
    out = post(f"sessions/{session}/query", {
        "model": "newton-c-2.6",            # required here too
        "query": "What happens in this video? Two sentences.",
        "file_ids": [clip],
        "max_new_tokens": 200,
    })["response"]
    print(out["response"][0])
finally:
    post(f"sessions/{session}/cancel", {})
```

`/chat/completions` and `/responses` work under `sessions/{id}/` too. In another language, send the same `POST`s; to delete the session afterwards, `DELETE {API_BASE}/inference/sessions/{id}` once it's cancelled.

What it bought on production, 2026-12-29:

| | C 2.6 | Fusion |
|---|---:|---:|
| 20 codes in 16 px text on a 1024 px image: default → `image_size: null` | 15 → 20 | 18 → 20 |
| 64-frame clip, a number on each: default → `num_frames` 64 → 128 | 11 → 20 → 21 | 12 → 37 → 45 |

- The key is `num_frames`: `max_frames`, or a value out of range, is a `422`.
- **A session doesn't remember earlier questions.** Send the image or clip with every query.
- The ~60 s limit still applies, and more frames mean more input tokens.

## Coming from the Direct Query API?

| Direct Query API (`/api/lens/query`) | Inference API (`/api/inference/*`) |
|---|---|
| `"model": "Newton::c2_6_8b_fp8_260424d7a55d5e"` | `"model": "newton-c-2.6"` (or `"newton-fusion-1.0"`); the old identifier returns 404 |
| System turn in `instruction_prompt` | System turn in `system_prompt` |
| Uploaded files in `file_ids` (by filename) | By `fil_` uid (`file_uid` in the upload's answer); a filename is refused |
| Inline image as a `data.base64_img` event | `base64:<data>` in `file_ids`, or a data URI on `/chat/completions` or `/responses`; the event is refused |
| `multi_image: true` for independent images | Several entries in `file_ids`, or several `image_url` parts; the flag is refused |
| Frame list + `query_metadata` | Mux the frames into an `.mp4` |
| `max_frames` up to 64 | 16 frames, or `num_frames` up to 128 in a [session](#sessions-more-frames-bigger-images); `max_frames` refused |
| Full-resolution images | 448 × 448, or `image_size: null` in a session |
| Long answers | ~60 s per query, about 3,600 tokens |
| `.txt` attachments, `data.text` events | Refused; inline the text |
| `presence_penalty` | Refused |

A refusal is a `400` that usually names the field, so read the message, then this table, when old code starts failing. If a row matters to your app, keep that call on the Direct Query API ([`atai-newton-fusion-model`](../atai-newton-fusion-model/SKILL.md)) for now.

## Common Pitfalls

- **Refused fields.** `400 bad_request`, with the reason at the end of the message (`'max_frames' is not supported`). Compare your body against [Coming from the Direct Query API?](#coming-from-the-direct-query-api).
- **Uploaded files by name.** `400 … local media paths are not enabled on this server`. Send the `fil_` uid.
- **Media that never arrived.** Asked about media that isn't attached, C 2.6 describes something invented, and Fusion sometimes does. Check that the media part is in the body before trusting an answer.
- **Inline payload too big.** Over 2 MiB of request body → `413`. Upload the file, or shrink it.
- **Answer times out.** Over ~3,600 tokens, or long Fusion reasoning, hits the ~60 s limit (`504`). Bound the answer.
- **Fusion answer is empty or cut off.** It ran out of tokens while reasoning. Raise the budget (≥ 4,096) and set `repetition_penalty: 1.1` (not on `/responses`), or add ` /no_think` when the request has media.
- **Fusion is slow on plain text when it reasons,** and you can't turn that off. Use C 2.6 for text-only work unless Fusion's answers are measurably better.
- **Showing Fusion's reasoning to users.** Strip `<think>` on `/query`, and skip the `reasoning` item on `/responses`.
- **Expecting fine detail from a large image.** Images and video frames are resized to 448 × 448 by default. Crop to what matters, or use a session. On text they couldn't read, both models gave a wrong answer rather than saying so — validate anything read from small print.
- **Expecting more than 16 frames.** Long clips are sampled down to 16 frames unless a session raises it. Split long videos into shorter clips when the action is brief or the check is fine-grained.
- **JSON wrapped in markdown fences.** Parse defensively or restate the no-fences rule in both `system_prompt` and the query.
- **Shell variables beat `.env`.** `ATAI_API_*` exported in your shell override `.env` (`load_dotenv(override=False)`), in the scripts and in any app that reads the environment before `.env`. Unset them, or make the app read `.env` first, if requests hit the wrong environment or fail with a stale key.

## Local Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r skills/atai-newton-fusion-inference-api/references/requirements.txt

cat > .env <<EOF
ATAI_API_KEY=sk_...
ATAI_API_ENDPOINT=https://platform.u1.archetypeai.app/api
EOF

cd skills/atai-newton-fusion-inference-api/references
python text_query.py                   # C 2.6 (default)
python image_query.py --model fusion   # Fusion, no reasoning
python video_query.py --model fusion --reasoning
python compare_models.py --prompt "Describe what happens." \
  ../../atai-newton-fusion-model/references/sample_assets/1_pass_2_pass_3_pass_B_small.mp4
```

The scripts use the [official Archetype AI python client](https://github.com/archetypeai/python-client) (`pip install archetypeai`): requests go through `client.requests_post(...)`. They auto-load `.env` if `python-dotenv` is installed.

## File Layout

```
skills/atai-newton-fusion-inference-api/
├── SKILL.md                  ← this file
├── references/
│   ├── _common.py            ← client, query / chat / respond, inline-size guard, Fusion reasoning handling
│   ├── text_query.py         ← plain, JSON, inline flow log; the same question on all three APIs
│   ├── image_query.py        ← inline on chat, JSON on responses, before/after pair
│   ├── video_query.py        ← inline clip on all three APIs, PASS/FAIL on /query
│   ├── compare_models.py     ← same inputs through C 2.6, Fusion, Fusion + reasoning, side by side
│   ├── requirements.txt
│   └── .env.example
└── tests/
    ├── test_references.py    ← network-free unit tests (python -m unittest)
    └── test_http_contract.py ← live check of the HTTP calls above (skipped unless ATAI_LIVE=1)
```

The sample images and clips are shared with the Direct Query skill rather than copied: the scripts read them from [`../atai-newton-fusion-model/references/sample_assets/`](../atai-newton-fusion-model/references/sample_assets/README.md) (the small inline copies are `wind-turbines-small.jpg` and `1_pass_2_pass_3_pass_B_small.mp4`; the README there has their provenance).

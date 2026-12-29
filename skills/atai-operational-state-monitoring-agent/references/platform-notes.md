# OSM platform behaviour worth knowing (Path 2)

Measured on the **dev** deployment on 2026-09-30, building the LARCO washing-machine
agent end to end: the [quickstart](https://github.com/archetypeai/operational-state-monitoring-agent-example-larco-quickstart)
(19 short cycles) and the [full example](https://github.com/archetypeai/operational-state-monitoring-agent-example-larco)
(199 cycles, 25 GB of role files). **Production, staging and Tokyo** (2026-10-01) ran the prep skill's sample end to
end with results identical to dev at every step. Each item says what you'll see if you
trip over it.

## Deployments

| deployment | Optimizations / promote / Evals | notes (2026-10-01) |
|---|---|---|
| production (`api.u1`) | ✅ | the sample reproduced dev exactly: 0.7920 / 0.8463 / 0.7431 |
| staging (`api.stage.u1`) | ✅ | the same, exactly |
| dev (`api.dev.u1`) | ✅ | where everything here was measured |
| Tokyo (`api.u2`) | ✅ | the same, exactly, once the optimizer runner and eval metrics went live on 2026-10-01 (before that, optimizations failed at job creation and evals completed with no `metrics_report`) |

**If optimizations fail the moment they're created** with `JOS job creation failed: … Pipeline
'optimizer-runner-cuda' has no active versions`, that deployment's optimizer job runner isn't
deployed: the API and blueprint are there, the runner behind them isn't. Staging, production
and Tokyo all did this until 2026-10-01. Nothing client-side fixes it; ask the platform team.

**If an eval reports `completed` with no `metrics_report`,** the scores never arrived:
`promote_and_test.py` waits 10 min for them, then stops with the eval id to report. A rerun
resumes the same eval and checks again; nothing is created twice.

Each deployment has its own `osm` blueprint id (resolve it by key) and its own API keys: a key
for one returns 401 on another.

**A newer `osm` blueprint (on dev since 2026-10-05; staging, prod and Tokyo still run the older
one as of 2026-10-08)** changes two things:
- **It requires `states`,** the classes to score: an optimization without it fails with 400,
  "requires a value for `states`: give it in `overrides.values`". `optimize.py` sends the
  training examples' states as `overrides.values.states` when the blueprint asks for them.
- **Trials report every setting under `values`,** with no `fitting` key; `trial_setting` reads
  either format.
- **Dev's optimizer also has an embeddings cache** (in the runner, not the blueprint): trials
  that share a window and step embed the data once.
  On the LARCO quickstart, 8 trials (k 1–31 at 512 / 512) took 3 min 53 s: one 3.3 min embedding
  pass, then each fit in about 5 s. On the full LARCO example (about 24,000 windows), the same 8
  trials took 30 min, against ≈ 105 min uncached: a 16.9 min embedding pass (longer than one
  uncached trial), then about 1.9 min per fit. Every score matched the earlier, uncached runs.
  A single trial gains nothing: the runner skips the cache for it.

## Data the platform accepts

The rules for role files are the prep skill's contract,
[`role-files.md`](../../atai-operational-state-monitoring-agent-data-prep/references/role-files.md).
Why they exist:

- **1 MiB per optimization config.** The whole config (every training example with
  name, file id, checksum and ground truth; pretty-printed; file lists twice) goes into
  one Kubernetes ConfigMap, capped at 1,048,576 bytes: **~636 B per training example,
  so ~1,500 examples at most**. 695 went through; 1,990 got stuck. Over the limit the
  job **never dispatches and nothing in the API says so**: the optimization stays
  `running`, every trial `pending`, for hours. The size scales with the **number** of
  training files, not their size, so pack each state's windows into **one file** as
  continuous pieces.
- **Jumps in time: training vs scored files.** A training file may contain forward jumps
  between pieces; any window across one fails the sampling-rate check and is **dropped
  silently** (not counted, not reported); the trial succeeds. In a **scored** file
  (validation, test; Optimizations and Evals alike) a single window across a jump fails
  the **whole** trial or eval: `eval-mode test data must not contain windows a
  validation node rejected`. Jumps survive there only if every one falls exactly on a
  window boundary (step = window). Keep scored files one continuous file per segment.
- **The sampling-rate tolerance is relative** to the window's mean sample interval
  (`sample_rate_interval_tolerance`, default 0.05). Loosening it doesn't rescue a real
  jump (one gap in an N-row window deviates ~N×; 10.0 wasn't enough), and the search
  space can't set the check to null or "warn". Resample onto an exact grid instead.
- **Timestamps:** fractional epoch seconds, epoch milliseconds and ISO 8601 all
  work at 200 Hz, read to the millisecond, with identical scores.
- **A state absent from a scored set counts as F1 = 0** in the platform's macro-F1,
  so one missing state caps macro-F1 at (n−1)/n. Check every scored set holds every
  state.
- **Step > window** skips the records between windows: validation is scored on a
  sample and each library piece gives fewer windows. Allowed, but do it deliberately.

## Optimizations, promote, Evals

- **Trials run one after another,** also across optimizations: a second optimization
  waits for the first. The platform draws distinct points at random: `max_trials`
  below the search space's size is a random search with no repeats; at or above it,
  every point runs once. Trials that share `window_size` and `step_size` share their
  embeddings (the platform groups such trials), so those two settings set the cost.
- **Every trial's `created_at` is the optimization's creation time,** so time a trial
  from the previous trial's `completed_at`, not from its own `created_at` (the latter
  includes its wait in the queue).
- **`metrics_report`** (on trials and evals): `primary.value` is the objective
  (macro-F1); `targets.state.class_names` are **alphabetical**, and `per_class.f1`,
  `precision`, `recall`, `support` and `confusion_matrix` (rows = true) follow that
  order.
- **Status spelling:** a cancelled optimization is `"cancelled"`, not `"canceled"`.
- **Promote** (`POST /agents/optimizations/{opt}/trials/{trial}/promote`) makes a
  blueprint with the trial's setting and fitted kNN attached; no S3, no classifier
  artifact. Each promotion needs a **unique key** (the platform's ends in the trial
  id): a key reused across runs makes a "promote or reuse" script test an older model.
- **Choosing the key needs the admin role outside projects.** A promote with a `blueprint_key`
  from a developer (every free-trial user, 2026-10-29) answers 403, "choosing the `blueprint_key`
  of a promoted blueprint requires the admin role" (so a non-admin can't probe for keys in
  projects it can't see). Without one the platform keys the blueprint `<copy key>-otr_<trial id>`
  (`osm-sample-base-otr_…` for the sample), and
  the `name` (a display label, what the console's "Blueprint name" sets) is still ours.
  `promote_and_test.py` sends no key unless `--blueprint-key` is given.
- **The free trial runs optimizations on GPU (always), evals and agent runs on GPU since
  2026-11-06 (CPU before), and agent serving on CPU, at most 3 jobs per org at once, each for
  at most 2 hours.**
  Further jobs queue, and a queued one already reports `running`. On 2026-10-29/30, on CPU, the
  sample ran end to end there (optimize, test, delivery, serving) with the production scores; a much
  larger delivery run can reach the 2-hour limit (`DeadlineExceeded`): split it with
  `deliver.py --files-per-run`.
- **The Evals report is pooled over all its files.** There is no per-file breakdown:
  for a score without one file, run a second eval on that file and subtract its
  confusion matrix (confusion matrices add up).
- **Choose on validation, test once.** Selecting the best of N trials on a few cycles
  flatters the winner; the full example's +0.014 margin on its 6 search cycles was
  +0.001 on the 15 validation cycles the search never saw.

## Packages, deployments and sessions

- **One project holds everything:** an optimization takes its project from the blueprint it
  searches, so `optimize.py` copies `osm` into the project first (`POST
  /agents/blueprints/osm/copy`); promoted blueprints, packages, deployments and sessions follow.
- **A package carries no values.** What a later step needs is pinned at Optimize
  (`data_columns`, `timestamp_column`, `states`); an output such as `output_embeddings` needs
  a blueprint of its own: created from the promoted document (without its `blueprint_id`)
  with the value changed, it keeps the same `aar_…` classifier (a developer or admin key), where
  a copy with the override is a 400. The free trial refuses the create (403): there it is a
  1-trial optimization at the trial's point, promoted.
- **A batch deployment is ready at once; a serving one in seconds,** and it holds a serving
  worker until stopped. A batch session over several files writes one output per file.
- **Delete in order:** sessions, then the deployment (stopped), then the package; each holds
  the next. `GET /agents/deployments?package_id=` and `GET /agents/sessions?deployment_id=`
  find what a rerun replaced; an unknown filter parameter is ignored, not rejected.
- **Record an id before waiting on it:** a package that fails to build stays `failed`, and
  only its id lets you delete it.

## Bundles and runs (before packages and sessions)

- **A bundle from your blueprint:** `POST /agents/bundles {"blueprint": "<key>"}`,
  then `POST /agents/bundles/{id}/run` with the files as source connectors. One run =
  one agent instance, one worker taking its files in turn (~2 min per 2.2 M-row file).
- **Several runs are processed one at a time,** even though each shows `running`
  from the start: the full example's 5 runs finished 25–50 min apart.
- **Outputs don't name their inputs.** Match each output row to its file by
  `finish_timestamp`, which works when recordings don't overlap in time. Output
  timestamps drop trailing zeros (`1694181225.45`).
- **`completed` can come before the last output is fully written.** A run's status
  and its `/results` listing can be ahead of the last output file: downloaded within
  seconds, prod's last file held 326 of 997 rows, and minutes later all 997. Check
  that each file's predictions reach its end, and download again if they don't
  (`deliver.py` reports a run completed only once its outputs reach every file's end).
- **`finish_timestamp` is the window's last row**, so pair each prediction with the
  label at that row, as the Evals API does (`downsampling: last_record`).

- **A bundle that still has agents can't be deleted** (409), even when they're cancelled:
  delete its agents first. `GET /agents/instances?bundle_id=<bnd_…>` lists every agent a
  bundle ran, including the attempts a rerun replaced.
- **`output_embeddings: true` works on a promoted blueprint's bundle,** in batch and in
  serving: an `embedding_<channel>` column per channel (768 values, a JSON list in the CSV),
  predictions unchanged. Nothing else returns embeddings: not trials, not evals, and the
  promoted kNN has no download route. Running the library files through the promoted
  blueprint recomputes the fit's reference windows (the same encoder and windows).

## Agent serving (through bundles: production 2026-10-29; first on Dev 2026-10-16 to 10-18, Staging 2026-10-24)

- **A bundle of the promoted blueprint** runs with `{"mode": "serving"}` and answers
  `POST /agents/instances/{id}/query`; the platform supplies the `atai-records` serving
  source and sink in place of the CSV ones. The bundle must set `data_columns` and
  `timestamp_column`, which the osm source templates from values. A running serving agent
  holds a serving worker; free-trial accounts serve on CPU only.
- **Production (2026-10-29):** the prep skill's sample, 367 windows, every state and
  probability as batch's, 453 ms median per query; the LARCO quickstart's 3,178 windows (k 5),
  every state as batch's (2 probabilities a vote off), 448 ms median.
- **Staging (2026-10-24):** both LARCO examples served 500 windows (the first 100 of each
  quickstart cycle) with every state as batch's, ~0.9 s median per query; with k 31 one
  window's probabilities were a neighbour's vote (1/31) off.
- **Served answers are batch's, but for a neighbour now and then:** LARCO's 5 quickstart
  cycles (3,178 windows) matched step 3 on every state and probability but 7 windows a
  neighbour's vote off with k 31 (2 changed state at a near-tie), and on all 3,178 with k 5.
- **A query holds the whole window** (one list per channel) and gets one record per
  window; the agent keeps nothing between queries and numbers the rows itself (0 to
  window − 1).
- **Latency:** median about 0.45 s a query at one window on production, p95 about 0.5 s;
  0.43–0.52 s on Dev, with rare stalls of 2–22 s when it was busy. 8 windows a query: 1.9 s (0.23 s a window).
- **Released after 20 minutes idle:** a query to it then answers 409; start a new agent.
- **Listing:** `GET /agents/instances?status=running` filters on the server; `mode=serving`
  is ignored there, so filter client-side.

## Timing

**It varies with platform load and job size, not a fixed cost per call:**

| | quickstart (small jobs) | full example (large jobs) |
|---|---|---|
| a trial | ~2 min (2 trials in 4 min) | ~12 min |
| an eval | 3 min (3 files) | ~40 min (1 or 23 files alike) |
| a delivery run | 3 min (5 short files) | 30–50 min (25 files) |

Upload time is separate: ~30 MB/s here. Many parallel multi-hundred-MB uploads can
saturate the uplink until **DNS lookups fail** (`nodename nor servname provided`);
retry, and keep upload concurrency at ~3.

## Results

- **Deterministic:** a fresh end-to-end rerun (new download, new uploads, new
  optimization, new blueprint) reproduced every number exactly, the confusion
  matrices included.
- **States must be visible in the sensor.** LARCO's `heating` (the heater on while the
  drum washes) is invisible to an accelerometer: a held-out-cycle classifier separated
  it from wash at 0.62 balanced accuracy (0.5 = chance), and it capped every trial's
  macro-F1 near 0.55 until it was folded into `wash` (0.72+). Check separability before
  fixing the state list; the prep skill has a check for it.
- **A balanced library over-predicts rare states.** 100 or 400 windows per state give a
  rare state (drain, 3% of the time) a quarter of the votes: high recall, low precision.
- **k matters most among the kNN settings,** and its best value depends on library
  size: k 21–31 won with 400 windows per state, k 5 with 100.

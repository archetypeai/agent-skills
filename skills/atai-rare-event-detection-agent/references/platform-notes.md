# RED on the Optimizations and Evals APIs: measured platform behaviour

What Path 2 relies on, measured on the dev deployment on 2026-10-13 (agent serving and
embeddings 2026-10-15 and 16) while building the
[RED pump quickstart](https://github.com/archetypeai/rare-event-detection-agent-example-pump-quickstart)
and its full example. RED became optimizable with the 2026-10-12 `red` re-seed, which added metrics to the
blueprint; checked again on production through packages, deployments and sessions on
2026-11-12.

## The re-seed, and the bundles that predate it

- **Canonical blueprints are versioned.** The re-seed made a new active `red` blueprint
  (`blp_688t75…`, created 2026-10-12) and left the July one (`blp_08stra4…`) inactive.
  **A bundle stays on the blueprint version it was created on:** the RED Quick Start
  bundles still run on the July version, byte-identical to their documented output.
  `"blueprint": "red"` in a new request means the active version.
- **On the current version the head is an empty model slot,** `classification_head`, that
  an optimization fills; nothing is read from a classifier's metadata any more. So a new
  bundle with only `"artifacts": {"red-classifier": "s3://…"}` is
  `400 models.classification_head: this blueprint has no model for classification_head yet`
  at run creation. Bringing your own classifier now takes
  `"models": {"classification_head": "red-classifier"}` and pinned `window_size`,
  `metric`, `events`, `background` and columns (window 1,024 and `l1` otherwise).
  A promoted blueprint needs none of this.

## Optimize

- **The `red` blueprint's values.** Searchable as `kind: value`: `metric` (`cosine`,
  `l1`, `l2`, `dot`; default `l1`), the classifier's only fit setting, and `window_size`,
  `step_size`. The head is nearest-centroid, hardcoded (`strategy: centroid`,
  `normalize_embeddings: false`): no `k`, no threshold. **`events` and `background` are
  required** in `overrides.values`; a training class not in `events` is a 400.
- **Pin the window and step.** Defaults: window 1,024, step 256. At 1,024 a 945-row
  incident yields no training window at all.
- **No default search space,** and it can't be empty: search `metric` even at one window.
- **Training labels:** `{"from": {"constant": "<class>"}}` per file, so one class per file.
  **Validation:** `{"from": {"column": "label"}}`.
- **`primary` picks the objective:** `event.macro_f1` by default;
  `event.foreground_macro_f1` (the F1 over the events alone), `detection_recall`,
  `detection_precision`, `accuracy`.
- **Each row is scored once.** With overlapping windows, a window answers only for the
  rows since the previous window ended, collapsed by `downsampling`
  (`eval/scoring/by_time.rs`). At step 1 that is one row, so `majority_vote` scores
  exactly as `last_record` (checked on 37,623 test windows). The design rule, each window
  by the majority of its rows, has to be computed offline.
- **Trials that share window and step share one encoder pass,** computed inside the
  optimization (on `optimizer-runner-cuda`). Measured: the 4 metrics at window 64 took
  3–4 min (~21k windows); windows 16/32/64 × 4 metrics, 12 trials, 3 passes, 7 min. A
  random search over windows 16–84, 24 trials, cost a pass per trial: 41 min, and peaked
  at 0.8582 against the grid's 0.8588.
- **The platform draws distinct points at random,** unseeded: a categorical space with no
  more points than `max_trials` runs every point (a grid); a smaller budget or a range is
  a random search, and a rerun samples other points.
- **Deterministic:** the same optimization run again, from fresh uploads, gave every trial
  the same scores and confusion matrices.

## Promote, Evals

- **Promote** pins the trial's values, `events` and `background`, and points
  `models.classification_head` at an `aar_…` registry artifact (no `s3://` path, no
  download route). Promoted blueprints can't be deleted by a regular key (403): name them
  distinctively.
- **Choosing the key needs the admin role outside projects.** A promote with a `blueprint_key`
  from a developer (every free-trial user, 2026-10-29) answers 403, "choosing the `blueprint_key`
  of a promoted blueprint requires the admin role" (so a non-admin can't probe for keys in
  projects it can't see). Without one the platform keys the blueprint `<copy key>-otr_<trial id>`
  (`red-sample-base-otr_…` for the sample), and
  the `name` (a display label, what the console's "Blueprint name" sets) is still ours.
  `promote_and_test.py` sends no key unless `--blueprint-key` is given.
- **The free trial runs optimizations on GPU (always), evals and agent runs on GPU since
  2026-11-06 (CPU before), and agent serving on CPU, at most 3 jobs per org at once, each for
  at most 2 hours.**
  Further jobs queue, and a queued one already reports `running`. On 2026-10-30, on CPU, the
  sample's step-1 delivery (one 2,654-row file) took 28 min there against ~1 min on production, with
  the same scores; serving answered at a 340 ms median, as on production. A longer recording
  at step 1 can reach the 2-hour limit (`DeadlineExceeded`): deliver it at a larger step
  (`deliver.py --step N`) or in runs of at most N windows (`--max-windows-per-run N`). A rerun of `deliver.py` starts a new agent for a file whose agent failed.
- **An eval takes a blueprint and no value overrides:** it runs at the trial's window and step.
- **Predictions** carry `example`, `expected`, `predicted`, `correct`, `outcome` and `key`:
  no probabilities. `key.predicted` is the window's [start, end] in epoch seconds; order by
  it, since `input` is 0 on every record. An abstention is `outcome: "missed"` with a null
  `predicted`. Windows tile each file from row 0 at `step_size`. Until 2026-10-20 the
  records carried `gold`, `abstained` and a `row_index` instead.

## Packages, deployments and sessions

- **One project holds everything:** an optimization takes its project from the blueprint it
  searches, so `optimize.py` copies `red` into the project first (`POST
  /agents/blueprints/red/copy`); promoted blueprints, packages, deployments and sessions follow.
- **A package carries no values, and a session takes none** (any key is a 422,
  `invalid_session_values`: the classifier was fitted with it). It runs the promoted
  blueprint as it is: the trial's window and step, so delivery and serving are at the trial's step (a bundle could set
  `step_size: 1`). An output such as `output_embeddings` needs a blueprint of its own:
  created from the promoted document (without its `blueprint_id`) with the value changed, it keeps
  the same `aar_…` classifier (production, 2026-12-28, a developer key), where a copy with the
  override is a 400. The free trial refuses the create (403): there it is a 1-trial optimization
  at the trial's values plus the switch, promoted.
- **A batch deployment is ready at once; a serving one in seconds,** and it holds a serving
  worker until stopped.
- **Delete in order:** sessions, then the deployment (stopped), then the package; each holds
  the next. `GET /agents/deployments?package_id=` and `GET /agents/sessions?deployment_id=`
  find what a rerun replaced; an unknown filter parameter is ignored, not rejected.
- **Record an id before waiting on it:** a package that fails to build stays `failed`, and
  only its id lets you delete it.

## Bundles and agent runs (before packages and sessions)

- **A bundle on a promoted blueprint needs only `step_size`** (bundle values override the
  blueprint's); the prototypes, window, metric, `events` and `background` come with it.
- **Agent-run speed varies a lot.** The same 2,000–2,600-window runs went at ~4 windows/s
  in the morning and ~50 in the afternoon of 2026-10-13; earlier measurements were ~2.2.
  Optimize and Evals run elsewhere and were steadier (~90 windows/s).
- **Outputs can be cut short at `completed`:** download again until the last window
  reaches the input's end. **A `failed` status can hide a finished run:** check `/results`.
- **Agent runs and Evals agree:** delivered at step 1, the same rows give the same
  predictions as the eval (the same detections, at the same minute, and the same false
  alarms).
- **A bundle lists its own runs**: `GET /agents/instances?bundle_id=<bnd_…>`, every attempt
  included; a state file holding the last attempt per file misses the ones a rerun replaced.
- **A bundle that still has agents can't be deleted** (409), even when they are cancelled:
  delete its agents first. A running agent is cancelled first (`POST …/cancel` with `{}`).
- **`output_embeddings: true` works on a promoted blueprint's bundle,** in batch and served.
  Per channel, an `embedding_<channel>` (768-d) and an `embedding_<channel>_features` column,
  each cell a JSON list in the CSV. It is the only source of embeddings: trials and evals
  return metrics and predictions, and the promoted classifier (`aar_…`) has no download
  route, so its prototypes can't be read. The pump's 3 training files at step 4 (3,016
  windows) came to 255 MB of CSV, and ran in parallel on one bundle with checkpointing off
  (`runner_config.checkpointing`, both triggers 0). PC 1–2 of those embeddings explain
  32.5% and 4.0% of the variance and the class means sit where a local encoder's
  prototypes do (to within 0.1 on PC 1).

## Agent serving (through bundles: production 2026-10-29; first on Dev 2026-10-15 and 16, Staging 2026-10-23)

- **A running serving agent holds a serving worker** (Dev has 3, shared by everyone) until
  it is cancelled, or released after 20 minutes without a query; a query to a released agent
  answers 409.
- **The promoted blueprint is served as it is.** It reads and writes CSV; run in serving mode,
  the platform supplies an `atai-records` serving source and sink in their place, so a bundle
  of it with `step_size` 1 is all serving needs. Earlier versions of serve.py made a
  `<key>-served-records` copy with those connectors; a copy made before the connector change
  is refused.
- **Staging (2026-10-23):** the pump examples' replays matched batch on every window (316 /
  316 in the quickstart, 1,162 / 1,162 in the full example) at ~0.95 s median per query.
- **A query holds the whole window, and the agent keeps nothing between queries.** It numbers
  the rows 0, 1, 2… itself and answers with row indices for `start_timestamp` and
  `finish_timestamp`.
- **Production (2026-10-29):** the sample's 846 windows and the pump quickstart's 1,162
  matched batch on every state, probability, detection and false alarm.
- **Served equals batch, to the bit.** The pump examples' 1,162 windows (breakdowns #4 and
  #7) and the 1,023 of the live monitor's demo window, in both examples: every
  `predicted_state` and every probability identical (max difference 0), and the same
  detections and false alarms. The probabilities are 0 or 1 (nearest prototype), so the
  float32 noise between served and batch embeddings changes nothing.
- **Latency: ~0.45 s median per one-window query on production** (sample: 467 ms, p95
  0.7 s, worst 1.0 s; the quickstart 436 ms). Free-trial accounts serve on CPU only and can be
  slower. On Dev, 0.35–0.43 s depending on load (p95 0.4–0.6 s, worst 1.9 s). `output_embeddings` on the served bundle cost no measurable
  time (~0.3 s median in the live monitor's runs) and answers each window's 10 × 768
  embeddings too.
- **Listing:** `GET /agents/instances?status=running` filters on the server; `mode=serving`
  is silently ignored, so pick the serving agents client-side (`select(.mode=="serving")`).

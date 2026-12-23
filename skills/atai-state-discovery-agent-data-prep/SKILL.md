---
name: atai-state-discovery-agent-data-prep
description: >
  Prepare raw sensor recordings for Archetype AI's State Discovery agent (the `sd` blueprint),
  locally and with no API key: check each recording (cadence, clock jitter, gaps, missing
  values, stretches where nothing changes, a label column) and whether the recordings are
  comparable with each other, put each on an exact sample grid (short holes filled, gaps kept,
  nothing interpolated), keep one file per recording with the same channels, hold any labels
  back in a separate file, and check the set against sd's rules before uploading (window size,
  valid windows, embedding memory, size of the fit, files that can be told apart). Use when the
  user has raw sensor CSVs and wants to discover the operating states in them (the next step is
  `atai-state-discovery-agent`), or when an sd run failed, returned many invalid windows, or
  found states that follow the recording and not the machine. Do NOT use to prepare data for a
  labelled state classifier (`atai-operational-state-monitoring-agent-data-prep`), for anomaly
  discovery (`atai-label-free-anomaly-discovery-agent-data-prep`,
  `atai-anomaly-discovery-agent-data-prep`), for a named rare event
  (`atai-rare-event-detection-agent-data-prep`), or for client-side embeddings
  (`atai-newton-omega-model-data-prep`).
---

# State Discovery Data Prep: raw recordings → files sd can read together

The State Discovery agent (`sd`) reads **all your files in one session** and finds one set of states
across them. So the prep has two jobs:

1. **Make each file readable:** a timestamp column and numeric channels on an even grid, gaps left as
   gaps.
2. **Make the files belong together:** the same channels, in the same units, from sensors mounted the
   same way. Otherwise the clearest difference `sd` finds is which file a window came from.

No labels, no training split, no normalising: `sd` standardizes what it needs, over the session.

## When to Apply

- Raw sensor CSVs (text or epoch timestamps, a jittery clock, gaps) that should go through `sd`
- Choosing **the window** and **the channels**
- An `sd` run that failed, lost many windows, or found one state per file

**Do not use this skill when** the data has labelled states to learn from
([`atai-operational-state-monitoring-agent-data-prep`](../atai-operational-state-monitoring-agent-data-prep/SKILL.md)),
or you want to know what is unusual
([`atai-label-free-anomaly-discovery-agent-data-prep`](../atai-label-free-anomaly-discovery-agent-data-prep/SKILL.md)).

## Your input

One CSV per recording (plain or `.gz`), with a timestamp column and numeric channels.
- **Timestamps:** text, or epoch seconds, milliseconds, microseconds or nanoseconds, told apart by size.
- **Channels:** by default every numeric column except binary ones and ones named like a label. Name
  them with `--channels` in real use: counters and elapsed-time columns are numeric too.
- **A label column, if any,** never goes into `sd`'s input. `--label-col` keeps it apart.

## The steps (on the shipped sample)

```sh
cd references
pip install -r requirements.txt
S="sample_data/excavator_session_1.csv.gz sample_data/excavator_session_2.csv.gz"
C=acc_x_axis,acc_y_axis,acc_z_axis,gyr_x_axis,gyr_y_axis,gyr_z_axis
python preflight_raw.py --input $S --timestamp-col epoc --step-s 0.02 --channels $C
python prepare.py --input $S --timestamp-col epoc --step-s 0.02 --channels $C --label-col activity --out prepared
python preflight.py --prepared prepared --window 256
```

(In zsh, write the two file names out: it doesn't split `$S`.) The sample is two 13-minute recordings
from a motion sensor on an excavator's arm, in the dataset's own format.

### 1. `preflight_raw.py`: the raw data, before any decision

Read-only. Each WARN names the decision it leads to. **Expect:**

```
  WARN  excavator_session_1: cadence   steps 0.019 to 0.021 s, mean 0.01985; 71% are 5% or more off 0.02 -> prepare.py writes an exact grid
  PASS  excavator_session_1: gaps      none
  PASS  recordings comparable          no channel's level moves far between recordings
RESULT: PASS  (13 PASS, 2 WARN, 0 FAIL, 6 INFO)
```

- **Cadence.** `sd` marks a window invalid if any step is **more than 5%** off the window's median step.
  This sample sits exactly at 5% and would pass as it is; a clock that jitters a little more loses
  windows, possibly all of them.
- **Frozen stretches.** Nothing changing for half an hour is either a machine that is off, which is a
  state worth finding, or a stuck logger, which isn't. Only someone who knows the machine can say.
- **Recordings comparable.** A channel whose usual level shifts between files by over 3× its spread is
  flagged: different units, a moved sensor, or real.

### 2. `prepare.py`: one file per recording

1. **An exact grid.** Each row goes to a `--step-s` slot, the mean when two share one.
2. **Short holes filled, gaps kept.** Up to `--max-fill-s` (default 5 steps) takes the last value;
   anything longer stays a gap, and costs the window that crosses it. Rows with a missing value are
   dropped first, so they become holes.
3. **Frozen stretches kept,** unless `--cut-frozen-min 30`.
4. **Labels held back** in `prepared/labels/<file>.csv`: `timestamp,label`, a row each time it changes.

**Expect:**

```
  excavator_session_1.csv: 38,440 raw rows -> 38,157 at 0.02 s (12.7 min), 0 gap(s)
  excavator_session_2.csv: 38,440 raw rows -> 38,172 at 0.02 s (12.7 min), 0 gap(s)
```

### 3. `preflight.py`: will sd work on these files, together?

| check | why | fails or warns when |
|---|---|---|
| window size | Omega takes 16–1,024 samples | outside |
| columns, finite, increasing | what `sd` reads; every file needs the same channels | any broken |
| windows, per file | a window that crosses a gap is invalid | over 25% lost, or no full window |
| channels vary | a constant channel says nothing | constant in every file |
| files told apart | `sd`'s outputs don't name their file; they are matched by time | two files share their window times |
| valid windows | `sd` needs over 11 | 11 or fewer fail; under 200 warn |
| embeddings | windows × channels × 768 × 4 bytes, all held in memory | 512 MB or more: the session would fail |
| size of the fit | cost climbs steeply with the smaller of windows and channels × 768 | over 3,000 |

**Expect:** `RESULT: PASS  (14 PASS, 0 WARN, 0 FAIL, 0 INFO)`.

## Choosing the channels and the window

These two choices shape the states more than anything else here.

**Channels.** Keep the ones that change with what the machine *does* (speed, load, current,
vibration). Leave out:
- ones that follow something else: outside temperature, position, a compass heading, a battery level.
  `sd` would find "morning" and "afternoon";
- counters, elapsed time and set points that only ever climb or step;
- near-copies: two readings of the same thing count twice;
- as many as you can spare: each adds 768 numbers per window to the fit.

**Window** (rows = duration ÷ step):
- **Long enough to recognise a state:** a full cycle of a repeating motion, better a few.
- **Shorter than the shortest state you care about;** a window across a change belongs to neither.
- Unsure? Try two, a factor of 2–4 apart, and keep states that show up in both.

## Pitfalls

- **Joining recordings into one file.** The join is a gap, and which recording a state comes from is
  lost. Keep one file each; `sd` reads them together anyway.
- **Mixing machines or sensor positions.** States then follow the machine. Run each on its own first.
- **Normalising each file by itself.** It hides real differences in level between recordings.
- **Interpolating across gaps.** Smooth made-up data is easily a state of its own.
- **Leaving a label in as a channel.** `sd` would find the labels and look brilliant.

## File Layout

```
skills/atai-state-discovery-agent-data-prep/
├── SKILL.md
├── references/
│   ├── requirements.txt     numpy, pandas
│   ├── sd_prep.py           reading raw CSVs, the grid, sd's timing rule, the report
│   ├── preflight_raw.py     step 1: the raw recordings, read-only
│   ├── prepare.py           step 2: grid, gaps, channels, labels held back
│   ├── preflight.py         step 3: sd's rules, per file and for the session, read-only
│   └── sample_data/         two short raw recordings of an excavator's arm (CC BY 4.0)
└── tests/
    └── test_sd_prep.py      synthetic data, plus the sample end to end
```

No API key, no network. Outputs go to `prepared/` (git-ignored). Run the tests:
`python -m pytest skills/atai-state-discovery-agent-data-prep/tests -v`. Next step:
[`atai-state-discovery-agent`](../atai-state-discovery-agent/SKILL.md), whose sample is this skill's
output on this sample.

## Data attribution

The sample is derived from *Excavator Activity Recognition: Multi-Sensor IMU Dataset from
Post-Earthquake Demolition Operations* (Karatas & Budak, 2026,
[doi:10.5281/zenodo.23894433](https://doi.org/10.5281/zenodo.23894433)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Details:
[`references/sample_data/README.md`](references/sample_data/README.md).

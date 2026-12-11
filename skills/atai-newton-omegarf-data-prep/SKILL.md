---
name: atai-newton-omegarf-data-prep
description: >
  Turn raw radio-frequency recordings (SigMF, IQ files, `.sc16`/`.cfile`/CSV captures of
  bursts or bands) into the events OmegaRF embeds, locally and with no API key. Covers
  reading SigMF and sniffing the real sample type when the extension lies, choosing the
  event form within OmegaRF's 8,192 values (IQ slice, spectrum, spectrogram) so each
  event holds the signal, finding a burst's switch-on (narrowband onset) and its channel
  (centre to the channel grid, crop the band), not leaking the answer through centre
  frequency or level, dropping repeated captures, library/test roles by capture and
  recording order, 16-bit storage with a manifest and NOTICE, and two read-only preflights
  (raw bursts, and events against the route's rules). Use when the user has RF captures
  and is about to embed them with `atai-newton-omegarf-inference-api`, or when OmegaRF
  results look too good, too bad, or the API refuses the events. Do NOT use to call the
  API (`atai-newton-omegarf-inference-api`), or for real-valued sensor CSVs
  (`atai-newton-omega-model-data-prep`).
---

# OmegaRF Data Prep — Recordings → Events

OmegaRF embeds **events**: arrays of at most 8,192 values with labelled axes (see [`atai-newton-omegarf-inference-api`](../atai-newton-omegarf-inference-api/SKILL.md)). Most of the work in an RF project is deciding **what goes into each event**, and **proving nothing leaks** into it. The model call is the easy part.

This skill is the checklist from two quickstarts that went end to end, [WIDEFT](https://github.com/archetypeai/archetypeai-device-fingerprint-demo-inference-api) (147 devices, IQ bursts) and [DroneRF](https://github.com/archetypeai/archetypeai-drone-demo-inference-api) (drones, spectrograms). It also draws on two corpora that were dropped, ORACLE and UWB.

All of it runs locally, with numpy only.

## When to Apply

- RF recordings need to become OmegaRF events: bursts, captures, band recordings, in SigMF, raw IQ, or CSV.
- OmegaRF scores near chance, or suspiciously well.
- The API refused events (`400` token cap, `413` body size).
- You need library/test roles that a skeptical reader will accept.

**Not for:**
- calling the API: [`atai-newton-omegarf-inference-api`](../atai-newton-omegarf-inference-api/SKILL.md);
- real-valued sensor channels: [`atai-newton-omega-model-data-prep`](../atai-newton-omega-model-data-prep/SKILL.md).

## The pipeline

| Step | What | Function |
|---|---|---|
| 1 | Read the recordings into SigMF; check the sample type by content | `read_sigmf`, `write_sigmf`, `sniff_iq` |
| 2 | **Data preflight** on the raw bursts | `preflight.check_raw` |
| 3 | Drop repeated captures | `dedupe` |
| 4 | Find each burst in time (switch-on) and frequency (channel) | `onset`, `find_centre`, `band_snr_db`, `power_kept` |
| 5 | Cut the event: shift, crop the band, or make a spectrogram | `shift_crop`, `spectrogram_db`, `spectrum_db` |
| 6 | Store the numbers, the labels and a role per event; write a manifest and NOTICE | `to_int16`, `last_n_per_group`, `blocks`, `level` |
| 7 | **Event preflight**: every event against OmegaRF's rules | `preflight.check_events` / `python preflight.py prepared.npz` |

[`demo_prep.py`](references/demo_prep.py) runs all seven steps on a synthetic WIDEFT-like corpus in under a second:
- 4 devices, 49 bursts, one of them repeated;
- Bluetooth-like bursts that hop over 56 MHz.

```
  FAIL  no duplicate bursts                1 repeats: drop them before assigning roles (rf_prep.dedupe)
  INFO  power inside the event, uncentred  median 56% of a burst's power within 28 MHz of the recording's centre
  PASS  power inside the event, centred    median 100% after find_centre; 0 under half
d01: dropped 1 repeated burst(s)
switch-on found by onset() in 48 of 48 bursts: median +24 samples from the true 5000
...
  11 PASS, 0 WARN, 0 FAIL, 2 INFO
```

## 1. Read the recordings — and don't trust the extension

- **Convert to SigMF early.** SigMF is two files: `<name>.sigmf-data` holds raw samples only, and `<name>.sigmf-meta` is JSON with `core:datatype`, `core:sample_rate`, `core:frequency` (the tuning) and `annotations` (where each burst starts and how long it is). Every later step then reads one format. `write_sigmf` writes cf32_le or rf32_le.
- **Check the sample type against the data.** WIDEFT's burst files are named `.sc16` (complex int16), but they hold complex float32. Read as int16 they are noise-like garbage, and nothing fails. `sniff_iq(bytes)` tells the two apart: float32 read as float32 is finite with a sane magnitude.
- **Check the corpus against its paper.** Count captures per class, devices, bursts per capture and the sample rate. WIDEFT's index had 15 misspelled paths and two folders without a unit number. DroneRF's counts matched its paper exactly. A mismatch usually means a reading bug.

## 2. Choose the event form: what fits in 8,192 values

OmegaRF reads at most 8,192 positions per event (a complex sample counts once). That budget sets **how much time an event can see**:

| Form | Example | Time covered | When |
|---|---|---|---|
| complex IQ slice | `cf32_le [4096]` at 28 MS/s | **146 µs** | the distinguishing part is short and you know where it is: a switch-on transient, a preamble |
| two receivers' waveform | `rf32_le [2, 4096]` at 40 MS/s | 0.1 ms | rarely: short and costly (about 3× a 4,096-sample event) |
| spectrum | `rf32_le [2, 1024]` in dB | what its FFT reads | steady signals; cheap |
| **spectrogram** | `rf32_le [2, 32, 128]` in dB | **9.8 ms** | bursty or hopping signals whose timing matters: drones, frequency hoppers |

Pick the form so that **every event contains the thing that tells the classes apart**:
- **DroneRF:** drone bursts are 0.1–2 ms long with gaps of several ms, so raw 0.1 ms slices often held no drone.
  - The spectrogram (9.8 ms) beat the paper's own 0.05 ms spectrum by **24 points** of mean library accuracy.
  - It beat the raw waveform by 12 points.
- **WIDEFT:** the fingerprint is the **switch-on transient**. Each event is the 146 µs from 512 samples before it.

**Label the axes physically.**
- A spectrogram gets `CHANNEL`, `TIME` (`unit` `s`, `scale` the frame step) and `FREQUENCY` (`unit` `Hz`, `scale` the bin width), plus `phys: {"amp_log": "DB", "amp_role": "PSD", "lanes": [{"unit": "", "scale": 1.0}]}`.
- `spectrogram_db` returns the array and both steps.

## 3. Find the signal in time

- **Use the corpus's own timing when it has one.** WIDEFT places every switch-on at sample 5,000, with 5,000 samples of noise before and after each burst.
- **Check it, narrowband.** A broadband energy detector **failed on 2,507 WIDEFT bursts**: a 1 MHz Bluetooth burst barely raises the power of a 56 MHz recording.
  - `onset()` measures power in the burst's strongest 1 MHz band against the noise prefix.
  - On real WIDEFT bursts it lands a median of +24 samples from the documented switch-on, 90% within −232 to +88.
- **Start the event a little before the switch-on** (512 samples in WIDEFT), so the rise itself is inside.
- **Handle the odd short burst.** One WIDEFT burst was too short to start at 4,488. Cut it from its last 8,192 samples and say so in the NOTICE.

## 4. Find the signal in frequency — the step that made WIDEFT work

A recording's band is usually wider than the signal, and the signal isn't at its centre:
- WIDEFT records 56 MHz, and a Bluetooth device hops over 79 channels of 1 MHz.
- An event cropped to the middle 28 MHz kept only **11% of a median Bluetooth burst's power**: most events were noise.

The fix:
1. `find_centre(signal, fs, noise)`:
   - takes the excess spectrum (burst minus noise prefix);
   - finds its strongest 1 MHz band;
   - takes the power-weighted mean frequency within ±10 MHz, so a 20 MHz WiFi channel is centred as a whole;
   - rounds to the **channel grid** (1 MHz).
2. `shift_crop(x, fs, shift, 4096)` mixes that offset to zero and keeps the middle 4,096 FFT bins. The result is 4,096 samples at 28 MS/s (146 µs, the same span), and 28 MHz covers a whole WiFi channel.
3. `power_kept` checks the result. After centring, a median of **97%** of a burst's power was inside the event.

Why each part:
- **Round to the channel grid.** It keeps the transmitter's own frequency error (tens of kHz) in the event, and that error is part of its fingerprint. Centring to the exact peak would erase it.
- **Crop.** Halving the samples from 8,192 to 4,096 made each event **3× faster** to embed (0.8 s vs ~2.4 s) and lost nothing.
- **Set the TIME `scale` to 1/28e6 after the crop.** The wrong rate is accepted silently.

## 5. Don't send the answer

The model never sees labels, but an event can still carry them:
- **Channel.** Send the receiver's tuning as `labels.fc_hz`, never the tuning plus the shift you found. On WIDEFT, a classifier on the channel alone named the capture 9% of the time (chance 0.7%), and on channel plus level 33%. Keep the shift client-side, for plots.
- **Level.** When each class was recorded at its own level or distance, loudness alone names it:
  - DroneRF: background at rms ~3, drones at 60–700. Level alone detected a drone 83% of the time.
  - WIDEFT: one capture per device, at a fixed 5 cm in an anechoic chamber.

  Store each event's `level()` and report a **level-only reference** next to OmegaRF (the inference skill shows how). `check_prepared` prints how much more level varies between captures than within them.
- **Recording session.** If every class was recorded in one sitting, its events share the conditions (gain, distance, surroundings). No split removes that. Say so in the README, and don't claim the result transfers to other sites.

## 6. Duplicates and roles

- **Drop repeats before assigning roles.** A repeat split across library and test scores itself.
  - WIDEFT held **40 byte-identical burst files** inside captures, and 4 turned up in the first 30-burst sample.
  - `dedupe` keeps the first copy by content hash. Record how many were dropped (`repeats_skipped`).
- **Choose bursts evenly over the recording** (`evenly(100, 30)`), not the first 30. The first ones are often unusual.
- **Split by recording order, within each group.** `last_n_per_group(capture, rank, n_test)` makes each capture's last bursts the test (WIDEFT: 21 library and 9 test of 30), as a system deployed after a recording session would meet them.
  - When the question is "which capture?", every capture must be in both roles (check it).
  - When the question is "will this work on a new device?", hold out whole captures instead.
- **The group is the unit no two folds share.** DroneRF cut 4 events per segment and kept a segment's events on one side. The DroneRF paper cut pieces of one capture into both training and test, which is an easier test; its numbers are a reference, not like-for-like.
- **Cross-validate in blocks** of consecutive library events (`blocks(rank, 7)`), so selection is also scored on events recorded apart from its training.

## 7. Store, document, check

- **Store int16 + one scale per event** (`to_int16`). Rounding noise sat 96 dB below the signal, and the file is half the size of float32: WIDEFT's 4,410 events were 71 MB. `preflight` checks the rounding noise is < −50 dB.
- **Commit the prepared events** with:
  - a `manifest.json`: counts, roles, sample rate, sha256 of the file;
  - a `NOTICE.md`: the dataset's attribution and licence, and **every change made**: what was kept, how it was centred and cropped, odd cases.

  Users can then skip a multi-GB download and start at the event preflight.
- **Two preflights, both read-only, exit 1 only on FAIL:**
  - `check_raw`: finite, clipping, duplicates, burst length against the window, band SNR (≥ 10 dB in the strongest 1 MHz band), and power inside the event before and after centring.
  - `check_events` (or `python preflight.py prepared.npz --batch 8`):
    - what the route refuses: 8,192 values, bytes against shape × dtype, NaN, axes, 32 events, 2 MiB;
    - what quietly misleads: a TIME scale that doesn't match the rate, missing `fc_hz` or `bw_hz`;
    - batches over 8, which can exceed the time budget;
    - how many requests the embedding will take.

## Common Pitfalls

- **Broadband statistics hide narrow signals.** Broadband SNR and broadband onset detection both failed on Bluetooth. Measure in the signal's band (`band_snr_db`, `onset`).
- **A wrong time scale is accepted.** After cropping or resampling, the TIME `scale` is 1 / the new rate.
- **An empty FFT gives NaN.** `psd` refuses fewer samples than `nfft` instead of returning NaN. Use a smaller `nfft` for short noise prefixes.
- **Repeated files inflate the test score.** Dedupe by content, before roles.
- **Channel or level can stand in for identity.** Never send the found channel. Always report level-only.
- **A random split of events leaks** neighbouring, near-identical events across sides. Split by capture and order.
- **Some corpora don't suit the question.**
  - ORACLE (16 identical USRP radios at 5 MS/s, trained on one run and tested on another): a raw spectrum beat OmegaRF 51% to 19%.
  - UWB line-of-sight: the chip's own diagnostics already matched it.

  Before writing a quickstart around a dataset, probe it: a few hundred events, the baseline and level-only, on a split by capture.

## Local Setup

```bash
pip install -r skills/atai-newton-omegarf-data-prep/references/requirements.txt
cd skills/atai-newton-omegarf-data-prep/references
python demo_prep.py                                                     # synthetic corpus, end to end
python preflight.py ../../atai-newton-omegarf-inference-api/references/sample_data/wideft_sample.npz
```

## File Layout

```
skills/atai-newton-omegarf-data-prep/
├── SKILL.md
├── references/
│   ├── rf_prep.py        ← SigMF, sniff_iq, onset, find_centre, shift_crop, spectrogram, int16, dedupe, roles
│   ├── preflight.py      ← Report; check_raw, check_prepared, check_events; CLI on a prepared .npz
│   ├── demo_prep.py      ← the whole pipeline on a synthetic WIDEFT-like corpus
│   └── requirements.txt
└── tests/
    └── test_references.py
```

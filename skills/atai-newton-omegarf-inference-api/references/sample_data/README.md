# WIDEFT sample: 360 radio bursts from 12 devices

`wideft_sample.npz` holds 12 of the 147 captures prepared in the
[device-fingerprint quickstart](https://github.com/archetypeai/archetypeai-device-fingerprint-demo-inference-api),
with all 30 bursts each (360 events, 5.9 MB). The captures were picked before any embedding:
- **8 units of one model:** Apple AirPods A2031/A2032, Bluetooth (`c031`-`c038`). This is the hardest "which unit?" question in the corpus.
- **4 other devices:**
  - Aimson Q88, Bluetooth (`c002`);
  - Dell PP32LB, Bluetooth (`c047`);
  - Aimson Q88, WiFi (`c084`);
  - Apple A1367, WiFi (`c092`).

| Key | Shape | What |
|---|---|---|
| `iq` | `(360, 4096, 2)` int16 | I and Q of each event; samples = (I + jQ) × `scale` |
| `scale` | `(360,)` float32 | per-event scale |
| `fs_hz` | scalar | 28e6: the events' sample rate |
| `center_hz` | `(360,)` | the capture's tuned centre frequency (sent as `labels.fc_hz`) |
| `level` | `(360,)` | log10 rms after the switch-on (the level-only reference) |
| `capture`, `event` | `(360,)` str | `c031`, `c031_b004`, ... |
| `rank` | `(360,)` | the burst's place in its capture, in recording order (0-29) |
| `role` | `(360,)` str | `library` (ranks 0-20) or `test` (ranks 21-29) |
| `type`, `model_key` | `(360,)` str | Bluetooth / WiFi; type + make + model + band + protocol |

How each event was made (see the
[data-prep skill](../../../atai-newton-omegarf-data-prep/SKILL.md)):
1. Take 8,192 samples at 56 MS/s, starting 512 samples before the switch-on.
2. Centre the burst's power to the nearest MHz.
3. Keep the middle 28 MHz by FFT. The result is 4,096 complex samples at 28 MS/s (146 µs).

## Attribution

Derived from the **WIDEFT** corpus: Abu Bucker Siddik, Dawson Drake, Thomas Wilkinson, Phillip L. De Leon, Steven
Sandoval, Margaret Campos (2020), "WIDEFT: A Corpus of Radio Frequency Signals for Wireless Device Fingerprint
Research", Zenodo, v1.0.0, [doi:10.5281/zenodo.4116383](https://doi.org/10.5281/zenodo.4116383).

The corpus is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and so is this sample. The corpus's
authors do not endorse it.

The changes made are those listed in the quickstart's `data/prepared/NOTICE.md`, plus one more: only these 12
captures are kept.

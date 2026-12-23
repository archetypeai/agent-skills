# Sample data: two short recordings from an excavator's arm

- `excavator_session_1.csv`, `excavator_session_2.csv`: what the agent reads, the output of the data-prep
  skill's `prepare.py` on its sample. `timestamp` in epoch seconds every 0.02 s, then acceleration (g)
  and rotation (deg/s) on three axes each. About 13 minutes a file, no gaps, no labels.
- `labels/`: the dataset's activity labels, made from video, for `compare.py` only; the agent never sees
  them. A row each time the label changes.

## Attribution

Derived from Karatas, I., & Budak, A. (2026), *Excavator Activity Recognition: Multi-Sensor IMU Dataset
from Post-Earthquake Demolition Operations* (v1.0.0), Zenodo,
[doi:10.5281/zenodo.23894433](https://doi.org/10.5281/zenodo.23894433). The recordings were made during
demolition work after the earthquakes of 6 February 2023 in Türkiye.

Licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/),
like the original; not covered by this repository's licence. The authors are not involved in this sample
and do not endorse it.

**What was changed:** 13 minutes of each session kept; rows put on an exact 0.02 s grid (the mean where two
share a slot); the magnetometer and elapsed time left out; labels moved to files of their own.

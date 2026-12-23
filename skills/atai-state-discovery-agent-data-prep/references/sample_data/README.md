# Sample data: two short recordings from an excavator's arm

`excavator_session_1.csv.gz` and `excavator_session_2.csv.gz`: 38,440 rows each (about 13 minutes at
50 Hz) from the dataset's two labelled sessions, in its own format: an `activity` label made from
video, `epoc` (epoch milliseconds), `timestamp`, `elapsed`, and an accelerometer (g), gyroscope (deg/s)
and magnetometer (T), three axes each.

## Attribution

Derived from Karatas, I., & Budak, A. (2026), *Excavator Activity Recognition: Multi-Sensor IMU Dataset
from Post-Earthquake Demolition Operations* (v1.0.0), Zenodo,
[doi:10.5281/zenodo.23894433](https://doi.org/10.5281/zenodo.23894433). The recordings were made during
demolition work after the earthquakes of 6 February 2023 in Türkiye.

Licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/),
like the original; not covered by this repository's licence. The authors are not involved in this sample
and do not endorse it.

**What was changed:** only these rows were kept, and the files were compressed. Values and columns are as
published.

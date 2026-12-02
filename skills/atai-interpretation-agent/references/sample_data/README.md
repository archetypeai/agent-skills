# Sample data: one episode of an air-handling unit

One detection, ready to send: two hours of air-handling unit AHU1 when the Label-Free Anomaly
Discovery Agent (blueprint `od`) ranked it the most unusual stretch of the unit's six months, an ordinary
two hours of the same unit as the reference, and the context.

| file | what |
|---|---|
| `ahu1_window.csv` | 2019-06-11 10:00–11:55 UTC, 24 rows every 5 min, `timestamp` (epoch seconds) and 20 points |
| `ahu1_reference.csv` | 2019-06-12 09:55–11:50 UTC: valid, not flagged, a score at or under the unit's median, within 7 days and closest in time of day |
| `ahu1_context.json` | `sensor_metadata` for the 20 points (each command says what it drives) and `state_definitions`: `anomaly` says what stands out, in the points' own units; `normal` is the unit under its own control |
| `ahu1_expected_answer.json` | the agent's answer on production, 2026-12-01 (sampling is greedy: a rerun on the same model gives the same text) |

The contributing channels are `logic__real_value__fan_exahust_air` and `logic__real_value__fan_fresh_air`.
The fault label, read only after the agent answered: **dampers closed during the cooling regime**
(100% of the window). The fans stop running though they are commanded, because the dampers they
need open are shut.

These are the inputs of episode 1 of AHU1 in the
[CTU air-handling unit quickstart](https://github.com/archetypeai/interpretation-agent-example-ctu-ahu-quickstart),
which also shows how the episode was found and how the context was built.

## Attribution

Derived from **"Versatile AHU fault detection: design, field validation and practical
application"** (Nehasil, O., 2021; Czech Technical University in Prague; Mendeley Data, V1;
[doi:10.17632/jkw85sm4v4.1](https://doi.org/10.17632/jkw85sm4v4.1)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes made: the rows where the unit is on, without the first hour after each start-up; 20 of the
points; two 2-hour windows cut out; timestamps converted to epoch seconds (UTC); the context
written for this example.

#!/usr/bin/env python3
"""The states against labels you already have, and against simple clustering. Local; not part of the agent.

    python compare.py --out out --labels sample_data/labels

`--labels` holds one CSV per input file, by the same name: `timestamp,label`, each label holding until
the next row (what the data-prep skill's `prepare.py --label-col` writes). A window takes the label
that covers most of it; an empty label means none. Prints the windows per state and label, then four scores, for the agent and for a baseline: a Gaussian
mixture on each channel's mean and log spread, with as many groups as the agent found states.
  purity         share of windows whose label is the most common one in their state
  V-measure      do states hold one label, and labels one state?
  AMI, ARI       agreement corrected for chance: 0 is chance, 1 a perfect match
A label can rightly split into several states, so a low score isn't by itself a wrong answer.
Writes <out>/compare/compare.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, v_measure_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import load  # noqa: E402


def window_labels(s: pd.DataFrame, folder: Path) -> np.ndarray:
    out = np.empty(len(s), dtype=object)
    for name, g in s.groupby("file"):
        path = folder / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found: one label file per input file, by the same name")
        d = pd.read_csv(path, keep_default_na=False)
        t, label = d.timestamp.to_numpy(dtype=float), d.label.astype(str).to_numpy()
        for i, start, end in zip(g.index, g.start_timestamp, g.finish_timestamp):
            a, b = np.searchsorted(t, start + 1e-3, side="right"), np.searchsorted(t, end)
            edges = np.r_[start, t[a:b], end]
            held = pd.Series(np.diff(edges)).groupby([label[a - 1] if a else "", *label[a:b]]).sum()
            out[i] = held.idxmax()
    return out


def scores(label: np.ndarray, found: np.ndarray) -> dict:
    row = {"purity": pd.crosstab(found, label).max(axis=1).sum() / len(label), "v_measure": v_measure_score(label, found),
           "ami": adjusted_mutual_info_score(label, found), "ari": adjusted_rand_score(label, found)}
    return {k: round(float(v), 3) for k, v in row.items()}


def baseline(x: np.ndarray, k: int) -> np.ndarray:
    f = StandardScaler().fit_transform(np.hstack([x.mean(1), np.log(x.std(1) + 1e-6)]))
    return GaussianMixture(k, covariance_type="diag", n_init=3, reg_covar=1e-3, random_state=0).fit_predict(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--labels", type=Path, required=True, help="folder of <input file name>.csv: timestamp,label")
    a = ap.parse_args(argv)
    s, x, _ = load(a.out)
    label = window_labels(s, a.labels)
    known = label != ""
    s, x, label = s[known], x[known], label[known]
    if not len(s):
        raise SystemExit("no window has a label: do the label files use the input's timestamps?")
    state = s.state_id.to_numpy()
    k = len(set(state))
    table = pd.crosstab(pd.Series(state, name="state"), pd.Series(label, name="label"))
    result = {"windows": len(s), "states": k, "agent": scores(label, state), "baseline": scores(label, baseline(x, k)),
              "table": table.to_dict(orient="index")}
    print(f"{len(s):,} labelled windows; the most common label is {pd.Series(label).value_counts(normalize=True).iloc[0]:.0%} of them\n")
    print(table.to_string() + "\n")
    for who in ("agent", "baseline"):
        print(f"  {who:<9}" + "  ".join(f"{m} {q:.3f}" for m, q in result[who].items()))
    path = a.out / "compare" / "compare.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

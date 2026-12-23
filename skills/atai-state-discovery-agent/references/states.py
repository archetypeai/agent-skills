"""Shared by review.py, map.py and compare.py: the agent's states next to the windows they came from."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(out: Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """The valid windows' rows of states.csv, their values (window, row, channel), and the run's values."""
    path = out / "discover" / "states.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run discover.py")
    s, info = pd.read_csv(path), json.loads((out / "discover" / "inputs.json").read_text())
    v, x = info["values"], []
    w, step = v["window_size"], v["step_size"]
    for name, n in s.groupby("file", sort=False).size().items():
        d = pd.read_csv(info["files"][name])[v["data_columns"]].to_numpy(dtype=float)
        x.append(np.stack([d[i * step: i * step + w] for i in range(n)]))
    ok = ~s.invalid.astype(str).str.lower().eq("true").to_numpy()
    s["seconds"] = s.finish_timestamp - s.start_timestamp
    return s[ok].reset_index(drop=True), np.concatenate(x)[ok], v


def features(x: np.ndarray, channels: list[str]) -> pd.DataFrame:
    """Two plain numbers per channel and window: its level (mean) and its spread (std)."""
    return pd.DataFrame(np.hstack([x.mean(1), x.std(1)]), columns=[f"{c} level" for c in channels] + [f"{c} spread" for c in channels])


def names(path: Path | None) -> dict:
    return json.loads(path.read_text()) if path else {}

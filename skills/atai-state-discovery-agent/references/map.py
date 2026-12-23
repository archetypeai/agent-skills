#!/usr/bin/env python3
"""The Omega embeddings sd grouped, as a map coloured by its states. Local; not part of the agent.

    python map.py --out out          # after discover.py --embeddings

Embeddings are standardized and reduced to 32 dimensions with PCA, as sd does before it groups
them, then laid out in two with t-SNE. Dots near each other are similar windows; the axes and the
distance between groups mean nothing. Also prints how many of each window's 10 nearest neighbours
(in the 32 dimensions) share its state. The states were made from these same embeddings, so
neither is independent evidence for them. Writes <out>/map/map.svg and map.csv.
"""
from __future__ import annotations

import argparse
import sys
from html import escape
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import load, names  # noqa: E402

COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SIZE, SMALL, K = 560, 150, 10


def dots(xy: np.ndarray, size: float, x0: float, y0: float, colour: str, width: float) -> str:
    d = "".join(f"M{x0 + x * size:.1f} {y0 + y * size:.1f}h0" for x, y in xy)
    return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round" stroke-opacity=".75"/>'


def text(x: float, y: float, s: str, size: int = 12, weight: int = 400, colour: str = "#52514e", extra: str = "") -> str:
    return f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size}" font-weight="{weight}" fill="{colour}" {extra}>{escape(s)}</text>'


def draw(xy: np.ndarray, state: np.ndarray, given: dict) -> str:
    """One large map with every state named on it, and a small map per state: colour is never the only cue."""
    order = sorted(set(state), key=lambda q: -(state == q).sum())
    colour = {q: COLOURS[i] if i < len(COLOURS) else "#8a8984" for i, q in enumerate(order)}
    top, per_col = 56, 3
    out = [text(0, 16, f"{len(state):,} windows in Omega's embedding space, by the agent's state", 16, 600, "#0b0b0b"),
           text(0, 36, "Each dot is a window. Near dots are similar windows; the axes and the distance between groups mean nothing.")]
    out += [dots(xy[state == q], SIZE, 0, top, colour[q], 4) for q in order]
    for q in order:
        mine = xy[state == q]
        x, y = mine[np.square(mine - np.median(mine, 0)).sum(1).argmin()] * SIZE
        out.append(text(x, top + y + 4, q, 13, 600, "#0b0b0b",
                        'text-anchor="middle" paint-order="stroke" stroke="#ffffff" stroke-width="4"'))
    for i, q in enumerate(order):
        x0, y0 = SIZE + 40 + (i // per_col) * (SMALL + 50), top + (i % per_col) * (SMALL + 40)
        out += [f'<rect x="{x0}" y="{y0}" width="10" height="10" rx="2" fill="{colour[q]}"/>',
                text(x0 + 16, y0 + 9, given.get(q, q), 12, 600, "#0b0b0b"),
                dots(xy, SMALL, x0, y0 + 20, "#dddcd8", 1.8), dots(xy[state == q], SMALL, x0, y0 + 20, colour[q], 2)]
    w = SIZE + 40 + ((len(order) - 1) // per_col + 1) * (SMALL + 50)
    h = top + max(SIZE, per_col * (SMALL + 40))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-20 -10 {w + 40} {h + 30}" role="img" font-family="system-ui, sans-serif" '
            f'aria-label="Map of the windows, coloured by discovered state"><rect x="-20" y="-10" width="{w + 40}" '
            f'height="{h + 30}" fill="#ffffff"/>\n' + "\n".join(out) + "\n</svg>\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--names", type=Path, help="JSON of names you gave the states")
    a = ap.parse_args(argv)
    path = a.out / "embeddings.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found: run discover.py with --embeddings (a new --out and --key)")
    s, _, _ = load(a.out)
    e = np.load(path)["embeddings"]
    if len(e) != len(s):
        raise SystemExit(f"{len(e)} embeddings but {len(s)} valid windows: rerun discover.py")
    if len(s) < 3 * K:
        raise SystemExit(f"{len(s)} windows are too few to draw a map")
    z = StandardScaler().fit_transform(e.reshape(len(e), -1).astype(float))
    z = PCA(min(32, *z.shape), svd_solver="full").fit_transform(z)
    state = s.state_id.to_numpy()
    near = NearestNeighbors(n_neighbors=K).fit(z).kneighbors(return_distance=False)    # leaves the window itself out
    agree, chance = (state[near] == state[:, None]).mean(), sum(((state == q).mean()) ** 2 for q in set(state))
    xy = TSNE(2, perplexity=min(30, (len(z) - 1) // 3), init="pca", random_state=0).fit_transform(z)
    xy = (xy - xy.min(0)) / np.ptp(xy, axis=0)            # each axis fills the plot: neither has a unit
    out = a.out / "map"
    out.mkdir(parents=True, exist_ok=True)
    (out / "map.svg").write_text(draw(xy, state, names(a.names)))
    s.assign(x=xy[:, 0].round(4), y=xy[:, 1].round(4))[["file", "start_timestamp", "state_id", "x", "y"]].to_csv(
        out / "map.csv", index=False)
    print(f"{len(s):,} windows: {agree:.0%} of each window's {K} nearest neighbours share its state "
          f"({chance:.0%} by chance) -> {out / 'map.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

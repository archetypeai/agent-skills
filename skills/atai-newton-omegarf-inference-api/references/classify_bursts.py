#!/usr/bin/env python3
"""Name the transmitter from OmegaRF embeddings, against two references with no OmegaRF.

    python classify_bursts.py          # after embed_bursts.py

Two questions on the WIDEFT sample:
  device  which of the 12 captures sent this burst?                 chance 8.3%
  unit    which of 8 units of one model (Apple AirPods A2031/2)?    chance 12.5%

The encoder is frozen; a small readout is fitted on the embeddings: a linear probe (logistic
regression) or kNN (cosine). Settings are chosen on the library only, by cross-validation over
blocks of consecutive bursts (so a fold is scored on bursts recorded apart from its training),
then frozen, fitted on the whole library and scored once on the test (each capture's last 9
bursts). The references get the same readouts, chosen the same way:
  baseline    the burst's own numbers without OmegaRF: log power spectrum + amplitude envelope
  level only  one number per burst, its log rms: what loudness alone tells
"""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from embed_bursts import CACHE, build_events, load_sample
import omegarf_api as api

READOUTS = [("linear", c) for c in (0.01, 0.1, 1.0, 10.0)] + [("knn", k) for k in (1, 5)]
BLOCK = 7                  # library bursts per fold: 21 per capture -> 3 folds
UNIT_MODEL = "Bluetooth Apple A2031/A2032 2.4GHz"


def readout_model(r):
    kind, p = r
    if kind == "linear":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p, max_iter=3000))
    return KNeighborsClassifier(int(p), metric="cosine")


def describe(r) -> str:
    return f"linear C={r[1]:g}" if r[0] == "linear" else f"kNN k={int(r[1])}"


def baseline(samples: np.ndarray, parts: int = 512) -> np.ndarray:
    """Hand-made features from the very samples OmegaRF was sent: 512-band log spectrum + 512-step envelope."""
    spec = np.log10(np.abs(np.fft.fftshift(np.fft.fft(samples, axis=1), axes=1)) ** 2 + 1e-20)
    env = np.abs(samples)
    n = len(samples)
    return np.c_[spec.reshape(n, parts, -1).mean(2), env.reshape(n, parts, -1).mean(2)]


def accuracy(r, x, y, train, score) -> float:
    return float(np.mean(readout_model(r).fit(x[train], y[train]).predict(x[score]) == y[score]))


def cv(r, x, y, lib, fold) -> float:
    """Mean accuracy over folds of consecutive library bursts: train on the others, score one."""
    return float(np.mean([accuracy(r, x, y, lib & (fold != f), lib & (fold == f)) for f in sorted(set(fold[lib]))]))


def main() -> int:
    if not os.path.exists(CACHE):
        sys.exit(f"no {CACHE}: run embed_bursts.py first")
    d = load_sample()
    c = np.load(CACHE)
    if str(c["fingerprint"]) != api.fingerprint(build_events(d)):
        sys.exit(f"{CACHE} was made from other events: run embed_bursts.py --force")
    emb = c["embedding"] / np.linalg.norm(c["embedding"], axis=1, keepdims=True)
    sources = {"OmegaRF": emb, "baseline: spectrum + envelope": baseline(d["samples"]), "level only": d["level"][:, None]}
    lib, tst = d["role"] == "library", d["role"] == "test"
    fold = d["rank"] // BLOCK                 # rank = a burst's place in its capture, in recording order
    questions = {"device": np.ones(len(lib), bool), "unit": d["model_key"] == UNIT_MODEL}
    y = d["capture"]
    print(f"library {lib.sum()} bursts (choose: CV over folds of {BLOCK} consecutive bursts), test {tst.sum()} (scored once)")
    print(f"  {'':60s}{'device':>9s}{'unit':>9s}   (library CV of the chosen readout)")
    for name, x in sources.items():
        rs = [r for r in READOUTS if not (name == "level only" and r[0] == "knn")]
        best = {}
        for q, m in questions.items():
            scores = {r: cv(r, x, y, lib & m, fold) for r in rs}
            best[q] = max(scores, key=scores.get), max(scores.values())
        test = {q: accuracy(best[q][0], x, y, lib & m, tst & m) for q, m in questions.items()}
        label = f"{name} ({describe(best['device'][0])} / {describe(best['unit'][0])})"
        print(f"  {label:60s}{test['device']:>9.1%}{test['unit']:>9.1%}   "
              f"({best['device'][1]:.1%} / {best['unit'][1]:.1%})")
    print(f"  {'chance':60s}{1 / len(set(y)):>9.1%}{1 / len(set(y[questions['unit']])):>9.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

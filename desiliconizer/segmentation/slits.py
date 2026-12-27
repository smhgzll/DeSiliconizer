"""Colours of regions that lie between the same two edges of metal.

A few pixels from metal its blur and its coloured fringe shift every colour, by an amount that depends
on the width of the gap and on the side the light comes from. A model for the whole die averages over
all of that. Regions between the same two wires share it exactly, so they are compared with each other:
between two bus wires the p-type and the n-type surfaces differ by three times their spread, also where
the model for the whole die takes field for diffusion.
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from .classes import ND, NF

SLIT_CAP = 20.0


def between_edges(metal, tiles, stats, *, widest=34, inside=0.8, smallest=40):
    """Groups of regions that lie between the same two pieces of metal: [(tiles, place of the left edge)]."""
    ml = cv2.connectedComponents(metal, connectivity=4)[1]
    groups = defaultdict(list)
    for axis in (0, 1):
        T, M = (tiles, ml) if axis else (tiles.T, ml.T)
        h, w = T.shape
        col = np.arange(w, dtype=np.int32)
        left = np.maximum.accumulate(np.where(M > 0, col, -1), axis=1)
        right = np.minimum.accumulate(np.where(M > 0, col, w)[:, ::-1], axis=1)[:, ::-1]
        y, x = np.nonzero((T > 0) & (left >= 0) & (right < w) & (right - left - 1 <= widest))
        if not len(y):
            continue
        t, a, b = T[y, x], left[y, x], right[y, x]
        o = np.argsort(t, kind="stable")
        y, t, a, b = y[o], t[o], a[o], b[o]
        at = np.flatnonzero(np.r_[True, np.diff(t) > 0, True])
        for u, v in zip(at, at[1:]):
            k = int(t[u])
            if v - u < inside * stats[k, 4] or stats[k, 4] < smallest:
                continue
            i, j, row = int(np.median(a[u:v])), int(np.median(b[u:v])), int(np.median(y[u:v]))
            if M[row, i] and M[row, j]:
                groups[axis, int(M[row, i]), int(M[row, j]), round((j - i) / 4)].append((k, i))
    return [(np.array([q[0] for q in v]), np.array([q[1] for q in v])) for v in groups.values() if len(v) > 2]


def tile_colours(*stats):
    """Mean colours per region from (count, mean) per distance to metal, one pair per photo; NaN without pixels."""
    out = []
    for cnt, mean in stats:
        n = cnt.sum(1)
        out.append(np.where(n[:, None] > 0, (mean * cnt[..., None]).sum(1) / np.maximum(n, 1)[:, None], np.nan))
    return np.hstack(out)


def n_or_p(groups, colours, label, *, least=4, shift=4, spread=1.5, cap=SLIT_CAP):
    """Log-odds for an n-type surface (n field, n+) against a p-type one, for regions with enough neighbours of both."""
    n_type = (label == NF) | (label == ND)
    out = {}
    for k, left in groups:
        ok = np.isfinite(colours[k]).all(1)
        k, left = k[ok], left[ok]
        X, kind = colours[k], n_type[k]
        for i in range(len(k)):
            o = np.abs(left - left[i]) <= shift
            o[i] = False
            a, b = X[o & kind], X[o & ~kind]
            if min(len(a), len(b)) < least:
                continue
            var = (a.var(0) + b.var(0)) / 2 + spread ** 2
            far = [((X[i] - np.median(q, 0)) ** 2 / var).sum() / 2 for q in (a, b)]
            out[int(k[i])] = float(np.clip(far[1] - far[0], -cap, cap))
    return out

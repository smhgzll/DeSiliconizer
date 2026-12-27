"""Tiles that are copies of each other: equal shape, equal metal around them.

Chips repeat their cells, and colour evidence for one tile is often weak. Linking the
copies lets them share it, so that a row of an array cannot be read unlike the others.
"""
from __future__ import annotations

import cv2
import numpy as np


def tile_copies(metal, stats, *, window=192, scale=8, tol=4, min_corr=0.93, keep=4, min_area=150, max_size=400):
    """Pairs of tiles (a, b) and their similarity in 0..1."""
    x, y, w, h, area = (stats[:, k].astype(np.int64) for k in range(5))
    t = np.flatnonzero((area >= min_area) & (np.maximum(w, h) <= max_size))
    t = t[t > 0]
    if len(t) < 2:
        return np.zeros((0, 2), np.int64), np.zeros(0)
    n = window // scale
    small = cv2.blur(metal.astype(np.float32), (scale, scale))
    pad = window // 2 + scale
    small = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    cx, cy = x[t] + w[t] // 2 + pad, y[t] + h[t] // 2 + pad
    off = (np.arange(n) - n // 2) * scale + scale // 2
    p = small[(cy[:, None] + off)[:, :, None], (cx[:, None] + off)[:, None, :]].reshape(len(t), -1)
    p -= p.mean(1, keepdims=True)
    norm = np.linalg.norm(p, axis=1)
    p /= np.maximum(norm, 1e-6)[:, None]
    pairs, sims = [], []
    order = np.argsort(w[t], kind="stable")                  # only compare tiles of about equal width
    ws = w[t][order]
    for i0 in range(0, len(t), 512):
        i = order[i0:i0 + 512]
        lo, hi = np.searchsorted(ws, ws[i0] - tol), np.searchsorted(ws, ws[min(i0 + 511, len(t) - 1)] + tol, "right")
        j = order[lo:hi]
        c = p[i] @ p[j].T
        ok = (np.abs(w[t[i]][:, None] - w[t[j]][None]) <= tol) & (np.abs(h[t[i]][:, None] - h[t[j]][None]) <= tol)
        c[~ok | (i[:, None] == j[None])] = -1
        k = min(keep, c.shape[1])
        best = np.argpartition(-c, k - 1, axis=1)[:, :k]
        v = np.take_along_axis(c, best, 1)
        r, q = np.nonzero(v > min_corr)
        pairs.append(np.c_[t[i[r]], t[j[best[r, q]]]])
        sims.append(v[r, q])
    pairs, sims = np.vstack(pairs), np.concatenate(sims)
    a, b = pairs.min(1), pairs.max(1)
    key, first = np.unique(a * len(stats) + b, return_index=True)
    return np.c_[a, b][first], sims[first]

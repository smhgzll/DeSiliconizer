"""Pieces of one strip that dirt on the first photo has cut apart.

Between two neighbouring strips there is field, with an outline on either side. The clean photo of
the UM66T shows 99 % of all outlines away from metal (docs/BENCHMARKS.md): where two pieces of one
kind face each other and it shows nothing along the way, they are one.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.classes import ND, PD
from ..segmentation.tiles import find_runs


def one_piece(tiles, lab, metal, marks, *, limit=3.5, longest=16, least=6, clear=6):
    """[(tile, tile)] of strips that are parted on the first photo only."""
    strip = np.isin(lab, (PD, ND))
    r = find_runs(np.where(strip[tiles], tiles, 0).astype(np.int32), metal, max_gap=longest, min_len=least)
    soft = cv2.GaussianBlur(marks.astype(np.float32), (0, 0), 1)
    away = cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 3)
    out = []
    for i in np.flatnonzero((r.a != r.b) & (lab[r.a] == lab[r.b]) & (r.metal == 0)):
        s, e, p0, p1 = max(int(r.s[i]) - 2, 0), int(r.e[i]) + 3, int(r.p0[i]), int(r.p1[i]) + 1
        q = (slice(s, e), slice(p0, p1)) if r.axis[i] == 0 else (slice(p0, p1), slice(s, e))
        w, d = (soft[q], away[q]) if r.axis[i] == 0 else (soft[q].T, away[q].T)
        if np.median(d.min(0)) >= clear and np.median(w.max(0)) < limit:
            out.append((int(r.a[i]), int(r.b[i])))
    return out


def crumbs_at(bar, tiles, lab, kind, stats, *, reach=16, small=150, slack=3):
    """Small pieces of a strip right beside a strap and within its length: the strip it lies on."""
    x, y, w, h = bar
    T, (u, v, n, t) = (tiles, (x, y, w, h)) if w >= h else (tiles.T, (y, x, h, w))
    q = T[max(v - reach, 0):v + t + reach, max(u - slack, 0):u + n + slack]
    out = []
    for k in np.unique(q[q > 0]):
        if lab[k] == kind and stats[k, 4] < small:
            a, b = (stats[k, 0], stats[k, 2]) if w >= h else (stats[k, 1], stats[k, 3])
            if a >= u - slack and a + b <= u + n + slack:
                out.append(int(k))
    return out

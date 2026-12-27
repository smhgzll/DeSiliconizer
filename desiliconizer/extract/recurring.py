"""Regions that are read differently from the same region in every copy of the cell.

Layout repeats: a register is drawn once and placed many times. Where the metal round a region recurs
and all other regions round it are read alike, the region itself has to be of the same class too. If
several copies agree with each other and one differs, dirt or a faint outline has misled that one.

The neighbours have to agree as well, since p and n side of a cell often have the same metal.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np


def _windows(img, at, half, step):
    """Patches of ``2 * half`` px round the points, one row each, averaged over ``step`` px."""
    small = cv2.resize(img.astype(np.float32), None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA)
    k = half // step
    u, v = np.meshgrid(np.arange(-k, k), np.arange(-k, k))
    x, y = at[:, 0, None] / step + u.ravel()[None], at[:, 1, None] / step + v.ravel()[None]
    return cv2.remap(small, (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _aligned(a, b, slack):
    """(share of equal metal, dx, dy) for patch ``a`` within the larger patch ``b``, at the best shift of up to ``slack`` px."""
    lo, _, (x, y), _ = cv2.minMaxLoc(cv2.matchTemplate(b[::2, ::2], a[::2, ::2], cv2.TM_SQDIFF))
    return 1 - lo / (a.size / 4), 2 * x - slack, 2 * y - slack


def odd_ones(seg, metal, *, half=60, step=4, size=16, rough=0.6, slack=10, like=0.93, around=0.85, fill=0.7, copies=3, most=10, area=300, longest=130):
    """List of (region, class in the copies, regions there).

    ``like``: share of the metal within ``half`` px that has to be equal once aligned; ``around``: share of the
    labelled surroundings that has to agree; ``fill``: share of the region's own area that one class covers in a copy.
    ``most``: how many places are looked at closely, those with the most similar metal first.
    Dirt moves the borders of regions, so their size may differ by ``size`` px and their middle by ``slack``.
    """
    st, lab, T = seg.stats, seg.label, seg.tiles
    ok = np.flatnonzero((st[:, 4] >= area) & (st[:, 2:4].max(1) <= longest) & (st[:, 2:4].min(1) >= 10))
    ok = ok[ok > 0]
    if len(ok) <= copies:
        return []
    at = st[ok, :2] + st[ok, 2:4] / 2
    X = _windows(cv2.GaussianBlur((metal > 0).astype(np.float32), (0, 0), 4), at, half, step)
    X -= X.mean(1, keepdims=True)
    n = np.linalg.norm(X, axis=1)
    X /= np.maximum(n, 1e-6)[:, None]
    pad = half + slack + 8
    kind = np.where(T > 0, lab[T] + 1, 0).astype(np.uint8)
    kind, tiles, M = (cv2.copyMakeBorder(v, pad, pad, pad, pad, cv2.BORDER_CONSTANT) for v in (kind, T, (metal > 0).astype(np.uint8)))

    def patch(img, p, dx=0, dy=0, more=0):
        x, y, k = int(p[0]) + pad + dx, int(p[1]) + pad + dy, half + more
        return img[y - k:y + k, x - k:x + k]

    grid, out = defaultdict(list), []
    for i, t in enumerate(ok):
        grid[st[t, 2] // size, st[t, 3] // size].append(i)
    for (u, v), here in grid.items():
        near = np.array([j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in grid.get((u + a, v + b), ())])
        coarse = X[here] @ X[near].T
        for i, r in zip(here, coarse):
            t = ok[i]
            if n[i] < 1.0:                                    # bare silicon looks like bare silicon
                continue
            k = np.flatnonzero((r >= rough) & (ok[near] != t) & (np.abs(st[ok[near], 2:4].astype(int) - st[t, 2:4].astype(int)) <= size).all(1))
            j = near[k[np.argsort(-r[k])][:most]]
            if (lab[ok[j]] != lab[t]).sum() < copies:
                continue
            mine, own, m = patch(kind, at[i]), patch(tiles, at[i]) == t, patch(M, at[i])
            votes, same = [], False
            for q in j:
                score, dx, dy = _aligned(m, patch(M, at[q], more=slack), slack)
                if score < like:
                    continue
                b = patch(kind, at[q], dx, dy)
                both = (mine > 0) & (b > 0) & ~own
                if both.sum() < 800 or (mine[both] == b[both]).mean() < around:
                    continue
                c = np.bincount(b[own], minlength=5)[1:]
                if c.max() < fill * own.sum():
                    continue
                if c.argmax() == lab[t]:                     # read like here at least once: no odd one
                    same = True
                    break
                votes.append((int(c.argmax()), int(ok[q])))
            c = Counter(k for k, _ in votes)
            if not same and len(votes) >= copies and len(c) == 1:
                out.append((int(t), next(iter(c)), [q for _, q in votes]))
    return out

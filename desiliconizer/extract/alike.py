"""Places that look like a given one in the metal alone.

The copies of a cell in ``repeat`` are found by the gates and crossings around a place, and dirt
on the diffusion changes those. A clean photo of the metal shows the same cell whatever the state
of the silicon below it, so there the metal itself is searched for more of the same.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def look_alikes(metal, points, *, window=176, coarse=8, fine=2, loose=0.8, min_sim=0.93, wander=8, most=16):
    """For every point (x, y) an array (n, 3) of other places x, y and their similarity, best first.

    The metal within ``window`` px has to agree. A search on a coarse picture finds candidates,
    a finer one places them to ``fine`` px and decides.
    """
    half = window // 2
    pad = half + wander + 2 * coarse
    big = cv2.copyMakeBorder(metal.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    small = cv2.resize(big, (big.shape[1] // coarse, big.shape[0] // coarse), interpolation=cv2.INTER_AREA)
    sharp = cv2.resize(big, (big.shape[1] // fine, big.shape[0] // fine), interpolation=cv2.INTER_AREA)
    n, m, w = window // coarse, window // fine, wander // fine
    peak = np.ones((5, 5), np.uint8)

    def one(p):
        x, y = int(p[0]) + pad, int(p[1]) + pad
        i, j = round((y - half) / coarse), round((x - half) / coarse)
        t = small[i:i + n, j:j + n]
        if t.std() < 0.05:                                   # bare silicon or a plate looks like any other
            return np.zeros((0, 3))
        r = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
        v, u = np.nonzero((r > loose) & (r >= cv2.dilate(r, peak)))
        o = np.argsort(-r[v, u])[:most]
        a, b = (y - half) // fine, (x - half) // fine
        t = sharp[a:a + m, b:b + m]
        out = []
        for i2, j2 in zip(v[o], u[o]):
            a2, b2 = a + (int(i2) - i) * coarse // fine, b + (int(j2) - j) * coarse // fine
            if abs(a2 - a) < m // 4 and abs(b2 - b) < m // 4:      # itself
                continue
            q = sharp[max(a2 - w, 0):a2 + m + w, max(b2 - w, 0):b2 + m + w]
            if min(q.shape) < m:
                continue
            _, sim, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED))
            if sim >= min_sim:
                out.append((p[0] + (max(b2 - w, 0) + dx - b) * fine, p[1] + (max(a2 - w, 0) + dy - a) * fine, sim))
        return np.array(sorted(out, key=lambda q: -q[2])).reshape(-1, 3)

    with ThreadPoolExecutor() as pool:
        return list(pool.map(one, points))

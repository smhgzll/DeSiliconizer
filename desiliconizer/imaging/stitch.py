"""Join overlapping microscope fields into one die image.

Pairwise offsets come from phase correlation, all positions are then solved together
by weighted least squares, so errors do not add up along a row.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def _offset(a, b, dx, dy, search):
    """Refine the expected offset (dx, dy) of image b relative to a. Returns dx, dy, score."""
    h, w = a.shape
    x0, y0, x1, y1 = max(dx, 0), max(dy, 0), min(w, w + dx), min(h, h + dy)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return dx, dy, 0.0
    pa = a[y0:y1, x0:x1].astype(np.float32)
    pb = b[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.float32)
    win = cv2.createHanningWindow((pa.shape[1], pa.shape[0]), cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(pb, pa, win)
    if abs(sx) > search or abs(sy) > search:
        return dx, dy, 0.0
    ex, ey = dx + sx, dy + sy
    ix, iy = int(round(ex)), int(round(ey))
    x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(w, w + ix), min(h, h + iy)
    qa, qb = a[y0:y1, x0:x1], b[y0 - iy:y1 - iy, x0 - ix:x1 - ix]
    if qa.size < 1024:
        return dx, dy, 0.0
    c = float(np.corrcoef(qa.ravel()[::7], qb.ravel()[::7])[0, 1])
    return ex, ey, max(c, 0.0) if np.isfinite(c) else 0.0


def stitch(grid, overlap=0.2, *, search=0.15, min_score=0.3):
    """``grid`` is a list of rows of equally sized BGR images (None allowed).

    Returns (image, positions {(row, col): (x, y)}, list of weak joints).
    """
    cells = {(r, c): im for r, row in enumerate(grid) for c, im in enumerate(row) if im is not None}
    if not cells:
        raise ValueError("no images")
    h, w = next(iter(cells.values())).shape[:2]
    gray = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in cells.items()}
    sx, sy = int(w * (1 - overlap)), int(h * (1 - overlap))
    jobs = [((r, c), q, dx, dy) for r, c in cells for q, dx, dy in (((r, c + 1), sx, 0), ((r + 1, c), 0, sy)) if q in cells]
    with ThreadPoolExecutor() as ex:
        res = list(ex.map(lambda j: _offset(gray[j[0]], gray[j[1]], j[2], j[3], search * max(w, h)), jobs))
    ids = {k: i for i, k in enumerate(cells)}
    A, bx, by, weak = [], [], [], []
    for (p, q, dx, dy), (ex_, ey_, s) in zip(jobs, res):
        if s < min_score:
            weak.append((p, q, round(s, 3)))
        wt = max(s, 0.02) if s >= min_score else 0.02        # nominal position only
        row = np.zeros(len(ids))
        row[ids[q]], row[ids[p]] = wt, -wt
        A.append(row), bx.append(wt * ex_), by.append(wt * ey_)
    anchor = np.zeros(len(ids))
    anchor[0] = 1
    A = np.array(A + [anchor])
    X = np.linalg.lstsq(A, np.array(bx + [0]), rcond=None)[0]
    Y = np.linalg.lstsq(A, np.array(by + [0]), rcond=None)[0]
    X, Y = np.round(X - X.min()).astype(int), np.round(Y - Y.min()).astype(int)
    out = np.zeros((Y.max() + h, X.max() + w, 3), np.float32)
    wsum = np.zeros(out.shape[:2], np.float32)
    ramp = np.minimum(np.minimum(np.arange(w) + 1, w - np.arange(w))[None], np.minimum(np.arange(h) + 1, h - np.arange(h))[:, None])
    ramp = np.minimum(ramp / (0.5 * overlap * min(w, h) + 1), 1).astype(np.float32) ** 2 + 1e-4
    for k, im in cells.items():
        x, y = X[ids[k]], Y[ids[k]]
        out[y:y + h, x:x + w] += im * ramp[..., None]
        wsum[y:y + h, x:x + w] += ramp
    img = np.clip(out / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)
    return img, {k: (int(X[i]), int(Y[i])) for k, i in ids.items()}, weak

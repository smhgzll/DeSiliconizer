"""Shapes in the photograph to rectangles on a grid: the same wire always gets the same width.

Layouts of this kind consist of upright and level strips. Every strip is found from the lengths of the pixel runs across it,
which stay the same along a wire, and gets the median of its edges. Rounded corners, necks and dirt at the rim fall away.
All coordinates that leave this module are whole numbers of ``unit`` pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

EVEN = 3.5                  # px by which the edges of one strip may differ
HOLE = 60                   # px along a strip that crossing strips may hide
WIDE = 46                   # px; what is wider is a plate


def _runs(m):
    """(line, start, end) of the runs in every row, sorted."""
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    a, b = np.argwhere(d == 1), np.argwhere(d == -1)
    return np.c_[a[:, 0], a[:, 1], b[:, 1]]


def _chains(m, longest):
    """Strips along the columns of ``m``: [first row, end row, left, right], from runs across them that follow each other."""
    r = _runs(m)
    r = r[r[:, 2] - r[:, 1] <= longest]
    open_, out = [], []
    at = np.searchsorted(r[:, 0], np.arange(m.shape[0] + 1))
    for y in range(m.shape[0]):
        rows = r[at[y]:at[y + 1]]
        used = np.zeros(len(rows), bool)
        still = []
        for c in open_:
            a, b = c["e"]
            k = np.flatnonzero(~used & (np.abs(rows[:, 1] - a) <= 2) & (np.abs(rows[:, 2] - b) <= 2)) if len(rows) else ()
            if len(k):
                q = rows[k[0]]
                used[k[0]] = True
                c["a"].append(q[1]), c["b"].append(q[2])
                c["e"] = (0.7 * a + 0.3 * q[1], 0.7 * b + 0.3 * q[2])
                still.append(c)
            else:
                out.append(c)
        for q in rows[~used]:
            still.append(dict(y=y, a=[q[1]], b=[q[2]], e=(q[1], q[2])))
        open_ = still
    out += open_
    return [(c["y"], c["y"] + len(c["a"]), float(np.median(c["a"])), float(np.median(c["b"]))) for c in out if len(c["a"]) >= 3]


def _join(ch, m):
    """Pieces in line, with nothing but the same shape between them, are one strip."""
    ch = sorted(ch)
    out = []
    for y0, y1, a, b in ch:
        for q in reversed(out):
            if y0 - q[1] <= HOLE and abs(q[2] - a) <= EVEN and abs(q[3] - b) <= EVEN and y0 >= q[1] - 2:
                x0, x1 = int(round(max(a, q[2]) + 1)), int(round(min(b, q[3]) - 1))
                if y0 <= q[1] or x1 > x0 and m[q[1]:y0, x0:x1].mean() > 0.97:
                    n0, n1 = q[4], y1 - y0
                    q[2], q[3] = (q[2] * n0 + a * n1) / (n0 + n1), (q[3] * n0 + b * n1) / (n0 + n1)
                    q[1], q[4] = max(q[1], y1), n0 + n1
                    break
        else:
            out.append([y0, y1, a, b, y1 - y0])
    return out


def _stretch(q, m):
    """Move both ends on while the middle of the strip stays inside the shape: into the strips that it meets."""
    y0, y1, a, b, _ = q
    w = b - a
    x0, x1 = int(round(a + 0.25 * w)), max(int(round(b - 0.25 * w)), int(round(a + 0.25 * w)) + 1)
    full = m[:, x0:x1].all(1)
    while y0 > 0 and full[y0 - 1]:
        y0 -= 1
    while y1 < len(full) and full[y1]:
        y1 += 1
    return [y0, y1, a, b]


def _filled(m, widest=16):
    """The shape without its narrow holes: dirt on a pad. The slits of a folded gate are wider."""
    n, lbl, _, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    if n < 2:
        return m
    core = cv2.erode(np.pad((~m).astype(np.uint8), 1, constant_values=1), np.ones((widest, widest), np.uint8), borderValue=1)[1:-1, 1:-1]
    keep = np.zeros(n, bool)
    keep[np.unique(lbl[core > 0])] = True
    return m | ~keep[lbl]


def _plates(m):
    """Rectangles for the parts of a shape wider than any wire."""
    p = np.pad(_filled(m).astype(np.uint8), WIDE)
    p = cv2.morphologyEx(p, cv2.MORPH_OPEN, np.ones((WIDE, WIDE), np.uint8))[WIDE:-WIDE, WIDE:-WIDE]
    out = []
    n, lbl, st, _ = cv2.connectedComponentsWithStats(p, connectivity=4)
    for k in range(1, n):
        x, y, w, h, _ = st[k]
        left = (lbl[y:y + h, x:x + w] == k).astype(np.uint8)
        s = 4 if max(w, h) < 800 else 8
        for _ in range(10):
            small = cv2.resize(left, (max(w // s, 1), max(h // s, 1)), interpolation=cv2.INTER_AREA)
            y0, x0, y1, x1 = (v * s for v in _largest(small > 0))
            if min(y1 - y0, x1 - x0) < 0.6 * WIDE:
                break
            x1, y1 = w if w - x1 < 2 * s else x1, h if h - y1 < 2 * s else y1
            out.append((x + x0, y + y0, x + x1, y + y1))
            left[max(y0 - s, 0):y1 + s, max(x0 - s, 0):x1 + s] = 0
            left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return out


def _largest(m):
    """Largest rectangle inside a mask: y0, x0, y1, x1."""
    h, best, area = np.zeros(m.shape[1] + 1, int), (0, 0, 0, 0), 0
    for y, row in enumerate(m):
        h[:-1] = (h[:-1] + 1) * row
        stack = []
        for x in range(len(h)):
            start = x
            while stack and stack[-1][1] >= h[x]:
                start, t = stack.pop()
                if t * (x - start) > area:
                    area, best = t * (x - start), (y + 1 - t, start, y + 1, x)
            stack.append((start, h[x]))
    return best


def rectangles(m):
    """[(x0, y0, x1, y1, upright?)] in pixels that together cover the shape. ``upright`` is None for a plate."""
    m = m.astype(bool)
    found = [(*q, None) for q in (_plates(m) if min(m.shape) >= WIDE else [])]
    cand = []
    for up, a in ((True, m), (False, m.T)):
        for q in _join(_chains(a, WIDE * 1.3), a):
            y0, y1, x0, x1 = _stretch(q, a)
            w, seen = x1 - x0, q[4]
            if w >= 5 and seen >= min(0.55 * w, 14) and y1 - y0 >= 0.8 * w:
                cand.append((seen, (x0, y0, x1, y1, True) if up else (y0, x0, y1, x1, False)))
    # longest first; a strip that says nothing new is left out
    done = np.zeros(m.shape, bool)
    box = lambda q: (slice(max(int(round(q[1])), 0), int(round(q[3]))), slice(max(int(round(q[0])), 0), int(round(q[2]))))            # noqa: E731
    for q in found:
        done[box(q)] = True
    for _, q in sorted(cand, key=lambda c: -c[0]):
        s = box(q)
        new = m[s] & ~done[s]
        w = min(q[2] - q[0], q[3] - q[1])
        # what is new has to be more than a rim
        thick = min(np.ptp(np.flatnonzero(new.any(k))) + 1 if new.any() else 0 for k in (0, 1))
        if new.sum() >= max(0.35 * w * w, 40) and thick >= 0.45 * w:
            found.append(q)
            done[s] = True
    left = cv2.morphologyEx((m & ~done).astype(np.uint8), cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(left, connectivity=4)
    for k in range(1, n):
        x, y, w, h, a = st[k]
        rest = lbl[y:y + h, x:x + w] == k
        while a >= 90:
            y0, x0, y1, x1 = _largest(rest)
            if (y1 - y0) * (x1 - x0) < 90:
                break
            found.append((x + x0, y + y0, x + x1, y + y1, y1 - y0 > x1 - x0))
            rest[y0:y1, x0:x1] = False
            a = rest.sum()
    if not found and m.any():
        ys, xs = np.nonzero(m)
        found.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, bool(np.ptp(ys) > np.ptp(xs))))
    return found

"""Strips of p silicon that carry a net below wires and look like bare p field on the way.

Such a strip ends in p+ on both sides, below or beside the wires that hide the seams, and no
outline parts it from them. Whether its middle is p+ too or only as deep as a well makes a
difference for its resistance, not for what it joins. So it is read as p+ and reported.

The size of a region says nothing about the strip if that turns a corner. What counts is its
width right beside each wire.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.classes import PD, PF
from .lengthwise import line_across

WIDE_PX = 60                 # a strip; wells are wider
FIT_PX = 6                   # how well both sides of a wire line up
WIDTH_PX = 20, 95


def _beside(tiles, t, axis, line, p, step, *, reach=140):
    """Extent of tile ``t`` around ``p``, on the lines 3 to 7 px from the wire at ``line``; None if it is not there."""
    lo, hi, at = None, None, max(p - reach, 0)
    for k in (3, 5, 7):
        q = line + step * k
        if not 0 <= q < tiles.shape[axis]:
            continue
        row = (tiles[q] if axis == 0 else tiles[:, q])[at:p + reach] == t
        if not row[p - at]:
            continue
        no = np.flatnonzero(~row)
        a, b = no[no < p - at], no[no > p - at]
        a, b = at + (a[-1] + 1 if len(a) else 0), at + (b[0] if len(b) else len(row))
        lo, hi = a if lo is None else min(lo, a), b if hi is None else max(hi, b)
    return None if lo is None else (lo, hi)


def lines_up(tiles, runs, i, *, fit=5):
    """Do both regions of run ``i`` have the same sides right beside the wire between them?"""
    axis, p = int(runs.axis[i]), int(runs.p0[i] + runs.p1[i]) // 2
    u, v = _beside(tiles, runs.a[i], axis, int(runs.s[i]), p, -1), _beside(tiles, runs.b[i], axis, int(runs.e[i]), p, 1)
    return bool(u and v and max(abs(u[0] - v[0]), abs(u[1] - v[1])) <= fit and WIDTH_PX[0] <= min(u[1] - u[0], v[1] - v[0]) <= WIDTH_PX[1])


def narrows(stats, metal, depth, marks, a, b, box, axis, *, line=6.0, fit=3, least=8):
    """Does a strip narrow on one side below a wire that lies over its whole width there?

    Beside the metal an outline then parts the wide piece from the narrow one, as it does two strips that
    lie side by side. But one side of the strip stays in line, the narrow piece lies within the width of the
    wide one, and the clean photo shows no line across below the metal.
    """
    (la, wa), (lb, wb) = ((int(stats[t, axis]), int(stats[t, 2 + axis])) for t in (a, b))
    left, right = lb - la, lb + wb - la - wa
    if min(abs(left), abs(right)) > fit:
        return False
    M = metal[box[1]:box[3], box[0]:box[2]]
    rows = np.flatnonzero(((M if axis == 0 else M.T) > 0).mean(1) > 0.9)
    if len(rows) < least or rows[-1] - rows[0] + 1 != len(rows):
        return False
    u, v = int(rows[0]), int(rows[-1]) + 1
    inner = (box[0], box[1] + u, box[2], box[1] + v) if axis == 0 else (box[0] + u, box[1], box[0] + v, box[3])
    return line_across(marks, depth, inner, axis) < line


def open_ends(seg, marks, *, gap=13, least=8, line=8.0):
    """Pairs (p field, p+) that touch away from metal with no outline between them in the clean photo.

    The edge of p+ always shows there, so both are one strip that turns a corner.
    """
    r, lab, out = seg.runs, seg.label, []
    kinds = np.stack([lab[r.a], lab[r.b]])
    for i in np.flatnonzero((r.metal == 0) & (r.e - r.s <= gap) & (r.length >= least) & (kinds.min(0) == min(PF, PD)) & (kinds.max(0) == max(PF, PD))):
        s, e, p, q = int(r.s[i]), int(r.e[i]) + 1, int(r.p0[i]), int(r.p1[i]) + 1
        N = marks[s:e, p:q] if r.axis[i] == 0 else marks[p:q, s:e].T
        if np.median(N.max(0)) < line:
            a, b = int(r.a[i]), int(r.b[i])
            out.append((a, b) if lab[a] == PF else (b, a))
    return out


def underpasses(seg, marks=None):
    """List of (tile, tiles at its ends, box) of the p field strips that go on as p+ at two ends or more."""
    r, lab, ends = seg.runs, seg.label, {}
    kinds = np.stack([lab[r.a], lab[r.b]])
    cand = (r.metal >= 8) & (r.e - r.s <= r.metal + 34) & (r.length >= 12) & (kinds.min(0) == min(PF, PD)) & (kinds.max(0) == max(PF, PD))
    for i in np.flatnonzero(cand):
        a, b = int(r.a[i]), int(r.b[i])
        if lines_up(seg.tiles, r, i, fit=FIT_PX):
            w, end = (a, b) if lab[a] == PF else (b, a)
            ends.setdefault(w, set()).add(end)
    for w, end in open_ends(seg, marks) if marks is not None else ():
        ends.setdefault(w, set()).add(end)
    out = []
    for t, e in ends.items():
        x, y, w, h = (int(q) for q in seg.stats[t, :4])
        shape = np.pad((seg.tiles[y:y + h, x:x + w] == t).astype(np.uint8), 1)
        if len(e) >= 2 and 2 * cv2.distanceTransform(shape, cv2.DIST_L2, 5).max() <= WIDE_PX:
            out.append((t, sorted(e), (x, y, x + w, y + h)))
    return out

"""Diffusion that goes on below a wire running along it.

A wire that crosses a strip covers a short piece of it, and both sides face each other. Where the
wire bends and runs along the strip for a while, the strip is out of sight for longer than any gate
is long. A second photo can show outlines below metal. If the strip ended there, and another one
began, two outlines would cross the way between them.

Below thin wires 97 % of the outlines show in the clean photo of the UM66T, and 80 % of the places
without one stay below the same limit (docs/BENCHMARKS.md). A join that is not there would connect
two nets, so the place has to look the same in several copies of the cell as well.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..segmentation.metalgate import ND, PD
from .repeat import metal_twins


@dataclass
class Way:
    a: int
    b: int
    axis: int
    box: tuple
    line: float        # strongest outline right across the way


def _width(metal, box, axis, *, reach=40):
    """Median width of the metal right across the way, counted from the middle of the way."""
    M, (x0, y0, x1, y1) = (metal, box) if axis == 0 else (metal.T, (box[1], box[0], box[3], box[2]))
    c, lo = (x0 + x1) // 2, max((x0 + x1) // 2 - reach, 0)
    w = M[y0:y1, lo:c + reach] > 0
    left = np.cumprod(w[:, :c - lo + 1][:, ::-1], 1).sum(1)
    right = np.cumprod(w[:, c - lo:], 1).sum(1)
    return float(np.median(np.maximum(left + right - 1, 0)))


def line_across(marks, depth, box, axis, *, clear=4):
    """Strongest outline that runs along a wire below it; ``depth`` is the distance to the metal's edge.

    Below wires of 10 to 17 px, 1 % of the outlines and 59 % of the places without one stay at 3 or less.
    """
    w = slice(box[1], box[3]), slice(box[0], box[2])
    M, D = (marks[w], depth[w]) if axis == 0 else (marks[w].T, depth[w].T)
    inside = np.ma.masked_array(M, D < clear)                # clear of the metal's own edges
    return float(np.ma.median(inside, axis=1).filled(0).max()) if inside.count() else np.inf


def ways(seg, metal, marks, *, longer=46, length=7, narrow=18, solid=0.8):
    """Pairs of strips of one type with a wire along the way from one to the other.

    The wire is narrower than any gate: the fingers of a wide transistor lie the same way.
    """
    r, lab = seg.runs, seg.label
    dt = cv2.distanceTransform((metal > 0).astype(np.uint8), cv2.DIST_L2, 3)
    ok = (r.metal > longer) & (r.a != r.b) & (r.length >= length) & np.isin(lab[r.a], (PD, ND)) & (lab[r.a] == lab[r.b])
    out = []
    for i in np.flatnonzero(ok):
        s, e, p, q = int(r.s[i]) + 1, int(r.e[i]), int(r.p0[i]), int(r.p1[i]) + 1
        box = (p, s, q, e) if r.axis[i] == 0 else (s, p, e, q)
        w = slice(box[1], box[3]), slice(box[0], box[2])
        if (dt[w] > 0).mean() < solid or _width(metal, box, r.axis[i]) >= narrow:
            continue
        out.append(Way(int(r.a[i]), int(r.b[i]), int(r.axis[i]), tuple(int(v) for v in box), line_across(marks, dt, box, r.axis[i])))
    return out


def passages(seg, metal, marks, *, most=6.0, pooled=5.0, least=4, **kw):
    """The ``ways`` without an outline in any copy of the cell: list of (way, number of copies)."""
    if marks is None:
        return []
    found = ways(seg, metal, marks, **kw)
    out = []
    for w, twins in zip(found, metal_twins(metal, found, seg.label)):
        lines = [w.line] + [found[k].line for k in twins]
        if len(lines) >= least and w.line <= most and np.median(lines) <= pooled:
            out.append((w, len(lines)))
    return out

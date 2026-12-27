"""Transistors whose gate wire arrives over one strip and leaves over the other.

In a stack of parallel transistors every gate is a wide tab between two strips. Where the wires
follow each other closely, the wire comes in over the source, low on the tab, and leaves over the
drain, high on it. No line across the tab then sees both strips: one of them is always below the
wire. Taken with what is known to go on below the wires, both strips face each other again.

At the end of the stack one strip stops below the wire, so only half of that is to be seen. The
metal tells the rest: a tab fills the way between the strips over more than twice the width of the
wire, and ends. The corner of a wire does not (docs/BENCHMARKS.md).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..segmentation.classes import ND, PD
from ..segmentation.tiles import find_runs


def _strips(sites, n):
    """Tile -> strip: tiles that a wire crosses are one strip."""
    up = np.arange(n)

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for s in sites:
        if s.kind == "cross":
            up[find(s.a)] = find(s.b)
    return np.array([find(i) for i in range(n)])


def _tab(on, s, e, p, *, shade=12, solid=0.95):
    """Rows around ``p`` that the metal fills from strip to strip: (first, last + 1)."""
    def full(k):
        return 0 <= k < len(on) and on[k, s + shade:e - shade].mean() >= solid
    if e - s <= 2 * shade or not full(p):
        return p, p
    u = v = p
    while full(u - 1):
        u -= 1
    while full(v + 1):
        v += 1
    return u, v + 1


def staggered_gates(tiles, lab, metal, ml, sites, *, longest=70, least=18, step=6, near=6, tab=(26, 50), widest=18):
    """(metal, tile, tile, box, axis) of channels between two strips that a wire covers in turn."""
    n = len(lab)
    strip = _strips(sites, n)
    crossed = [s for s in sites if s.kind == "cross" and lab[s.a] in (PD, ND)]
    known = {(s.metal, *sorted((strip[s.a], strip[s.b]))) for s in sites if s.kind == "gate"}
    L = np.where(np.isin(lab, (PD, ND))[tiles], tiles, 0).astype(np.int32)
    for i, s in enumerate(crossed):
        x0, y0, x1, y1 = s.box
        w = L[y0:y1, x0:x1]
        w[(ml[y0:y1, x0:x1] == s.metal) & (w == 0)] = n + i
    r = find_runs(L, metal, max_gap=longest)
    tile = np.concatenate([np.arange(n), [s.a for s in crossed]]).astype(np.int64)
    over = np.concatenate([np.zeros(n, np.int64), [s.metal for s in crossed]]).astype(np.int64)
    a, b = tile[r.a], tile[r.b]
    ok = ((r.a >= n) != (r.b >= n)) & (lab[a] == lab[b]) & (strip[a] != strip[b]) & (r.metal >= least) & (r.length >= step)
    half = defaultdict(lambda: ([], []))
    for i in np.flatnonzero(ok):
        m = int(max(over[r.a[i]], over[r.b[i]]))
        half[m, int(r.axis[i]), int(strip[a[i]]), int(strip[b[i]])][int(r.b[i] >= n)].append(i)
    out = []
    for (m, axis, u, v), (low, high) in half.items():
        if (m, *sorted((u, v))) in known:
            continue
        before = len(out)
        for i in low:                                        # here the strip on the low side is below the wire
            for j in high:                                   # and here the one on the high side
                p0, p1 = min(r.p0[i], r.p0[j]), max(r.p1[i], r.p1[j]) + 1
                if max(r.p0[i], r.p0[j]) - min(r.p1[i], r.p1[j]) - 1 > near or p1 - p0 < least:
                    continue
                s, e = int(max(r.s[i], r.s[j])) + 1, int(min(r.e[i], r.e[j]))
                box = (int(p0), s, int(p1), e) if axis == 0 else (s, int(p0), e, int(p1))
                if e - s >= 12 and (ml[box[1]:box[3], box[0]:box[2]] == m).mean() >= 0.6:
                    out.append((m, int(a[j]), int(b[i]), box, axis))
        for i in low + high if len(out) == before else ():
            s, e, p = int(r.s[i]) + 1, int(r.e[i]), int(r.p0[i] + r.p1[i]) // 2
            c = crossed[max(r.a[i], r.b[i]) - n].box
            q = ml[c[1]:c[3], c[0]:c[2]] == m
            top = max(p - 2 * tab[1], 0)
            p0, p1 = (top + v for v in _tab((ml if axis == 1 else ml.T)[top:p + 2 * tab[1], s:e] == m, 0, e - s, p - top))
            if e - s >= least + 16 and np.median(q.sum(1 - axis)) <= widest and tab[0] <= p1 - p0 <= tab[1]:
                out.append((m, int(a[i]), int(b[i]), (int(p0), s, int(p1), e) if axis == 0 else (s, int(p0), e, int(p1)), axis))
                break
    return out

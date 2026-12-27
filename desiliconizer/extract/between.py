"""Strips that go on below two wires, but were lost in the slit between them.

A slit between two wires is hardly wider than the outlines that run along it. Dirt or a faint outline there makes
the strip fall to pieces, or run into the field beside it. It is a strip all the same if it is in line on the
outer sides of both wires and its two edges show in the slit.
"""
from __future__ import annotations

import numpy as np

from ..segmentation.classes import ND, PD
from ..segmentation.patch import paste


def _next(M, T, x0, x1, y, *, far, widest, slit):
    """(start of the slit, its end, region behind the second wire) on the way down from ``y``, or None."""
    on = (M[y:y + far, x0 + 3:x1 - 3] > 0).mean(1) > 0.5
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    if len(e) < 4 or e[0] > 12 or e[1] - e[0] > widest or e[3] - e[2] > widest or not slit[0] <= e[2] - e[1] <= slit[1]:
        return None
    n, k = np.unique(T[y + e[3]:y + e[3] + 14, x0 + 3:x1 - 3], return_counts=True)
    k = np.where(n > 0, k, 0)
    return (y + int(e[1]), y + int(e[2]), int(n[k.argmax()])) if len(k) and k.max() else None


def lost_in_slits(seg, metal, ridge, marks, *, across=(20, 120), level=5, far=130, widest=45, slit=(8, 50), narrow=30, most=0.8, half=0.5, rim=3,
                  clean=18, old=10, part=(0.1, 14), line=0.8):
    """[(class, (corner, mask, box), tiles, text)] of strips to complete between two wires.

    Both edges have to show in the slit, in both photos: ``clean`` in the one with clean metal, also against what lies
    between them, and ``old`` in the other. If a ``part`` of the strip was found there, the clean photo is enough.
    """
    lab, out = seg.label, []
    strip = np.isin(lab, (PD, ND))
    strip[0] = False
    for ax in (0, 1):
        T, M, K, R = (seg.tiles, metal, marks, ridge) if ax == 0 else (seg.tiles.T, metal.T, marks.T, ridge.T)
        st = seg.stats if ax == 0 else seg.stats[:, [1, 0, 3, 2, 4]]
        for a in np.flatnonzero(strip & (st[:, 4] >= 60) & (st[:, 2] >= across[0]) & (st[:, 2] <= across[1])):
            x0, y0, w, h = (int(v) for v in st[a, :4])
            x1 = x0 + w
            q = _next(M, T, x0, x1, y0 + h, far=far, widest=widest, slit=slit)
            if q is None:
                continue
            p0, p1, b = q
            if lab[b] != lab[a] or abs(int(st[b, 0]) - x0) > level or abs(int(st[b, 0] + st[b, 2]) - x1) > level:
                continue
            t = T[p0:p1, x0:x1]
            own = (t > 0) & (lab[t] == lab[a])
            deep = own.any(1).sum() / max(p1 - p0 - 2 * rim - 6, 1)          # outlines and metal edges take a few px at both ends
            share = own.any(0).mean()
            if deep < half and share >= most and not ((t > 0) & ~own).any():
                share = deep                                 # as wide as it should be, but dirt hides most of it along the way
            elif share >= most or p1 - p0 > narrow:
                continue
            core = slice(p0 + 4, p1 - 4) if p1 - p0 >= 12 else slice(p0 + 2, p1 - 2)
            edge = lambda P, x: float(np.median(P[core, max(x - 6, 0):x + 7].max(1)))                      # noqa: E731
            seen, seen_old = (min(edge(P, x0), edge(P, x1)) for P in (K, R))
            inner, inner_old = (float(np.median(P[core, x0 + 12:x1 - 12].max(1))) if w > 30 else 0.0 for P in (K, R))
            if inner >= line * seen and inner_old >= line * seen_old:
                continue                                     # both photos show a line inside: the strip here is shorter than its neighbours
            if not (seen >= clean and seen > inner and seen_old >= old or share >= part[0] and seen >= part[1] and seen >= inner):
                continue
            on = np.zeros((p1 - p0, w), bool)
            on[rim:-rim] = M[p0 + rim:p1 - rim, x0:x1] == 0
            if on.sum() < 40:
                continue
            box = (x0, p0 + rim, x1, p1 - rim)
            near = [int(i) for i in np.unique(t[own])]
            out.append((int(lab[a]), ((x0, p0), on, box) if ax == 0 else ((p0, x0), on.T, (box[1], box[0], box[3], box[2])), near,
                        "lost between two wires: the strip is in line on their outer sides, and its edges show in the slit"))
    return out


def complete_slits(seg, metal, ridge, marks, **how):
    """(new segmentation, [(box, tiles, text)]) with the strips of ``lost_in_slits``."""
    return paste(seg, metal, lost_in_slits(seg, metal, ridge, marks, **how))

"""Strips of which dirt has left a narrow piece only, completed to the width they have on the other side of a wire."""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.classes import ND, PD
from ..segmentation.patch import paste


def _line(marks, core):
    """The clearest line along the strip, in marks above what its columns show anyway: those are the rims of the wires."""
    m = np.where(core, marks, np.nan).astype(np.float32)
    rows, cols = core.sum(1) >= 4, core.sum(0) >= 4
    if rows.sum() < 4 or not cols.any():
        return np.inf
    m = m[:, cols] - np.nanmedian(m[:, cols], axis=0)
    return max(float(np.nanquantile(v, 0.25)) for v in m[rows] if np.isfinite(v).sum() >= 4) if any(np.isfinite(v).sum() >= 4 for v in m[rows]) else np.inf


def eaten(seg, metal, marks, *, level=4, less=0.7, wide=20, gate=(18, 60), beside=12, rim=3, crumb=60, line=5.0, least=60, terminal=8):
    """[(class, (corner, mask, box), tiles, text)] of strips to complete.

    What is left of the strip has one edge in line with the strip behind the wire and lies within its width. The rest of
    that width holds no other region, and the clean photo shows no line in it: a strip that really gets narrower here
    has its edge there. Only strips beside a wire as wide as a gate count, of which too little is left for a source or drain.
    """
    r, st, lab, out, done = seg.runs, seg.stats, seg.label, [], set()
    ok = (r.a != r.b) & (lab[r.a] == lab[r.b]) & np.isin(lab[r.a], (PD, ND)) & (r.metal >= gate[0]) & (r.e - r.s <= gate[1] + 16)
    for i in np.flatnonzero(ok):
        ax = int(r.axis[i])
        T, M, K = (seg.tiles, metal, marks) if ax == 1 else (seg.tiles.T, metal.T, marks.T)                # the wire runs up and down
        for t, n in ((int(r.a[i]), int(r.b[i])), (int(r.b[i]), int(r.a[i]))):
            (x, y, w, h), (_, v, _, k) = ((st[q, :4] if ax == 1 else st[q, [1, 0, 3, 2]]).tolist() for q in (t, n))
            if t in done or k < wide or h >= less * k or y < v - level or y + h > v + k + level or min(abs(y - v), abs(y + h - v - k)) > level:
                continue
            if w >= terminal and 2 * int(r.length[i]) >= k:
                continue
            x0, x1 = max(x - beside, 0), min(x + w + beside, T.shape[1])
            q = slice(v, v + k), slice(x0, x1)
            off = cv2.erode(1 - M[max(v - rim, 0):v + k + rim, max(x0 - rim, 0):x1 + rim], np.ones((2 * rim + 1,) * 2, np.uint8))
            off = off[v - max(v - rim, 0):, x0 - max(x0 - rim, 0):][:k, :x1 - x0] > 0
            there = T[q]
            other = {int(p) for p in np.unique(there[off]) if p and lab[p] != lab[t]}
            if any((there == p).sum() > crumb or st[p, 4] > 2 * crumb for p in other):
                continue
            _, part = cv2.connectedComponents(off.astype(np.uint8), connectivity=4)
            c = part[(there == t) & off]
            if not len(c):
                continue
            on = part == np.bincount(c).argmax()
            gain = on & (there != t)
            core = cv2.erode(np.pad(on, 1).astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0    # away from its own outlines
            if gain.sum() < least or core.sum() < 30 or _line(K[q], core) >= line:
                continue
            ys, xs = np.nonzero(on)
            box = (x0 + int(xs.min()), v + int(ys.min()), x0 + int(xs.max()) + 1, v + int(ys.max()) + 1)
            near = sorted({int(p) for p in np.unique(there[on]) if p and lab[p] == lab[t]})
            done.update(near)
            out.append((int(lab[t]), ((x0, v), on, box) if ax == 1 else ((v, x0), on.T, (box[1], box[0], box[3], box[2])), near,
                        "dirt has left only part of the strip here: it is wider behind the next wire, and the clean photo shows no edge in between"))
    return out


def complete_eaten(seg, metal, marks, *, rounds=3, **how):
    """(new segmentation, [(box, tiles, text)]) with the strips of ``eaten``. A completed strip can show how wide the next one is."""
    done = []
    for _ in range(rounds):
        seg, new = paste(seg, metal, eaten(seg, metal, marks, **how), rim=True)
        if not new:
            break
        done += new
    return seg, done

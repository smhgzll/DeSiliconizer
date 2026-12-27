"""Transistors below wide plates.

Large drivers, and transistors that serve as a resistor, are folded below a plate of metal. All that
shows are the strips that run in at its edges. Metal is not drawn over the end of a strip without
reason, so strips of one kind that meet the same plate and are not seen again belong to transistors
with the plate as their gate. Width and length stay unknown.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from ..segmentation.classes import ND, NF, PD, PF

BODY = {ND: PF, PD: NF}


@dataclass
class Entry:
    """A strip that runs in at one edge of a plate."""
    side: tuple        # axis of the strip (0: vertical), direction in which it enters
    edge: int          # where the plate begins
    lo: int            # extent along the edge
    hi: int
    tiles: list

    @property
    def width(self):
        return self.hi - self.lo + 1


def entries(tiles, lab, ml, depth, *, deep=20, reach=12, narrow=5, crack=12):
    """{(plate, class): strips} for all plates that are ``deep`` px or more from edge to middle."""
    out = defaultdict(list)
    for axis in (0, 1):
        T, M, D = (tiles, ml, depth) if axis == 0 else (tiles.T, ml.T, depth.T)
        h = T.shape[0]
        for step in (1, -1):
            rim = np.zeros(M.shape, bool)
            if step == 1:
                rim[1:] = (M[1:] > 0) & (M[:-1] == 0)
            else:
                rim[:-1] = (M[:-1] > 0) & (M[1:] == 0)
            y, x = np.nonzero(rim)
            far = y + step * (deep - 1)
            ok = (far >= 0) & (far < h)
            y, x, far = y[ok], x[ok], far[ok]
            ok = (D[far, x] >= 0.7 * deep) & (M[far, x] == M[y, x])
            y, x = y[ok], x[ok]
            t = np.zeros(len(y), np.int64)
            for k in range(1, reach + 1):
                v = T[np.clip(y - step * k, 0, h - 1), x]
                t = np.where(t == 0, v, t)
            m, c = M[y, x], lab[t]
            ok = (t > 0) & ((c == PD) | (c == ND))
            y, x, t, m, c = (v[ok] for v in (y, x, t, m, c))
            o = np.lexsort((x, c, m))
            y, x, t, m, c = (v[o] for v in (y, x, t, m, c))
            for q in np.split(np.arange(len(y)), np.flatnonzero((np.diff(m) != 0) | (np.diff(c) != 0) | (np.diff(x) > crack) | (np.abs(np.diff(y)) > 6)) + 1):
                if len(q) >= narrow:
                    out[int(m[q[0]]), int(c[q[0]])].append(Entry((axis, step), int(np.median(y[q])), int(x[q[0]]), int(x[q[-1]]), np.unique(t[q]).tolist()))
    return out


def _between(a: Entry, b: Entry):
    """Box between two strips, and the axis along which current flows there."""
    if a.side == b.side:                                     # side by side: the channel lies between them, just inside the plate
        p0, p1 = min(a.hi, b.hi) + 1, max(a.lo, b.lo)
        e, d = (a.edge + b.edge) // 2, max(p1 - p0, 16)
        q0, q1 = (e, e + d) if a.side[1] == 1 else (e - d + 1, e + 1)
        return ((p0, q0, p1, q1), 1) if a.side[0] == 0 else ((q0, p0, q1, p1), 0)
    q0, q1 = sorted((a.edge, b.edge))                        # opposite sides: as wide as the narrower one
    s = min(a, b, key=lambda s: s.width)
    return ((s.lo, q0, s.hi + 1, q1 + 1), 0) if a.side[0] == 0 else ((q0, s.lo, q1 + 1, s.hi + 1), 1)


def plate_gates(tiles, lab, metal, ml, sites, *, apart=(12, 70), longest=400, common=2.0, small=4):
    """(plate, tile, tile, box, axis, note) of transistors that have a whole plate as their gate."""
    known = defaultdict(set)
    for s in sites:
        known[s.metal] |= {s.a, s.b}
    out = []
    for (m, _), found in entries(tiles, lab, ml, cv2.distanceTransform((metal > 0).astype(np.uint8), cv2.DIST_L2, 3)).items():
        if any(set(e.tiles) & known[m] for e in found):      # the plate has a meaning already
            continue
        pairs = []
        if len(found) == 2:
            a, b = found
            gap = max(a.lo, b.lo) - min(a.hi, b.hi) - 1
            if a.side == b.side and apart[0] <= gap <= apart[1] and abs(a.edge - b.edge) <= 6:
                pairs = [(a, b)]
        elif 2 < len(found) <= small + 1:
            source = max(found, key=lambda e: e.width)
            rest = [e for e in found if e is not source]
            if all(e.side == (source.side[0], -source.side[1]) and source.width >= common * e.width and abs(e.edge - source.edge) <= longest
                   and min(e.hi, source.hi) - max(e.lo, source.lo) > 0.6 * e.width for e in rest):
                pairs = [(e, source) for e in rest]
        for a, b in pairs:
            box, axis = _between(a, b)
            out.append((m, a.tiles[0], b.tiles[0], tuple(int(v) for v in box), axis,
                        f"rule: {len(found)} strips of one kind end at this plate and are not seen again; width and length unknown"))
    return out


def _whole_width(tiles, e, lo, hi, reach):
    """Extend a strip to all of it that lies along the edge of the plate, which goes from ``lo`` to ``hi``."""
    T = tiles if e.side[0] == 0 else tiles.T
    rows = e.edge - e.side[1] * np.arange(1, reach + 1)
    on = lo + np.flatnonzero(np.isin(T[np.clip(rows, 0, len(T) - 1), lo:hi], e.tiles).any(0))
    if len(on):
        e.lo, e.hi = min(e.lo, int(on[0])), max(e.hi, int(on[-1]))


def folded_loads(tiles, lab, metal, ml, sites, *, wide=60, largest=60_000, reach=10, rim=4):
    """(plate, tile, tile, box, axis, length, note): transistors whose channel is folded up below a plate.

    A weak transistor that always conducts serves as a resistor. Its channel is as narrow as a strip and very long, so it
    runs to and fro below a square plate, which often belongs to a supply line. Two strips of one kind end at the plate,
    all else round it is the body they lie in. Nobody draws a plate larger than needed: half of its area is taken as
    channel, the other half as the walls between its turns. Pads and capacitors are larger. ``rim``: what the outline
    takes off a strip at either side.
    """
    plates = cv2.morphologyEx((metal > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((wide, wide), np.uint8))
    n, blob, st, _ = cv2.connectedComponentsWithStats(plates, connectivity=4)
    small = np.r_[False, st[1:, 4] <= largest]
    if not small.any():
        return []
    blob = np.where(small[blob], blob, 0)
    by_plate, out = defaultdict(list), []
    for (k, c), v in entries(tiles, lab, blob, cv2.distanceTransform(plates, cv2.DIST_L2, 3)).items():
        by_plate[k].append((c, v))
    joined, gated = {}, {(s.metal, frozenset((s.a, s.b))) for s in sites if s.kind == "gate"}

    def root(t):
        while joined.get(t, t) != t:
            t = joined[t]
        return t
    for s in sites:
        if s.kind == "cross" and s.conf > 0.6 and root(s.a) != root(s.b):
            joined[root(s.a)] = root(s.b)
    for k, found in by_plate.items():
        if len(found) != 1:
            continue
        (c, v), = found
        x, y, w, h, area = (int(q) for q in st[k])
        q = slice(max(y - reach, 0), y + h + reach), slice(max(x - reach, 0), x + w + reach)
        around = np.unique(tiles[q][metal[q] == 0])
        groups = defaultdict(list)
        for e in v:
            groups[root(e.tiles[0])].append(e)
        if len(groups) != 2 or not set(lab[around[around > 0]].tolist()) <= {c, BODY[c]}:
            continue
        one, two = groups.values()
        for e in v:                                          # near a corner of the plate ``entries`` sees only part of a strip
            _whole_width(tiles, e, *((x, x + w) if e.side[0] == 0 else (y, y + h)), reach)
        a, b = min(((a, b) for a in one for b in two), key=lambda p: (p[0].side[0] != p[1].side[0], p[0].side == p[1].side, p[0].width + p[1].width))
        m, narrow = int(ml[y + h // 2, x + w // 2]), min(a.width, b.width) + 2 * rim
        if (m, frozenset((a.tiles[0], b.tiles[0]))) in gated:
            continue
        box, axis = _between(a, b) if a.side[0] == b.side[0] else ((x, y, x + w, y + h), a.side[0])
        if a.side[0] == b.side[0]:
            box = (box[0] - rim, box[1], box[2] + rim, box[3]) if axis == 0 else (box[0], box[1] - rim, box[2], box[3] + rim)
        out.append((m, a.tiles[0], b.tiles[0], tuple(int(p) for p in box), axis, area / (2 * narrow),
                    f"rule: two strips end at this plate and are not seen again; it has room for a folded channel about {area / (2 * narrow):.0f} px long"))
    return out

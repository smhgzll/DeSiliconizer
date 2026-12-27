"""Strips that shift sideways below a thin wire.

Where rows of one pitch meet rows of another, the strips between them run aslant. If that happens
below a wire, the ends on its two sides no longer face each other, or face the wrong neighbour. But
strips never cross. So between two crossings that are beyond doubt the strips that arrive on one
side leave on the other in the same order.

That alone is weak: a strip may as well end below the wire. It is used where at least three strips
of one row are paired this way below the same wire and all shift to the same side.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..segmentation.classes import ND, PD


@dataclass
class End:
    lo: int
    hi: int
    tiles: list

    @property
    def mid(self):
        return (self.lo + self.hi) / 2


def _side(T, M, rows, edge, step, reach):
    """The region next to the metal in every row, going from ``edge`` in direction ``step``; 0 where there is none."""
    out, open_ = np.zeros(len(rows), int), np.ones(len(rows), bool)
    for k in range(reach):
        x = np.clip(edge + step * k, 0, T.shape[1] - 1)
        open_ &= M[rows, x] == 0
        t = T[rows, x]
        out = np.where((out == 0) & open_, t, out)
    return out


def _ends(rows, t, lab, *, least=5, crack=5):
    """Where strips meet the wire on one side. Pieces of one class that dirt has parted count as one."""
    out = []
    at = np.flatnonzero(np.r_[True, t[1:] != t[:-1], True])
    for u, v in zip(at, at[1:]):
        k = int(t[u])
        if not k or lab[k] not in (PD, ND) or v - u < least:
            continue
        lo, hi = int(rows[u]), int(rows[v - 1]) + 1
        if out and lab[out[-1].tiles[-1]] == lab[k] and (k in out[-1].tiles or lo - out[-1].hi <= crack):
            out[-1].hi = hi
            out[-1].tiles.append(k)
        else:
            out.append(End(lo, hi, [k]))
    return out


def slanted(tiles, lab, metal, sites, *, thin=(6, 17), least=3, sure=0.6, shifts=(8, 45), beyond=150, reach=9):
    """Pairs of strips to be joined below thin wires, and crossings that they rule out.

    Returns ([(metal, tile, tile, box, axis, shift)], [site]). A crossing is beyond doubt if it covers
    ``sure`` of the narrower of the two ends that it joins. ``shifts``: how far the strips may move sideways, px.
    """
    wires = defaultdict(list)
    for s in sites:
        if s.kind == "cross":
            k = s.axis                                       # position across the wire: x for axis 1
            wires[s.metal, k, round((s.box[1 - k] + s.box[3 - k]) / 2 / 12)].append(s)
    found, wrong, done = [], [], set()
    for (m, axis, _), v in wires.items():
        if len(v) < 2 * least:
            continue
        T, M = (tiles, metal) if axis else (tiles.T, metal.T)
        flat = [s.box if axis else (s.box[1], s.box[0], s.box[3], s.box[2]) for s in v]
        x = int(np.median([(b[0] + b[2]) / 2 for b in flat]))
        rows = np.arange(max(min(b[1] for b in flat) - beyond, 0), min(max(b[3] for b in flat) + beyond, T.shape[0]))
        near = M[rows, max(x - 30, 0):x + 31] > 0
        c = min(x, 30)
        right = np.argmin(np.c_[near[:, c:], np.zeros(len(rows), bool)], 1)
        left = np.argmin(np.c_[near[:, c::-1], np.zeros(len(rows), bool)], 1)
        wide = left + right - 1
        ok = near[:, c] & (wide >= thin[0]) & (wide <= thin[1])
        if (m, axis, x // 4) in done or not ok.any():
            continue
        done.add((m, axis, x // 4))
        L, R = (_ends(rows, np.where(ok, _side(T, M, rows, e, d, reach), 0), lab) for e, d in ((x - left, -1), (x + right, 1)))
        pairs, weak = set(), defaultdict(list)
        for s, b in zip(v, flat):
            for i, p in enumerate(L):
                for j, q in enumerate(R):
                    if s.a in p.tiles and s.b in q.tiles:
                        both = min(p.hi, q.hi, b[3]) - max(p.lo, q.lo, b[1])
                        if both >= sure * min(p.hi - p.lo, q.hi - q.lo):
                            pairs.add((i, j))
                        elif both > 0:
                            weak[i, j].append(s)
        cuts = [(-1, -1), *sorted(pairs), (len(L), len(R))]
        hits = []
        for (i, j), (i2, j2) in zip(cuts, cuts[1:]):
            a, b = L[i + 1:i2], R[j + 1:j2]
            shift = [q.mid - p.mid for p, q in zip(a, b)]
            if not a or len(a) != len(b) or min(map(abs, shift)) < shifts[0] or max(map(abs, shift)) > shifts[1] \
                    or any(lab[p.tiles[0]] != lab[q.tiles[0]] for p, q in zip(a, b)):
                continue
            hits.append((a, b, shift, [s for (u, w), q in weak.items() if i < u < i2 and j < w < j2 and u - i != w - j for s in q]))
        for sign in (1, -1):
            row = [h for h in hits if all(sign * d > 0 for d in h[2])]
            if sum(len(h[0]) for h in row) < least:
                continue
            for a, b, shift, bad in row:
                wrong += bad
                for p, q, d in zip(a, b, shift):
                    box = (int(x - 8), min(p.lo, q.lo), int(x + 8), max(p.hi, q.hi))
                    found.append((m, p.tiles[-1 if d > 0 else 0], q.tiles[0 if d > 0 else -1], box if axis else (box[1], box[0], box[3], box[2]), axis, d))
    return found, wrong

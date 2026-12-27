"""Supply lines, told by what they touch.

A supply line is tied to the silicon itself through long contact windows. In a p-well that can
only be ground, in the n-substrate only power. So the windows name the line, straight from the
picture.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .classes import ND, NF, PD, PF


@dataclass
class Supply:
    ground: bool
    windows: int              # windows to that body
    against: int              # windows to the other one
    at: tuple                 # x, y of the longest window

    @property
    def conf(self):
        return round(min(0.99, 1 - 0.5 / (1 + self.windows)) * self.windows / (self.windows + self.against), 3)

    @property
    def note(self):
        return f"{self.windows} long contacts to the {'p-well' if self.ground else 'n-substrate'} below: {'ground' if self.ground else 'power'} line"


def beside(tiles, w, *, reach=22):
    """Tiles on the two sides of a window, as a pair of lists."""
    x0, y0, x1, y1, ax = (int(v) for v in w[:5])
    T = tiles
    a, b = (T[max(y0 - reach, 0):y0, x0:x1], T[y1:y1 + reach, x0:x1]) if ax == 0 else (T[y0:y1, max(x0 - reach, 0):x0], T[y0:y1, x1:x1 + reach])
    return a[a > 0], b[b > 0]


def strip_edges(windows, tiles, lab, stats, *, over=(3, 14), reach=16, share=0.7):
    """Which windows are the two edges of a strip that crosses the wire?

    The edges show through the metal and look like the ends of a contact. Those of a contact lie within the
    diffusion it serves; these lie just outside the strip, by ``over`` px, on both of its sides.
    """
    out = np.zeros(len(windows), bool)
    for i, w in enumerate(windows):
        ax, ends = int(w[4]), []
        for t in beside(tiles, w, reach=reach):
            n = np.bincount(t, minlength=1)
            k = int(n.argmax()) if len(t) else 0
            ends.append((k, n[k] / len(t) if len(t) else 0.0))
        (a, p), (b, q) = ends
        if a and b and a != b and lab[a] == lab[b] and lab[a] in (PD, ND) and min(p, q) >= share:
            lo = [int(stats[t, ax] - w[ax]) for t in (a, b)]
            hi = [int(w[2 + ax] - stats[t, ax] - stats[t, 2 + ax]) for t in (a, b)]
            out[i] = over[0] <= min(lo + hi) and max(lo + hi) <= over[1]
    return out


def metal_of(ml, w):
    x0, y0, x1, y1 = (int(v) for v in w[:4])
    c = np.bincount(ml[y0:y1, x0:x1].ravel())
    c[0] = 0
    return int(c.argmax())


def find_supplies(windows, tiles, lab, ml, *, least=3, share=0.9):
    """{metal: Supply}. Windows beside diffusion do not vote: there the line may feed a source."""
    votes = defaultdict(lambda: ([], []))
    for w in windows:
        t = np.concatenate(beside(tiles, w))
        n = np.bincount(lab[t], minlength=4)
        if n.sum() == 0 or n[NF] + n[PF] < 0.6 * n.sum():
            continue
        ground = n[PF] > n[NF]
        if max(n[PF], n[NF]) >= 0.8 * (n[PF] + n[NF]):
            votes[metal_of(ml, w)][int(ground)].append(w)
    out = {}
    for m, (sub, well) in votes.items():
        v, u = (well, sub) if len(well) > len(sub) else (sub, well)
        if len(v) >= least and len(v) >= share * (len(v) + len(u)):
            q = max(v, key=lambda w: max(w[2] - w[0], w[3] - w[1]))
            out[m] = Supply(v is well, len(v), len(u), (int(q[0] + q[2]) // 2, int(q[1] + q[3]) // 2))
    return out


def body_evidence(supplies, windows, tiles, ml, *, cap=3):
    """(tile, in the p-well?, number of windows) for the surface beside the windows of supply lines."""
    n = defaultdict(int)
    for w in windows:
        q = supplies.get(metal_of(ml, w))
        if q is None:
            continue
        for v in beside(tiles, w):
            t, c = np.unique(v, return_counts=True)
            for i in t[c > 0.15 * c.sum()]:
                n[int(i), q.ground] += 1
    return [(t, g, min(k, cap)) for (t, g), k in n.items()]

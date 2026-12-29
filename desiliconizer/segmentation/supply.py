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
    given: str = ""           # what a person called it; then no window is asked for

    @property
    def conf(self):
        if self.given:
            return 0.999
        if not self.windows:
            return 0.8
        return round(min(0.99, 1 - 0.5 / (1 + self.windows)) * self.windows / (self.windows + self.against), 3)

    @property
    def note(self):
        if self.given:
            return f"set by user: this metal is {self.given}"
        if not self.windows:
            return f"contacts lead from it to the {'ground' if self.ground else 'power'} line"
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


SUPPLY_NAMES = {"vdd": False, "vcc": False, "power": False, "gnd": True, "vss": True, "ground": True}


def given_supplies(names, ml):
    """{metal: Supply} for the pads a person has named after a supply pin, as a data sheet tells them."""
    out = {}
    for q in names:
        ground, x, y = SUPPLY_NAMES.get(str(q["name"]).strip().lower()), int(q["x"]), int(q["y"])
        if ground is not None and 0 <= y < ml.shape[0] and 0 <= x < ml.shape[1] and ml[y, x]:
            out[int(ml[y, x])] = Supply(ground, 0, 0, (x, y), str(q["name"]))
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

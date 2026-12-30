"""How far does the opening of the oxide go on past a strip? Read from the dark lines across the metal.

Where metal climbs the edge of an opening in the thick oxide, a dark line runs across it from side to side. The opening of a
gate has to be longer than the channel is wide, so it goes on past the strip at both ends, by a distance that the drawing
rules of the chip fix; the opening of a contact lies within the strip. That shows as well where the metal covers the whole
opening, and no thin oxide can be seen beside it. The distances of a chip are learned from its own sure gates and contacts,
and so is whether two lines right at the ends of a strip tell a contact from a plain crossing: on some photographs they do,
on others the edges of the strips show through the metal everywhere.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.channels import straight_bars

DEPTH = 0.22                # a line is darker than the metal around it by this share of the lightness of metal
RANGE = (-60, 160)          # px past the strip that are told apart
LEAST = 20                  # sure gates and sure contacts, below that nothing is learned
AT_END = 7                  # px between a line and the end of the strip that it belongs to, at most
TELLS = 3.0
APART = (2.0, 0.0)          # half of the gates must score above the first, half of the contacts below the second


def lines_across(light, metal, ml, *, depth, inner=3, share=88, around=14, near=5):
    """{(metal, axis): [(low edge, high edge, start, [places of dark lines])]} for every straight piece of metal.

    A pit in the metal is dark as well, but does not go from one side to the other. ``share``: percent of the width that is dark.
    """
    out = {}
    for bar in straight_bars(metal):
        v, m = (light, ml) if bar.along == 1 else (light.T, ml.T)
        n = len(bar.low)
        rows = np.arange(bar.start, bar.start + n)[:, None]
        half = max((int(np.median(bar.high - bar.low)) + 1) // 2 - inner, 2)
        at = np.clip(((bar.low + bar.high) // 2)[:, None] + np.arange(-half, half + 1), 0, v.shape[1] - 1)
        ids = m[rows, at]
        ids = ids[ids > 0]
        if not len(ids):
            continue
        g = np.pad(v[rows, at].astype(np.float32), ((1, 1), (0, 0)), mode="edge")
        g = np.minimum(np.minimum(g[:-2], g[2:]), g[1:-1])                      # the line may be off by one px
        p = np.percentile(g, share, axis=1)
        level = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(p, around, mode="edge"), 2 * around + 1), 1)
        dip = level - p
        got = []
        for u in np.flatnonzero(dip >= depth):
            if dip[u] == dip[max(u - near, 0):u + near + 1].max() and (not got or u - got[-1] > near):
                got.append(int(u))
        out.setdefault((int(np.bincount(ids).argmax()), int(bar.along)), []).append((bar.low, bar.high, bar.start, [bar.start + u for u in got]))
    return out


def reach(lines, m, axis, box):
    """(before, behind): px from the strip to the next line across the metal, or to the end of the straight metal.

    Negative where the line lies on the strip. None if metal ``m`` is not straight here.
    """
    a, b, lo, hi = (box[1], box[3], box[0], box[2]) if axis == 1 else (box[0], box[2], box[1], box[3])
    middle = (a + b) / 2
    for low, high, start, got in lines.get((m, int(axis)), ()):
        if not start <= middle < start + len(low):
            continue
        i = int(middle - start)
        if low[i] < hi and high[i] > lo:
            before, behind = [p for p in got if p < middle], [p for p in got if p > middle]
            return a - (before[-1] if before else start), (behind[0] if behind else start + len(low)) - b
    return None


def _density(values, *, soft=3.0, even=0.12):
    x = np.arange(RANGE[0], RANGE[1] + 1)
    h = np.exp(-0.5 * ((x[:, None] - np.clip(values, *RANGE)[None]) / soft) ** 2).sum(1)
    return (1 - even) * h / h.sum() + even / len(x)


class Lines:
    """The dark lines across all straight metal of one photograph."""

    def __init__(self, lab, ml):
        light = cv2.GaussianBlur(np.ascontiguousarray(lab[..., 0]), (3, 3), 0)
        metal = (ml > 0).astype(np.uint8)
        self.found = lines_across(light, metal, ml, depth=DEPTH * float(np.median(light[metal > 0]))) if metal.any() else {}

    def reach(self, box, m, axis):
        return reach(self.found, m, axis, box)

    def at_ends(self, box, m, axis):
        """Does a line run across the metal at both ends of the strip, as where the opening of a contact is as long as the strip?"""
        a, b, lo, hi = (box[1], box[3], box[0], box[2]) if axis == 1 else (box[0], box[2], box[1], box[3])
        for low, high, start, got in self.found.get((m, int(axis)), ()):
            i = int((a + b) / 2 - start)
            if 0 <= i < len(low) and low[i] < hi and high[i] > lo:
                ends = got + [start, start + len(low)]       # where the straight metal ends, a line at its end cannot be seen
                return all(any(abs(p - e) <= AT_END for p in ends) for e in (a, b)) and any(abs(p - e) <= AT_END for p in got for e in (a, b))
        return False


def learn(lines, gates, contacts):
    """A ``Reaches``; None if the photograph does not show the lines.

    The score is the logarithm of how much more often such distances occur at gates than at contacts; 0 where nothing is known.
    ``gates`` and ``contacts``: places of which the drawing rules are sure.
    """
    if min(len(gates), len(contacts)) < LEAST:
        return None
    G, C = ([q for q in (lines.reach(*p) for p in places) if q is not None] for places in (gates, contacts))
    if min(len(G), len(C)) < LEAST:
        return None
    how = Reaches(lines, G, C)
    return None if np.median([how.value(q) for q in G]) < APART[0] or np.median([how.value(q) for q in C]) > APART[1] else how


class Reaches:
    """How far openings go on past the strip on this photograph: at its sure gates ``G`` and at its sure contacts ``C``."""

    def __init__(self, lines, G, C):
        gates = _density(np.array(G, float).ravel())
        self.lines, self.log = lines, np.log(gates) - np.log(_density(np.array(C, float).ravel()))
        at = np.arange(RANGE[0], RANGE[1] + 1)
        self.drawn = int(at[np.where((at >= AT_END) & (at <= 80), gates, 0).argmax()])

    def value(self, reach):
        return float(sum(self.log[int(np.clip(round(v), *RANGE)) - RANGE[0]] for v in reach))

    def __call__(self, box, m, axis):
        """(score, before, behind)"""
        q = self.lines.reach(box, m, axis)
        return (0.0, 0, 0) if q is None else (self.value(q), int(q[0]), int(q[1]))

    def as_drawn(self, box, m, axis):
        """(before, behind) if both are the distance that the drawing rules of this chip ask for, else None"""
        v, a, b = self(box, m, axis)
        return (a, b) if v > 0 and max(abs(a - self.drawn), abs(b - self.drawn)) <= AT_END else None


def ends_tell(lines, contacts, crossings, *, least=15):
    """Do lines at both ends of a strip speak for a contact on this photograph?

    Where the edges of the strips themselves show through the metal, a plain crossing has the same two lines. So sure
    contacts have to show them ``TELLS`` times as often as sure crossings.
    """
    if min(len(contacts), len(crossings)) < least:
        return False
    a, b = ((sum(lines.at_ends(*p) for p in places) + 0.5) / (len(places) + 1) for places in (contacts, crossings))
    return a >= TELLS * b

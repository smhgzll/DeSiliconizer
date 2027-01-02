"""Where does the metal of a gate leave the opening of its channel, and does it enter another one before it ends?

A gate is metal over thin oxide, and something has to drive it. Often its metal goes on past the channel for a short way only,
climbs onto the thick oxide and ends in a small opening of its own: the contact. Both openings look the same beside the metal, and the
rules that look for strips take such a tail for more of the gate. But in between lies thick oxide, and the model of rims.py,
led along the metal, sees it: its score falls and rises again.

Metal that never leaves its opening and touches no other metal cannot be driven at all. It is no gate, however wide: it is
a bar on a source, drawn over the edge of the strip so that it ties the source to the body.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..segmentation.channels import straight_bars

PIECE, STEP = 16, 4         # px of wire that are scored at once, and from one to the next
CONTACT = 60                # px from the end of the wire within which the thick oxide behind its contact has to begin
OPEN = -0.3                 # least score in the opening at the end
THICK = -0.4                # highest score above the thick oxide in between; inside of one opening it falls to about -0.3
INSIDE = -0.05              # least score all along a bar that never leaves its opening
ISLAND = (0.02, 0.9)        # of the metal of a piece that lies in one opening: at most this part over thick oxide, at least this over thin


@dataclass
class Tail:
    """The opening at the end of a wire that a gate drives, apart from that of the gate. ``box``: metal in it, ``rest``: up to where the gate's begins."""
    metal: int
    box: tuple
    rest: tuple
    axis: int
    score: float
    between: float          # lowest score above the thick oxide


def _ends(ml, bar, m, *, gap=10, far=20):
    """Does the wire end at the low end of this bar, and at the high end?"""
    M = ml if bar.along == 1 else ml.T
    out = []
    for i, a, b in ((0, bar.start - far, bar.start - gap), (-1, bar.start + len(bar.low) + gap, bar.start + len(bar.low) + far)):
        lo, hi = max(int(bar.low[i]) - 6, 0), int(bar.high[i]) + 7
        q, side = M[max(a, 0):max(b, 0), lo:hi], slice(bar.start, bar.start + 30) if i == 0 else slice(bar.start + len(bar.low) - 30, bar.start + len(bar.low))
        beside = [M[side, max(lo - far + 6, 0):max(lo - gap + 6, 0)], M[side, hi + gap - 7:hi + far - 7]]
        out.append(not (q == m).any() and all(not v.size or (v == m).mean() < 0.05 for v in beside))
    return out


def tails(metal, ml, score, gates, fed):
    """(tails, bars): [``Tail``] and {metal: box} of the bars that never leave one opening.

    ``score``: of rims.py. ``gates``: {metal: [(box, axis)]}. ``fed``: metal with a contact, not asked for tails."""
    out, bars, whole = [], {}, {}
    for bar in straight_bars(metal):
        n, k, begin = len(bar.low), 1 if bar.along == 1 else 0, int(bar.start)
        c = (int(bar.low[n // 2]) + int(bar.high[n // 2])) // 2
        m = int(ml[begin + n // 2, c] if k else ml[c, begin + n // 2])
        on = [b for b, axis in gates.get(m, ()) if axis == k and b[k] < begin + n and b[k + 2] > begin]
        if n < PIECE + 2 * STEP or not on:
            continue
        v, first = score.pieces(bar, PIECE, STEP), _ends(ml, bar, m)

        def box(a, b):
            lo, hi = int(np.median(bar.low[a:b])), int(np.median(bar.high[a:b])) + 1
            return (lo, begin + a, hi, begin + b) if k else (begin + a, lo, begin + b, hi)
        if all(first) and v.min() >= INSIDE:
            whole[m] = box(0, n)
        for low, real in zip((True, False), first):
            if not real or m in fed:
                continue
            w = v if low else v[::-1]
            top = int(np.argmax(w[:4]))
            deep = np.flatnonzero(w[top:] <= THICK)
            if w[top] < OPEN or not len(deep):
                continue
            i = top + int(deep[0])
            up = np.flatnonzero(w[i:] >= 0)
            size = STEP * (top + int(np.flatnonzero(w[top:i + 1] <= (w[top] + w[i]) / 2)[0])) + PIECE // 2
            if STEP * i > CONTACT or not len(up):
                continue
            rest = STEP * (i + int(up[0])) + PIECE // 2      # px from the end to where the next opening begins
            if not any((b[k + 2] > begin + rest) if low else (b[k] < begin + n - rest) for b in on):
                continue
            a = (box(0, size), box(0, rest)) if low else (box(n - size, n), box(n - rest, n))
            out.append(Tail(m, *a, k, float(w[top]), float(w[i:i + int(up[0]) + 1].min())))
    for m, b in whole.items():                               # and there is no more of this metal elsewhere
        if (ml[max(b[1] - 40, 0):b[3] + 40, max(b[0] - 40, 0):b[2] + 40] == m).sum() <= 1.25 * (b[2] - b[0]) * (b[3] - b[1]):
            bars[m] = b
    return out, bars


def islands(ml, opened, *, thin=-0.25, thick=0.3):
    """Pieces of metal that lie in one opening all round, by what is known of the oxide below them (oxide.around_metal).

    Also those too short for ``tails``. In the CD4035A, CD4035BK, CD4046, CD4011 and HCF4056 some 230 pieces lie like that; nearly
    all were read as contacts or as bars on a source before, and of those the bare die of the CD4046 shows none is a gate alone."""
    n = int(ml.max()) + 1
    size = np.maximum(np.bincount(ml.ravel(), minlength=n), 1)
    over = [np.bincount(ml[q], minlength=n) / size for q in (opened > thick, opened < thin)]
    return set(np.flatnonzero((over[0] < ISLAND[0]) & (over[1] > ISLAND[1])).tolist()) - {0}

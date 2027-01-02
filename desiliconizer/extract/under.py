"""Strips that pass under wires, found by their outlines and not by their colour.

With one layer of metal a wire can only get to the other side of another one through the silicon: it ends in a contact, a strip of
diffusion carries on under the wires in between, and at its far end lies another contact or a transistor. Such a strip lies
under thick oxide, where its colour is close to that of the silicon around it, so that the classes of the regions often do not
show it. What does show are two thin dark lines, its outlines. They start beside the opening of the contact, a few px
outside of it, and in every gap between the wires above they are there again at the same two places.

So this looks for wires that end in an opening (the model of rims.py tells) at which nothing else is known, and follows both lines from there.
A connection found like this rests on the look of the contact and on both outlines, but not on a region that was seen to
be diffusion, and is marked as inferred.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..segmentation.channels import straight_bars
from ..segmentation.classes import ND, PD

SIDES = ((1, -1), (0, -1), (1, 1), (0, 1))       # left, up, right, down: does the strip run along x?, which way
END, TAIL = 26, 16          # px of wire that are looked at: a contact may be shorter than the first
OPEN = 0.0                  # least score of the model for the end of a wire
NEEDED = -0.6               # the same for the best end of a wire that works gates and has no contact at all
LANDED = -0.6                # the same for the wire at which a strip ends, between its outlines
SEEN = 5.0                  # a line is at least this many levels darker than both sides of it
SHARE = 0.7                 # of every gap between wires in which both lines have to be seen
THICK = -0.1                # a piece of wire with a lower score has left the opening
WELL, EVEN = (12, 34), 5     # px from the opening of a contact to the edge of the narrow well around its strip, and how much both sides may differ
HIDDEN = 160                 # px along a strip without a sight of both lines: more than four wires side by side do not hide it
FAINT, ABOVE, LONG = 4.0, 3.0, 8     # or, in a gap of at least LONG px, by its mean: so many levels, and so many more than what lies around it


@dataclass
class Below:
    """Metal ``metal`` has a contact at ``at``, from which a strip leads to ``other``: ("m", metal) or ("d", region)."""
    metal: int
    other: tuple
    at: tuple
    score: float
    seen: int               # px along the strip where both lines are in sight
    share: float            # of the px where they could be
    needed: bool            # the wire has no other contact, and something has to drive the gates on it
    box: tuple = ()

    @property
    def conf(self):
        return float(np.clip(0.55 + 0.2 * self.score + 0.1 * min(self.seen / 30, 1), 0.4, 0.85))

    @property
    def text(self):
        what = "the contact of another wire" if self.other[0] == "m" else "a strip that is known"
        return (f"the wire ends in an opening of the oxide, and from there two outlines lead below other metal to {what}, both seen along {self.seen} px"
                + ("; without it nothing would drive the gates on this wire" if self.needed else ""))


def wire_ends(metal, ml, *, beyond=(12, 20), least=20):
    """[(box, tail, metal, axis)] of the places where a straight wire ends: the last ``END`` and the last ``TAIL`` px of it.

    Bends and branches do not count."""
    out = []
    for bar in straight_bars(metal):
        n = len(bar.low)
        if n < least:
            continue
        for first in (True, False):
            k = slice(0, END) if first else slice(max(n - END, 0), n)
            lo, hi, a, b = int(np.median(bar.low[k])), int(np.median(bar.high[k])) + 1, int(bar.start + k.start), int(bar.start + min(k.stop, n))
            box, tail = ((lo, u, hi, v) if bar.along == 1 else (u, lo, v, hi) for u, v in ((a, b), (a, min(a + TAIL, b)) if first else (max(b - TAIL, a), b)))
            x0, y0, x1, y1 = box
            on = ml[max(y0, 0):y1, max(x0, 0):x1]
            on = on[on > 0]
            if not len(on):
                continue
            m, (g, far) = int(np.bincount(on).argmax()), beyond
            round_it = (ml[max(y0 - far, 0):max(y0 - g, 1), x0:x1], ml[y1 + g:y1 + far, x0:x1], ml[y0:y1, max(x0 - far, 0):max(x0 - g, 1)], ml[y0:y1, x1 + g:x1 + far])
            if sum(not q.size or (q == m).mean() < 0.05 for q in round_it) >= 3:
                out.append((box, tail, m, int(bar.along == 1)))
    return out


def passing(metal, ml, score, *, piece=16, step=4, top=0.2, thick=-0.4, sizes=(14, 64), reach=40, aside=(4, 12)):
    """[(box, metal, axis, score)] of the short openings that a wire crosses: a contact on the way, with thick oxide before and behind it.

    Led along the wire, the score of ``score`` (of rims.py) rises from that of thick oxide and falls back to it within the length of a
    contact. Where the wire branches the metal of the branch hides what lies beside it, so nothing is told there."""
    out = []
    for bar in straight_bars(metal):
        n = len(bar.low)
        if n < piece + 6 * step:
            continue
        v, i = score.pieces(bar, piece, step), 0
        while i < len(v):
            j = i
            while j < len(v) and v[j] >= 0:
                j += 1
            before, behind = v[max(i - reach // step, 0):i], v[j:j + reach // step]
            if j > i and v[i:j].max() >= top and len(before) and len(behind) and max(before.min(), behind.min()) <= thick:
                best = v[i:j].max()
                first = i - 1 - int(np.argmax(before[::-1] <= (best + before.min()) / 2))        # still thick oxide by half
                last = j + int(np.argmax(behind <= (best + behind.min()) / 2))
                a, b = step * (first + 1) + piece // 2 - step // 2, step * (last - 1) + piece // 2 + step // 2
                lo, hi = int(np.median(bar.low[a:b])), int(np.median(bar.high[a:b])) + 1
                u, w, M = int(bar.start) + a, int(bar.start) + b, ml if bar.along == 1 else ml.T
                on = M[u:w, lo:hi]
                on = on[on > 0]
                m = int(np.bincount(on).argmax()) if len(on) else 0
                beside = [M[u:w, max(lo - aside[1], 0):max(lo - aside[0], 0)], M[u:w, hi + aside[0]:hi + aside[1]]]
                if m and sizes[0] <= b - a <= sizes[1] and all(q.size and (q == m).mean() < 0.05 for q in beside):
                    out.append(((lo, u, hi, w) if bar.along == 1 else (u, lo, w, hi), m, int(bar.along == 1), float(best)))
            i = max(j, i + 1)
    return out


def outline(light, ml, box, *, wider=True, m=0, judge=None, most=15, rise=18):
    """The box of the opening around a wire's end: on each side out to the last dark line within ``most`` px of the metal.

    ``wider``: the metal may be wider at its contact than in the box, and is followed to its edge first. Where the wire goes
    on, the score ``judge`` of its metal ``m`` tells how far the opening reaches."""
    x0, y0, x1, y1 = box
    out = []
    for along, way in SIDES:
        A, Q, b = (light, ml, box) if along else (light.T, ml.T, (y0, x0, y1, x1))
        rows, edge, p = slice(b[1] + 3, b[3] - 3), b[0] if way < 0 else b[2] - 1, []
        own = 0
        while own < 6 and 0 <= edge + way * (own + 1) < A.shape[1] and (Q[rows, edge + way * (own + 1)] > 0).mean() > 0.5:
            own += 1
        if own == 6 and judge is not None:
            out.append(_opening_ends(judge, b, m, along, edge, way))
            continue
        own = own if own < 6 and wider else 0
        edge += way * own
        for k in range(1, most + 4):
            c = edge + way * k
            if not 0 <= c < A.shape[1]:
                break
            p.append(np.nan if k > 2 and (Q[rows, c] > 0).mean() > 0.5 else float(np.median(A[rows, c])))
        p = np.array(p)
        if np.isnan(p).any():                                # the shade of the next metal
            p = p[:max(int(np.isnan(p).argmax()) - 3, 1)]
        low = [i for i in range(1, len(p) - 1) if p[i] <= p[i - 1] and p[i] <= p[i + 1]]
        if len(p) > 1 and p[0] <= p[1]:
            low.append(0)
        low = [i for i in low if p[i] < p.min() + rise]
        out.append((max(low) + 1 if low else 2) + own)
    return x0 - out[0], y0 - out[1], x1 + out[2], y1 + out[3]


def _opening_ends(judge, b, m, along, edge, way, *, piece=16, step=4, inner=8, most=60, deep=-0.5):
    """px from the edge of the box to where the score along the wire has fallen halfway from that of this opening to that of thick oxide."""
    at, v = range(-inner, most, step), []
    for d in at:
        u, w = edge + way * d - piece // 2, edge + way * d + piece // 2
        v.append(judge((u, b[1], w, b[3]) if along else (b[1], u, b[3], w), m, 0 if along else 1))
        if len(v) > 4 and min(v[-2:]) <= deep:
            break
    top = max(v[:4])
    gone = np.flatnonzero(np.array(v) <= (top + min(min(v), deep)) / 2)
    gone = gone[gone > int(np.argmax(v[:4]))]
    return at[int(gone[0])] if len(gone) else most


@dataclass
class Way:
    """How far two outlines can be followed: ``p`` and ``q`` are the lines, ``where`` the places along the strip at which both are seen."""
    seen: int
    share: float
    end: int
    p: int
    q: int
    where: np.ndarray


class Outlines:
    """Thin dark lines of a photograph, those along x and those along y, and the way of two of them from an opening."""

    def __init__(self, lab, metal, ml, *, thick=9, shade=7):
        self.light = cv2.GaussianBlur(np.ascontiguousarray(lab[..., 0]).astype(np.float32), (3, 3), 0)
        self.ml, near = ml, cv2.dilate((metal > 0).astype(np.uint8), np.ones((shade, shade), np.uint8)) > 0
        dark = [cv2.morphologyEx(self.light, cv2.MORPH_CLOSE, np.ones(k, np.uint8)) - self.light for k in ((thick, 1), (1, thick))]
        self.along_x, self.along_y = (np.where(near, -1, v).astype(np.float32) for v in dark)     # -1: too close to metal to tell

    def follow(self, m, ring, side, *, faint=False, well=False, most=260, skip=3, out=10, into=5, least=5, gap=4):
        """The ``Way`` of the strip that leaves an opening of metal ``m`` on this side, or None.

        It goes on as far as each gap between the wires shows both lines, and not along the wire itself. ``faint``: in a
        long gap it is enough that a line shows on average. ``well``: not the strip but the narrow well that it lies in. Its edges
        are further out, as far on one side as on the other."""
        along, way = SIDES[side]
        A, Q, b = (self.along_x, self.ml, ring) if along else (self.along_y.T, self.ml.T, (ring[1], ring[0], ring[3], ring[2]))
        c = (b[0] - 1 if way < 0 else b[2]) + way * np.arange(skip, most)
        c = c[(c >= 2) & (c < A.shape[1] - 2)]
        own = (Q[b[1] + 3:b[3] - 3][:, c] == m).mean(0) > 0.5 if len(c) and b[3] - b[1] > 6 else np.zeros(len(c), bool)
        c = c[:int(own.argmax())] if own.any() else c
        if len(c) < least:
            return None
        lines = []
        near, far = WELL if well else (-into, out)
        for lo, hi in ((b[1] - far, b[1] - near), (b[3] + near, b[3] + far)):
            rows = np.arange(max(lo, 1), min(hi, A.shape[0] - 1))
            if not len(rows):
                return None
            lines.append((rows, np.maximum.reduce([A[rows + k][:, c] for k in (-1, 0, 1)])))      # may be off by one px
        free = (lines[0][1].min(0) >= 0) & (lines[1][1].min(0) >= 0)
        cut = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
        gaps = [(a, z) for a, z in zip(cut[::2], cut[1::2]) if z - a >= gap]
        plain = []                                           # for every line and gap: is it there all along, if only faintly?
        for rows, v in lines:
            at = np.arange(rows[0] - 8, rows[-1] + 9).clip(0, A.shape[0] - 1)
            mean = np.stack([np.maximum(A[at][:, c[a:z]], 0).mean(1) if faint and z - a >= LONG else np.zeros(len(at)) for a, z in gaps], 1) if gaps else np.zeros((len(at), 0))
            high = np.maximum.reduce([mean[8 + k:len(at) - 8 + k] for k in (-1, 0, 1)])
            low = np.median([mean[8 + k:len(at) - 8 + k] for k in (-7, -6, -5, 5, 6, 7)], 0)
            plain.append((high >= FAINT) & (high - low >= ABOVE))
        best = None
        there = [[plain[k][i, 0] or (v[i, gaps[0][0]:gaps[0][1]] >= SEEN)[:gap].mean() >= SHARE for i in range(len(rows))] if gaps else [] for k, (rows, v) in enumerate(lines)]
        for i, p in enumerate(lines[0][0]):
            for j, q in enumerate(lines[1][0]):
                if q - p < 8 or not gaps or not (there[0][i] and there[1][j]) or well and abs((b[1] - p) - (q - b[3])) > EVEN:
                    continue
                both, n, s, end, dark = np.minimum(lines[0][1][i], lines[1][1][j]), 0, 0, None, 0.0
                for g, (a, z) in enumerate(gaps):
                    on = both[a:z] >= SEEN
                    if plain[0][i, g] and plain[1][j, g]:
                        n, s, end, dark = n + z - a, s + z - a, z - 1, dark + float(both[a:z].clip(0).sum())
                        continue
                    if on.mean() < SHARE:                    # the strip may end within this gap
                        far = np.flatnonzero(on & (np.cumsum(on) >= SHARE * np.arange(1, z - a + 1)))
                        z = a + int(far[-1]) + 1 if len(far) else a
                    if z - a >= gap:
                        on = both[a:z] >= SEEN
                        n, s, end, dark = n + z - a, s + int(on.sum()), z - 1, dark + float(both[a:z][on].sum())
                    if on.mean() < SHARE or z - a < gap or (a, z) not in gaps:
                        break
                if end is not None and n >= least and (best is None or (s, dark) > best[0]):
                    best = (s, dark), (s, s / n, int(c[end]), int(p), int(q))
        if best is None:
            return None
        s, share, end, p, q = best[1]
        both = np.minimum(lines[0][1][p - lines[0][0][0]], lines[1][1][q - lines[1][0][0]]) >= SEEN
        for g, (a, z) in enumerate(gaps):
            both[a:z] |= plain[0][p - lines[0][0][0], g] and plain[1][q - lines[1][0][0], g]
        return Way(int(s), float(share), end, p, q, np.sort(c[both]))


def passed_below(Q, lo, hi, p, q, m, beyond=6):
    """The wires that cross both outlines ``p`` and ``q`` of a strip between ``lo`` and ``hi``; ``Q``: labels of the metal, with the strip along x."""
    rows = [Q[max(r - 1, 0):r + 2, max(lo, 0):max(hi, 0)] for r in (max(p - beyond, 1), min(q + beyond, Q.shape[0] - 2))]
    return (set(np.unique(rows[0])) & set(np.unique(rows[1]))) - {0, m}


def over_thick(judge, ml, along, lo, hi, p, q, skip, *, most=0.25, least=30):
    """Do all wires between ``lo`` and ``hi`` lie on thick oxide where they cross the strip? One over thin oxide is a gate, and no strip runs on below it."""
    Q = ml if along else ml.T
    for z in passed_below(Q, lo, hi, p, q, 0) - set(skip):
        yy, xx = np.nonzero(Q[p + 3:q - 2, lo:hi] == z)
        if len(xx) < least:
            continue
        a, b = lo + int(xx.min()), lo + int(xx.max()) + 1
        if judge((a, p + 3, b, q - 2) if along else (p + 3, a, q - 2, b), z, 1 if along else 0) > most:
            return False
    return True


def stays_open(judge, ml, box, m, along, p, q, *, past=22, piece=16, step=4):
    """Does the opening around the end ``box`` of metal ``m`` go on past one of the outlines ``p``, ``q`` of a strip at its side?

    A contact lies within its strip. An opening that is longer than the strip is wide is that of a channel or of a source.
    One that ends at the outline and is followed by another one a little further on has thick oxide in between."""
    lo, hi, u, v = (box[1], box[3], box[0], box[2]) if along else (box[0], box[2], box[1], box[3])
    for first, way in ((min(lo, p), -1), (max(hi, q), 1)):
        low = np.inf
        for d in range(piece // 2, past + 1, step):
            c = first + way * d
            a, b = c - piece // 2, c + piece // 2
            part = (u, a, v, b) if along else (a, u, b, v)
            on = ml[max(part[1], 0):max(part[3], 0), max(part[0], 0):max(part[2], 0)] == m
            low = min(low, judge(part, m, 1 if along else 0)) if on.size and on.mean() > 0.7 else -np.inf
            if low <= THICK:
                break
        if low > THICK:
            return True
    return False


def amid(ring, along, p, q):
    """Does the opening ``ring`` lie in the middle between the edges of a narrow well?"""
    a, b = (ring[1], ring[3]) if along else (ring[0], ring[2])
    return a - p >= WELL[0] - EVEN and q - b >= WELL[0] - EVEN and abs((a - p) - (q - b)) <= 2 * EVEN


def landings(ml, along, way, lo, hi, p, q, m, *, past=14, most=26, contact=48, least=60, shortest=8, margin=12, full=0.7):
    """[(metal, box)]: wires that end or turn inside of a strip, at its far end. One that only passes above crosses both outlines.

    The strip runs from ``lo`` to ``hi`` between the lines ``p`` and ``q``, away from metal ``m``. There has to be a wire that it
    passes below: without one the two wires would have been joined in metal. And it ends with the contact: two
    lines that go on for longer beside the other wire are the edges of something else."""
    Q = ml if along else ml.T
    a, b = (max(hi - 2 * most, lo), min(hi + past, Q.shape[1])) if way > 0 else (max(lo - past, 0), min(lo + 2 * most, hi))
    part, out = Q[p + 2:q - 1, a:b], []
    if not passed_below(Q, lo, hi, p, q, m):
        return []
    for z in np.unique(part[part > 0]):
        if z == m:
            continue
        yy, xx = np.nonzero(part == z)
        if len(yy) < least:
            continue
        u, v = int(xx.min()), int(xx.max()) + 1
        if z in passed_below(Q, a + u, a + v, p, q, m) or ((hi - a - u) if way > 0 else (a + v - lo)) > contact:
            continue
        u, v = (u, min(v, u + most)) if way > 0 else (max(u, v - most), v)          # the wire may go on from there along the strip
        yy = yy[(xx >= u) & (xx < v)]
        box = a + u, p + 2 + int(yy.min()), a + v, p + 3 + int(yy.max())
        # A contact is nearly as wide as the strip it lies in. The corner of a wire that turns above it is not.
        if v - u < shortest or max(box[1] - p, q - box[3]) > margin or len(yy) < full * (v - u) * (box[3] - box[1]):
            continue
        out.append((int(z), box if along else (box[1], box[0], box[3], box[2])))
    return out


def face_to_face(lab, metal, ml, places, gates, judge, *, apart=(8, 90), off=5, around=(-3, 9), piece=3, least=0.35, contact=48, ring=20):
    """[(place, place, px, share, box)]: openings of two wires that face each other across other wires, with a strip in between.

    Where only one or two wires lie in between, each gap is so short that the lines of ``follow`` are too close to metal to be told.
    But here both ends of the strip are known, so its outlines have to lie beside both openings. Each has to show in ``least`` of every
    gap. The wires in between lie on thick oxide, and along the strip a contact is short: a long one is a source.
    Of the pairs on the CD4035BK and the HCF4056 that are on two nets with a driver each, none shows more than 0.3.

    ``places``: [(box, metal)]. ``gates``: boxes of the gates. The place numbers of each pair are in rising order."""
    if len(places) < 2:
        return []
    look, channel, found = Outlines(lab, metal, ml, shade=3), np.zeros(ml.shape, bool), {}
    for x0, y0, x1, y1 in gates:
        channel[max(int(y0), 0):int(y1), max(int(x0), 0):int(x1)] = True
    of, box_of = np.array([m for _, m in places]), np.array([b for b, _ in places])
    size = box_of[:, 2:] - box_of[:, :2]
    asked = np.zeros(len(places), bool)                      # only these can have another one across from them
    for k in (0, 1):
        for i in np.flatnonzero(size[:, k] <= contact):
            gap = np.maximum(box_of[:, k] - box_of[i, k + 2], box_of[i, k] - box_of[:, k + 2])
            asked[i] |= ((gap > 0) & (gap <= apart[1] + 2 * ring) & (of != of[i]) & (size[:, k] <= contact)
                         & (np.minimum(box_of[:, 3 - k], box_of[i, 3 - k]) > np.maximum(box_of[:, 1 - k], box_of[i, 1 - k]))).any()
    rings = [np.array([outline(look.light, ml, b, wider=w, m=m, judge=j) if on else b for (b, m), on in zip(places, asked)]) for w, j in ((True, judge), (False, None))]
    for along in (True, False):
        (a0, a1), (c0, c1) = ((1, 3), (0, 2)) if along else ((0, 2), (1, 3))
        Q, G, A = (ml, channel, look.along_x) if along else (ml.T, channel.T, look.along_y.T)
        for R in rings:
            short = size[:, 0 if along else 1] <= contact
            for i in np.flatnonzero(short & asked):
                near = np.inf
                for S in rings:
                    gap, shift = S[:, c0] - R[i, c1], np.maximum(abs(S[:, a0] - R[i, a0]), abs(S[:, a1] - R[i, a1]))
                    for j in np.flatnonzero((gap >= apart[0]) & (gap <= min(apart[1], near)) & (shift <= off) & (of != of[i]) & short & asked):
                        lo, hi, p, q = (int(v) for v in (R[i, c1], S[j, c0], min(R[i, a0], S[j, a0]), max(R[i, a1], S[j, a1])))
                        inside = Q[p + 4:q - 4, lo:hi]
                        over = passed_below(Q, lo, hi, p, q, 0)
                        if not inside.size or not over or over & {int(of[i]), int(of[j])} or set(np.unique(inside).tolist()) - over - {0} or G[p + 4:q - 4, lo:hi].any():
                            continue
                        share, seen = _in_every_gap(A, p, q, lo, hi, around, piece)
                        if share >= least and over_thick(judge, ml, along, lo, hi, p, q, (of[i], of[j]), most=THICK):
                            key, box = (int(min(i, j)), int(max(i, j))), (lo, p, hi, q) if along else (p, lo, q, hi)
                            if key not in found or share > found[key][1]:
                                found[key] = seen, share, box
                            near = min(near, int(gap[j]))
    return [(*k, *v) for k, v in sorted(found.items())]


def _in_every_gap(A, p, q, lo, hi, around, piece):
    """(share, px): in how much of the worst gap between ``lo`` and ``hi`` each of two lines beside ``p`` and ``q`` is seen, and px in sight of both."""
    free = (A[p + 3:q - 2, lo:hi] >= 0).mean(0) > 0.5
    cut = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
    gaps = [(a, z) for a, z in zip(cut[::2], cut[1::2]) if z - a >= piece]
    lines = []
    for base, way in ((p, -1), (q, 1)):
        best = 0.0, 0
        for d in range(*around):
            r = base + way * d
            if gaps and 1 <= r < A.shape[0] - 1:
                on = A[r - 1:r + 2, lo:hi].max(0) >= SEEN
                best = max(best, (min(float(on[a:z].mean()) for a, z in gaps), int(sum(on[a:z].sum() for a, z in gaps))))
        lines.append(best)
    return min(v for v, _ in lines), min(n for _, n in lines)


class _Search:
    """The openings of ``strips_below`` and the ways from one to the next."""
    NEAR, ROWS = 12, 0.6        # px between the end of a strip and an opening, and how much of the smaller one they have to share

    def __init__(self, f, seg, ml, ends, gates, bars, judge):
        self.seg, self.ml, self.ends, self.judge, self.lines = seg, ml, ends, judge, Outlines(f.lab, f.metal, ml)
        # Which dark line around a contact is that of the strip cannot always be told, so all rings are tried.
        self.rings = np.array([self.around(q[0], q[1]) for q in ends]).transpose(1, 0, 2)
        self.channel = np.zeros(ml.shape, np.uint8)
        for x0, y0, x1, y1 in gates:
            self.channel[max(int(y0), 0):int(y1), max(int(x0), 0):int(x1)] = 1
        self.bars, self.of = np.array([b for b, _ in bars]).reshape(-1, 4), np.array([m for _, m in bars])

    def around(self, box, m):
        return [outline(self.lines.light, self.ml, box, wider=w, m=m, judge=j) for w, j in ((True, self.judge), (False, None), (True, None))]

    def open(self, box, m, along, w):
        return self.judge is not None and stays_open(self.judge, self.ml, box, m, along, w.p, w.q)

    def stretch(self, i, side, ring, w, well):
        """(lo, hi) of the strip from the end ``i``: up to the first channel, or to the first contact of other metal that reaches out of the strip."""
        along, way = SIDES[side]
        G, c = self.channel if along else self.channel.T, np.arange(ring[side], w.end + way, way)
        c = c[(c >= 0) & (c < G.shape[1])]
        on = G[w.p + 3:w.q - 2][:, c].mean(0) if len(c) else np.zeros(0)
        if well and on.any():                                # the well of a row of transistors
            return None
        stop = np.flatnonzero(on > 0.3)
        c = c[:max(int(stop[0]) - 1, 0)] if len(stop) else c
        (a0, a1), (c0, c1) = ((1, 3), (0, 2)) if along else ((0, 2), (1, 3))
        b = self.bars[self.of != self.ends[i][1]] if len(c) else self.bars[:0]
        b = b[(np.minimum(b[:, a1], w.q) - np.maximum(b[:, a0], w.p) > 0.3 * (w.q - w.p)) & (np.maximum(w.p - b[:, a0], b[:, a1] - w.q) > self.NEAR)
              & (b[:, c1] > c.min()) & (b[:, c0] < c.max())] if len(b) else b
        if len(b):
            c = c[c < b[:, c0].min()] if way > 0 else c[c > b[:, c1].max()]
        if len(c) < 5 or np.diff(np.r_[c.min(), w.where[(w.where > c.min()) & (w.where < c.max())], c.max()]).max() > HIDDEN:
            return None
        return None if self.open(self.ends[i][0], self.ends[i][1], along, w) else (int(c.min()), int(c.max()))

    def contacts(self, i, side, w, lo, hi, *, faint, well, on=12):
        """[(metal, box)] of the contacts that lie in the strip.

        A strip may as well run into the opening of a source. But if its own outlines are faint or not seen, it has to end at a
        contact that lies within. Behind the first one the strip goes on only if both outlines are seen there again, for ``on`` px."""
        (along, way), m, Q, p, q = SIDES[side], self.ends[i][1], self.ml if SIDES[side][0] else self.ml.T, w.p, w.q
        a0, a1, c0, c1, out = *((1, 3, 0, 2) if along else (0, 2, 1, 3)), []
        for R in self.rings:
            shared, wide = np.minimum(R[:, a1], q) - np.maximum(R[:, a0], p), R[:, a1] - R[:, a0]
            fits = (R[:, c0] < hi + self.NEAR) & (R[:, c1] > lo - self.NEAR) & (shared >= self.ROWS * np.minimum(wide, q - p)) & (wide <= 1.6 * (q - p))
            for j in np.flatnonzero(fits):
                (box, z), ring = self.ends[j][:2], tuple(int(v) for v in R[j])
                between = (lo, ring[c0]) if way > 0 else (ring[c1], hi)
                if z != m and (not well or amid(ring, along, p, q)) and passed_below(Q, *between, p, q, m) - {z}:
                    out.append((z, box, ring))
        if self.judge is not None:
            for z, box in landings(self.ml, along, way, lo, hi, p, q, m, margin=WELL[1] + 12 if well else 12):
                if max(self.judge(box, z, 0), self.judge(box, z, 1)) >= (OPEN if well else LANDED):
                    out += [(z, box, ring) for ring in self.around(box, z) if not well or amid(ring, along, p, q)][:1]
            out = [(z, box, ring) for z, box, ring in out if not ((faint or well) and self.open(box, z, along, w))
                   and over_thick(self.judge, self.ml, along, lo, hi, p, q, (m, z))]
        out.sort(key=lambda o: way * (o[2][c0] if way > 0 else o[2][c1]))
        good, last = [], None
        for z, box, ring in out:
            a, b = ring[c0], ring[c1]
            if last is not None and (min(b, last[1]) - max(a, last[0]) < 0):
                u, v = (last[1], a) if way > 0 else (b, last[0])
                if well or ((w.where >= u) & (w.where < v)).sum() < on:
                    break
            if (z, box) not in good:
                good.append((z, box))
            last = (min(a, last[0]), max(b, last[1])) if last is not None and min(b, last[1]) - max(a, last[0]) >= 0 else (a, b)
        return good

    def regions(self, side, w, lo, hi, *, lined=8, least=60):
        """The regions of diffusion that are just as wide as the strip: this strip, not one that lies across."""
        along, seg = SIDES[side][0], self.seg
        t, n = np.unique((seg.tiles if along else seg.tiles.T)[w.p + 5:w.q - 4, lo:hi + 1], return_counts=True)
        t = t[(t > 0) & (n >= least)]
        x, wide = (seg.stats[t, 1], seg.stats[t, 3]) if along else (seg.stats[t, 0], seg.stats[t, 2])
        return [int(z) for z in t[np.isin(seg.label[t], (PD, ND)) & (abs(x - w.p) <= lined) & (abs(x + wide - w.q) <= lined)]]


def strips_below(f, seg, ml, ends, gates, bars=(), *, judge=None, known=()):
    """[``Below``]: where the strips lead that leave the given openings at the ends of wires.

    ``ends``: [(box, metal, score, needed)]. ``gates``: boxes of the gates that are known; a strip ends at a channel.
    ``bars``: [(box, metal)] of the contacts that are known; no strip runs on below a long one of other metal.
    ``known``: numbers of the ends whose contact is known already. From there only strips to other contacts count.

    First come the strips that show their own outlines. For contacts that are left, the narrow well that a strip of n diffusion
    lies in will do. Several strips may share a well, so a contact that has a strip of its own is not joined to another one by it."""
    if not ends:
        return []
    look, out, strip_at = _Search(f, seg, ml, ends, gates, bars, judge), {}, []

    def has_strip(m, box):
        return any(z == m and b[0] - 8 < box[2] and box[0] < b[2] + 8 and b[1] - 8 < box[3] and box[1] < b[3] + 8 for z, b in strip_at)
    for well in (False, True):
        found = []
        for i, (box, m, score, needed) in enumerate(ends):
            if well and has_strip(m, box):
                continue
            for side in range(4):
                for faint in (False, True):                  # clear lines first
                    joined = False
                    for ring in dict.fromkeys(tuple(int(v) for v in r[i]) for r in look.rings):
                        w = look.lines.follow(m, ring, side, faint=faint, well=well)
                        part = w and look.stretch(i, side, ring, w, well)
                        if not part:
                            continue
                        to = look.contacts(i, side, w, *part, faint=faint, well=well)
                        to = [(z, b) for z, b in to if not (well and has_strip(z, b))]
                        others = [("m", z) for z, _ in to] + [("d", z) for z in (() if well or i in known else look.regions(side, w, *part))]
                        strip = (part[0], w.p, part[1], w.q) if SIDES[side][0] else (w.p, part[0], w.q, part[1])
                        found += [Below(m, o, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), float(score), w.seen, w.share, needed, strip) for o in others]
                        if to:
                            strip_at += [(m, box), *to] if not well else []
                            joined = True
                            break
                    if joined:
                        break
        for v in found:
            if (v.metal, v.other) not in out or v.conf > out[v.metal, v.other].conf:
                out[v.metal, v.other] = v
    return list(out.values())

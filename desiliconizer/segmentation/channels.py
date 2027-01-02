"""Channels told by layout alone, and which of them are PMOS, on photographs that show the edges of the oxide as dark lines.

A gate is a straight bar of metal. Beside it, on both sides and at the same places, lines go across:

* a black one where the opening in the thick oxide starts and ends,
* a faint one where source and drain start and end inside the opening, which are drawn less wide than the opening.

So a bar can be read from one end to the other as a row of field, body and channel, without a look at any colour. What
the colours cannot tell on every die, p from n, follows from the drawing as well: in static CMOS every signal drives an
NMOS and a PMOS, drawn one behind the other along one bar, and holes are slower than electrons, so the PMOS is wider.
On the CD4035A the wider one of such a pair lies outside the well in 106 cases, inside in 7. Chips with transistors of
equal width (the UM66T) give no such pairs, and then nothing is said.

Lengths are pixels at the scale of the technology profile.
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from scipy import sparse

from .wells import run_length

FIELD, BODY, CHANNEL = 0, 1, 2
MISSING = 5.0                         # cost of a change of surface where no line is seen
UNEXPLAINED = 3.0, 1.2                # cost of a black and of a faint line where nothing changes
OXIDE = 0.10                          # per px, for thin oxide read as field or thick oxide read as opening
FAINT = 35.0                          # levels above the black lines up to which a line may be the end of source and drain


class Bar(NamedTuple):
    """A straight piece of metal. ``along`` is 1 if it runs along y, 0 along x; ``low`` and ``high`` are its edges at every place."""
    along: int
    start: int
    low: np.ndarray
    high: np.ndarray


class Row(NamedTuple):
    """Channels side by side that start and end together: from ``start`` to ``end`` along the bars, from ``low`` to ``high`` across."""
    along: int
    start: float
    end: float
    low: int
    high: int
    members: int
    clear: float = 1.0                # share of them with a faint line at both ends

    @property
    def box(self):
        q = int(self.low), int(self.start), int(self.high), int(self.end)
        return q if self.along == 1 else (q[1], q[0], q[3], q[2])


def _turned(image, along):
    return image if along == 1 else np.swapaxes(image, 0, 1)


def straight_bars(metal, *, width=(8, 46), longer=1.6, least=30, jump=6):
    """All ``Bar`` of the metal, parted where an edge jumps: at a corner, or where another wire joins."""
    out = []
    for along in (1, 0):
        m = np.ascontiguousarray(_turned(metal > 0, along)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        across, up = run_length(m, 1), run_length(m, 0)
        v = ((across >= width[0]) & (across <= width[1]) & (up >= longer * across) & (up >= least)).astype(np.uint8)
        v = cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((41, 1), np.uint8)) & m
        v = cv2.morphologyEx(v, cv2.MORPH_OPEN, np.ones((least, 3), np.uint8))
        n, piece, st, _ = cv2.connectedComponentsWithStats(v, connectivity=4)
        for i in range(1, n):
            x, y, w, h = (int(q) for q in st[i, :4])
            on = piece[y:y + h, x:x + w] == i
            low, high = x + on.argmax(1), x + w - 1 - on[:, ::-1].argmax(1)
            cut = np.flatnonzero((np.abs(np.diff(low)) > jump) & (np.abs(np.diff(high)) > jump)) + 1
            out += [Bar(along, y + a, low[a:b], high[a:b]) for a, b in zip(np.r_[0, cut], np.r_[cut, h]) if b - a >= least]
    return out


def beside(image, metal, bar, *, off=4, wide=8, least=5):
    """Mean of ``image`` next to the bar for every place along it, (2, length): below and above; NaN where metal lies there."""
    rows = slice(bar.start, bar.start + len(bar.low))
    v, free = _turned(image, bar.along)[rows], _turned(metal, bar.along)[rows] == 0
    at, step = np.arange(len(bar.low))[:, None], off + np.arange(wide)[None]
    out = []
    for x in (bar.low[:, None] - step, bar.high[:, None] + step):
        ok = (x >= 0) & (x < v.shape[1])
        x = np.clip(x, 0, v.shape[1] - 1)
        f = free[at, x] & ok
        n = f.sum(1)
        out.append(np.where(n >= least, (v[at, x].astype(np.float32) * f).sum(1) / np.maximum(n, 1), np.nan))
    return np.stack(out)


def _dips(p, *, reach=9, near=4, deep=6):
    """[(place, lightness)] of the narrow dark lines in a profile."""
    s = np.convolve(np.pad(np.nan_to_num(p, nan=255.0), 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    s[np.isnan(p)] = np.inf
    out = []
    for u in range(1, len(s) - 1):
        if not np.isfinite(s[u]) or s[u] > s[max(u - near, 0):u + near + 1].min() or s[u - 1] == s[u]:
            continue
        a, b = (q[np.isfinite(q)] for q in (s[max(u - reach, 0):u], s[u + 1:u + reach + 1]))
        if len(a) and len(b) and min(a.max(), b.max()) - s[u] >= deep:
            out.append((u, float(s[u])))
    return out


def lines_across(light, metal, bar, *, tol=3):
    """[(place along the bar, lightness, sides)] of the lines that go on below the bar: seen on both of its sides at one place.

    One side is enough where metal hides the other."""
    p = beside(light, metal, bar)
    below, above = _dips(p[0]), _dips(p[1])
    hidden = lambda q, u: np.isnan(q[max(u - tol, 0):u + tol + 1]).mean() > 0.5      # noqa: E731
    out, used = [], set()
    for u, v in below:
        near = [j for j, (w, _) in enumerate(above) if abs(w - u) <= tol and j not in used]
        if near:
            j = min(near, key=lambda j: abs(above[j][0] - u))
            used.add(j)
            out.append(((u + above[j][0]) / 2, max(v, above[j][1]), 2))
        elif hidden(p[1], u):
            out.append((float(u), v, 1))
    out += [(float(u), v, 1) for j, (u, v) in enumerate(above) if j not in used and hidden(p[0], u)]
    return sorted(out)


def read_bar(lines, thick, black):
    """[(FIELD, BODY or CHANNEL, start, end)]: the cheapest reading of a bar.

    ``thick`` is +1 where thick oxide lies beside the bar, -1 where it is thin, 0 where that is not known. Between field and
    opening a black line is expected, between body and channel a faint one. One that is missing costs, and so does one
    that is left unexplained: dirt draws lines as well, and glare hides some.
    """
    n = len(thick)
    sure, over = np.zeros((2, n)), np.zeros(n)
    for u, v, sides in lines:
        i = int(round(u))
        is_black = 1 / (1 + np.exp((v - black) / 2.5))
        kind = np.array([is_black, (1 - is_black) / (1 + np.exp((v - black - FAINT) / 5))])
        k = np.arange(max(i - 2, 0), min(i + 3, n))
        sure[:, k] = np.maximum(sure[:, k], (1.0 if sides == 2 else 0.6) * kind[:, None] * (1 - 0.1 * np.abs(k - i)))
        if i < n:
            over[i] = (1.0 if sides == 2 else 0.5) * (kind @ UNEXPLAINED)
    stay = np.stack([-OXIDE * thick, OXIDE * thick + 0.02, OXIDE * thick], 1)
    step, soft = MISSING * (1 - sure[0]), MISSING * (1 - sure[1])
    a, b, c, back = 0.0, 0.0, 0.0, []
    for i, (k, f, g, (u, v, w)) in enumerate(zip(over.tolist(), step.tolist(), soft.tolist(), stay.tolist())):
        ways = (a + k, b + f, c + f), (a + f, b + k, c + g), (a + f, b + g, c + k)      # into FIELD, BODY and CHANNEL
        low = [min(q) for q in ways]
        back.append([q.index(m) for q, m in zip(ways, low)])
        a, b, c = low[0] + u, low[1] + v, low[2] + w
    state, s = np.zeros(n, np.int8), (a, b, c).index(min(a, b, c))
    for i in range(n - 1, -1, -1):
        state[i] = s
        s = back[i][s]
    cut = np.flatnonzero(np.diff(state)) + 1
    return [(int(state[a]), int(a), int(b)) for a, b in zip(np.r_[0, cut], np.r_[cut, n])]


def bars_with_lines(light, metal):
    """[(bar, the lines that go on below it)] for all bars."""
    return [(bar, lines_across(light, metal, bar)) for bar in straight_bars(metal)]


def find_channels(light, metal, thick, black, *, least=16, bars=None):
    """[(bar, start, end, clear)] along all bars. ``thick``: +1, -1 or 0 for every pixel, see ``read_bar``; ``bars``: see ``bars_with_lines``.

    ``clear`` if there is a faint line at both ends. An opening that a black line ends is a contact more often than a gate:
    on the CD4035A 112 of the 132 clear ones are known transistors, and 78 of the 652 others."""
    out = []
    for bar, lines in bars if bars is not None else bars_with_lines(light, metal):
        there = beside(thick, metal, bar)
        n = (~np.isnan(there)).sum(0)
        oxide = np.nan_to_num(there).sum(0) / np.maximum(n, 1)
        q = [(FIELD, 0, 0), *read_bar(lines, oxide, black), (FIELD, 0, 0)]
        out += [(bar, bar.start + a, bar.start + b, before[0] == after[0] == BODY) for before, (s, a, b), after in zip(q, q[1:], q[2:])
                if s == CHANNEL and b - a >= least]
    return out


NEXT_OPENING = 20           # px of unclear oxide after which another opening begins: on the CD4046 3 of 21 gaps as long as that lie inside one gate


def open_stretches(opened, metal, *, limit=-0.25, may=0.6, least=16, middle=(-3, 0, 3), gap=None):
    """[(box, axis)] of the straight pieces of metal that lie over thin oxide: what has a purpose there, a gate or a contact.

    ``opened`` as in ``Segmentation``; ``axis`` is the one across the metal, as at a ``Site`` of the extraction. A piece
    goes on where the oxide is unclear for a while, below ``may``, as where the edge of the diffusion crosses the metal. With
    ``gap`` (``NEXT_OPENING``) it ends where that takes more px than this: behind it another opening begins."""
    out = []
    for bar in straight_bars(metal, width=(8, 60)):
        v = _turned(opened, bar.along)
        at, mid = np.arange(bar.start, bar.start + len(bar.low)), (bar.low + bar.high) // 2
        v = np.mean([v[at, np.clip(mid + j, 0, v.shape[1] - 1)] for j in middle], 0)
        cut = np.flatnonzero(np.diff(np.r_[False, v < may, False].astype(int)))
        for a, b in zip(cut[::2], cut[1::2]):
            at_all = a + np.flatnonzero(v[a:b] < limit)
            for thin in np.split(at_all, np.flatnonzero(np.diff(at_all) > gap) + 1) if gap else [at_all]:
                if len(thin) >= least:
                    u, w = thin[0], thin[-1] + 1
                    q = int(np.median(bar.low[u:w])), int(bar.start + u), int(np.median(bar.high[u:w])) + 1, int(bar.start + w)
                    out.append((q if bar.along == 1 else (q[1], q[0], q[3], q[2]), bar.along))
    return out


def width_and_length(box, axis):
    return (box[2] - box[0], box[3] - box[1]) if axis == 1 else (box[3] - box[1], box[2] - box[0])


def widths_over_thin_oxide(opened, metal, measure=None, *, piece=16):
    """How wide the metal is where the oxide below it is thin for sure, once for every ``piece`` px of its length: see ``wells.gate_widths``.

    There is no other metal there than gates and contacts, and a gate has to reach over source and drain where a contact
    has to stay inside of one. Wires over thick oxide are as wide as either and fill the gap between both. ``measure``
    tells the width of a (box, axis) better than the mask does."""
    out = []
    for q in open_stretches(opened, metal, may=-0.25):
        wide, long = width_and_length(*q)
        out += [measure(*q) if measure else wide] * max(long // piece, 1)
    return out


def _first_beside(tiles, box, side, *, reach=16):
    """The first region beside the metal in ``box``, which runs along y, for every row; 0 where none lies within ``reach``.

    The outline of an opening may lie between the metal and the region, so how far away it starts differs."""
    x0, y0, x1, y1 = box
    v = tiles[y0:y1, max(x0 - reach, 0):x0][:, ::-1] if side < 0 else tiles[y0:y1, x1:x1 + reach]
    return v[np.arange(len(v)), (v > 0).argmax(1)] if v.size else np.zeros(y1 - y0, int)


def _pieces_of(row, *, least=6):
    """[(region, first, last)] along a side, without what is shorter than ``least``."""
    cut = np.r_[0, np.flatnonzero(np.diff(row)) + 1, len(row)]
    out = []
    for a, b in zip(cut, cut[1:]):
        if row[a] and out and out[-1][0] == row[a] and a - out[-1][2] <= least:
            out[-1][2] = int(b)
        elif row[a] and b - a >= least:
            out.append([int(row[a]), int(a), int(b)])
    return out


def channel_between(one, two, long, *, tol=9, least=12):
    """(start, end) of the channel of a gate from the pieces along its sides, or None.

    The edges of source and drain cross the gate, so the regions change at the same places on both sides of it. Where
    neither side changes at all, the channel is as long as what is seen of the gate. If one side does not show an edge
    that the other one shows, a side in three pieces tells: body, source or drain, body."""
    if len(one) == len(two) == 1:
        return 0, long
    cuts = [[(a[2] + b[1]) / 2 for a, b in zip(q, q[1:])] for q in (one, two)]
    both = [(u + v) / 2 for u in cuts[0] for v in cuts[1] if abs(u - v) <= tol]
    if len(both) < 2:
        three = [q for q in cuts if len(q) == 2]
        both = three[0] if len(three) == 1 and min(map(len, cuts)) < 2 else both
    if len(both) < 2 or max(both) - min(both) < least:
        return None
    return min(both), max(both)


def beside_gates(stretches, drawn, tiles, *, least=24, slack=8, share=0.6):
    """The regions that are source or drain, as a set, by how a gate has to be drawn: ``channel_between``.

    One lies on each side of a gate, and the two are not one region: that is seen around the end of a contact as wide as a
    gate. A region that several gates speak about is what most of its length beside them says.
    """
    return {t for t, px in said_beside_gates(stretches, drawn, tiles, least=least, slack=slack, share=share).items() if px > 0}


def next_to_contacts(stretches, drawn, tiles, thick, *, long=24, thin=-0.5, reach=16, near=26, share=0.5):
    """The regions below thin oxide that lie between a contact and a gate, as a set: the source or drain in which that contact lies.

    Metal over thin oxide that is narrower than a gate is a contact. Next to it, on the way to a gate, there is nothing else that
    the thin oxide could be opened for. This tells the strips at the end of a row, of which the gate shows one side only."""
    gates = {1: np.zeros(tiles.shape, bool), 0: np.zeros(tiles.shape, bool)}
    contacts = []
    for box, axis in stretches:
        wide, length = width_and_length(box, axis)
        if drawn[0] <= wide <= drawn[1] and length >= long:
            gates[axis][box[1]:box[3], box[0]:box[2]] = True
        elif wide < drawn[0]:
            contacts.append((box, axis))
    out = set()
    for box, _ in contacts:
        for along in (1, 0):                                 # the gates beside it run along y, along x
            v, g, q = (tiles, gates[1], box) if along == 1 else (tiles.T, gates[0].T, (box[1], box[0], box[3], box[2]))
            x0, y0, x1, y1 = q
            for side in (-1, 1):
                first = _first_beside(v, q, side, reach=reach)
                t = np.bincount(first[first > 0]).argmax() if (first > 0).any() else 0
                if not t or thick[t] > thin or (first == t).mean() < share:
                    continue
                to = g[y0:y1, max(x0 - near, 0):x0] if side < 0 else g[y0:y1, x1:x1 + near]
                if to.size and to.any(1).mean() >= share:
                    out.add(int(t))
    return out


def between_gate_and_contact(boxes, stretches, drawn, shape, *, long=24, near=16, share=0.5):
    """Those of the boxes (x, y, w, h) with a gate along one long side and a contact along the other, both over thin oxide."""
    gate, contact = np.zeros((2, *shape), bool)
    for box, axis in stretches:
        wide, length = width_and_length(box, axis)
        if wide < drawn[0] or wide <= drawn[1] and length >= long:
            (contact if wide < drawn[0] else gate)[box[1]:box[3], box[0]:box[2]] = True
    out = []
    for x, y, w, h in boxes:
        a, b = ((m[y:y + h, max(x - near, 0):x], m[y:y + h, x + w:x + w + near]) if h > w else (m[max(y - near, 0):y, x:x + w].T, m[y + h:y + h + near, x:x + w].T)
                for m in (gate, contact))
        a, b = ([s.size > 0 and s.any(1).mean() >= share for s in q] for q in (a, b))
        if a[0] and b[1] or a[1] and b[0]:
            out.append((x, y, w, h))
    return out


def said_beside_gates(stretches, drawn, tiles, *, least=24, slack=8, share=0.6):
    """{region: px}: above 0 for source and drain, below 0 for the body beside the ends of a gate. See ``beside_gates``."""
    says = {}
    for box, axis in stretches:
        wide, long = width_and_length(box, axis)
        if not drawn[0] <= wide <= drawn[1] or long < least:
            continue
        v, q = (tiles, box) if axis == 1 else (tiles.T, (box[1], box[0], box[3], box[2]))
        sides = [_pieces_of(_first_beside(v, q, side)) for side in (-1, 1)]
        if not all(sides) or {t for t, *_ in sides[0]} & {t for t, *_ in sides[1]}:
            continue
        k = channel_between(*sides, long)
        if k is None or any(sum(max(min(b, k[1]) - max(a, k[0]), 0) for _, a, b in q) < share * (k[1] - k[0]) for q in sides):
            continue
        for t, a, b in sides[0] + sides[1]:
            says[t] = says.get(t, 0) + (b - a if a >= k[0] - slack and b <= k[1] + slack else a - b)
    return says


def bare_sides(gates, diffusion, tiles, *, least=0.25, half=0.5, one=False):
    """Regions that have to be source or drain because a gate has none on that side otherwise: the longest one along it.

    ``gates``: [(box, axis)]; ``diffusion``: a flag for every region. It has to go along ``half`` of the side at least and
    must not be what lies on the other side as well. ``one``: only where the other side has its source or drain; a contact as
    wide as a gate has none on either side."""
    out = set()
    for box, axis in gates:
        v, q = (tiles, box) if axis == 1 else (tiles.T, (box[1], box[0], box[3], box[2]))
        sides = [_first_beside(v, q, side) for side in (-1, 1)]
        most = [np.bincount(s[s > 0]).argmax() if (s > 0).any() else 0 for s in sides]
        if one and max(diffusion[s].mean() for s in sides) < half:
            continue
        for s, t in zip(sides, most):
            if t and most[0] != most[1] and diffusion[s].mean() < least and (s == t).mean() >= half:
                out.add(int(t))
    return out


def rows_of(channels, *, tol=10, part=0.12, near=64):
    """All ``Row``: neighbours at most ``near`` px apart whose ends lie in line."""
    out = []
    for along in (1, 0):
        q = [(a, b, int(bar.low[(a + b) // 2 - bar.start]), int(bar.high[(a + b) // 2 - bar.start]) + 1, clear)
             for bar, a, b, clear in channels if bar.along == along]
        if not q:
            continue
        a, b, low, high, clear = np.array(q).T
        slack = np.maximum(tol, part * np.minimum.outer(b - a, b - a))
        one = ((np.abs(np.subtract.outer(a, a)) <= slack) & (np.abs(np.subtract.outer(b, b)) <= slack)
               & (np.maximum.outer(low, low) - np.minimum.outer(high, high) <= near))
        n, of = sparse.csgraph.connected_components(sparse.csr_matrix(one), directed=False)
        for i in range(n):
            k = of == i
            out.append(Row(along, float(np.median(a[k])), float(np.median(b[k])), int(low[k].min()), int(high[k].max()), int(k.sum()), float(clear[k].mean())))
    return out


def facing(rows, *, far=220, share=0.5):
    """[(row, row)]: the nearest row behind every row, if at least ``share`` of the shorter one lies behind the other."""
    out = []
    for a in rows:
        behind = [b for b in rows if b.along == a.along and a.end - 4 <= b.start <= a.end + far
                  and min(a.high, b.high) - max(a.low, b.low) >= share * min(a.high - a.low, b.high - b.low)]
        if behind:
            first = min(b.start for b in behind)
            out.append((a, max((b for b in behind if b.start <= first + 6), key=lambda b: b.members)))
    return out


def well_votes(rows, *, ratio=(1.25, 1.75), contact=24, single=0.3, unclear=0.4):
    """[(x0, y0, x1, y1, sureness)] from rows that face each other: above 0 where the narrower one lies in a well, below 0 for the wider one.

    Nothing is said about two rows of about equal width, nor about one shorter than ``contact`` px, which is a contact more
    often than a channel. On the CD4035A 6 of 7 votes for a well are right and 3 of 4 against one; a wide row of one channel
    is a contact too often, so ``single`` ones count little. With ``clear`` channels 12 of 13 votes are right, with ``unclear``
    ones 4 of 5.
    """
    out = []
    for a, b in facing(rows):
        wide, slim = (a, b) if a.end - a.start >= b.end - b.start else (b, a)
        long, short = wide.end - wide.start, slim.end - slim.start
        sure = float(np.clip((long / max(short, 1) - ratio[0]) / (ratio[1] - ratio[0]), 0, 1)) * (unclear + (1 - unclear) * min(a.clear, b.clear))
        if sure > 0 and short >= contact:
            out += [(*slim.box, sure), (*wide.box, -sure * (1.0 if wide.members > 1 else single))]
    return out

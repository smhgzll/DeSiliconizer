"""Strips that dirt has parted, put together by places with the same metal.

A speck may hide a strip over a few pixels, or change the colour of the short piece between two wires,
so that one strip ends and another begins in line with it. The photos do not tell this from two strips
with a gap. The metal does: places with the same metal nearly always agree about what lies below it
(docs/BENCHMARKS.md). Either the strip goes through at all of them, or at none.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from ..segmentation.classes import ND, PD
from ..segmentation.contacts import edge_lines
from ..segmentation.patch import paste
from .lengthwise import line_across
from .alike import look_alikes


@dataclass
class Bridge:
    a: int                    # region on the low side
    b: int
    at: tuple                 # x, y of the middle
    gap: int                  # px between the two
    metal: int                # px of metal in it
    share: float              # of the places with equal metal, those where the strip goes through
    places: int


def _facing(T, lab, metal, stats, strip, *, reach, level, foreign, slant=10):
    """Pairs of regions of one class in line along the rows, on different strips, with nothing real in between."""
    out = {}
    h, w = T.shape
    for t in range(1, len(stats)):
        if lab[t] not in (PD, ND):
            continue
        x0, y0, bw, bh = (int(v) for v in stats[t, :4])
        on = T[y0:y0 + bh, x0:x0 + bw] == t
        last = x0 + bw - 1 - np.argmax(on[:, ::-1], 1)       # where the region ends to the right, row by row
        votes = defaultdict(list)
        for y in np.flatnonzero(on.any(1) & (last > x0 + bw - 1 - slant)):
            x = int(last[y]) + 1
            line = T[y0 + y, x:min(x + reach, w)]
            for k in np.flatnonzero(line):
                o = int(line[k])
                if lab[o] == lab[t] and o != t and (stats[o, 4] >= 60 or strip(o) != strip(t)):
                    votes[strip(o)].append((y0 + int(y), x, x + int(k), o))
                    break
                if o != t and stats[o, 2] > foreign:         # a real piece of field or of another strip
                    break
        for name, v in votes.items():
            if len(v) >= level and name != strip(t):
                v = np.array(v)
                o = int(np.bincount(v[:, 3]).argmax())       # dirt may have cut the other end into pieces
                v = v[:, :3]
                m = [metal[y, a:b] for y, a, b in v]
                out[t, o] = v, int(np.median([(q > 0).sum() for q in m]))
    return out


def _outline(marks, way):
    """What is to be seen of a line across the way: (strength of the faintest line that fits, strength on most rows).

    A line is met on every row. A speck is not, nor are the edges of metal that narrows the way.
    """
    a, b = int(way[:, 1].min()), int(way[:, 2].max())
    q = np.stack([marks[y, max(a - 1, 0):b + 1] for y in way[:, 0]]).astype(np.float32)
    q = np.maximum(np.maximum(q[:, :-2], q[:, 1:-1]), q[:, 2:]) if q.shape[1] > 2 else q
    own = [float(marks[y, i:max(j, i + 1)].max()) for y, i, j in way]
    return min(float(np.percentile(q, 10, axis=0).max()), float(np.percentile(own, 10))), float(np.median(own))


def _open(T, metal, marks, a, b, way, *, level, pad=6):
    """Is there a way from one end to the other that meets no line? Edges of metal at a neck are not in the way."""
    q = (slice(max(int(way[:, 0].min()) - 1, 0), int(way[:, 0].max()) + 2), slice(max(int(way[:, 1].min()) - pad, 0), int(way[:, 2].max()) + pad))
    t = T[q]
    free = (metal[q] == 0) & (marks[q] <= level) & (t == 0)
    lbl = cv2.connectedComponents((free | (t == a) | (t == b)).astype(np.uint8), connectivity=4)[1]
    return len(np.intersect1d(lbl[t == a], lbl[t == b])) > 0


def bridges(tiles, lab, stats, metal, marks, strip, apart=frozenset(), ridge=None, *, reach=64, level=5, foreign=26, near=16, windows=(144, 112),
            least=4, share=(0.75, 0.9), line=10.0, clear=2.5, through=6.0, inside=6, old=20.0):
    """Strips to be joined. ``strip`` names the strip that a region is known to belong to;
    regions in ``apart`` (sorted pairs) have a transistor right between them.

    ``share``: of the places with equal metal, those that must show one strip, for gaps up to ``near`` px and for wider
    ones. Where no metal hides the gap, an outline in the clean photo of ``line`` or more ends it, unless there is a
    way with no mark above ``through``. If the
    clean photo shows nothing at all there, less than ``clear``, one place is enough to agree. None is needed
    (``places`` is 0) if no metal is in the gap and both photos have a way through it without a line: no mark above
    ``clear`` in the clean one, no ``ridge`` above ``old`` in the other. Two strips would show two outlines there.
    """
    asked, out = [], []
    for axis in (1, 0):
        T, M, L, R = (tiles, metal, marks, ridge) if axis else (tiles.T, metal.T, marks.T, None if ridge is None else ridge.T)
        st = stats if axis else stats[:, [1, 0, 3, 2, 4]]
        for (a, b), (way, over) in _facing(T, lab, M, st, strip, reach=reach, level=level, foreign=foreign).items():
            if (min(a, b), max(a, b)) in apart:
                continue
            if not over and R is not None and _open(T, M, L, a, b, way, level=clear) and _open(T, M, R, a, b, way, level=old):
                y, x0, x1 = (int(np.median(way[:, k])) for k in range(3))
                x = (x0 + x1) // 2
                out.append(Bridge(a, b, (x, y) if axis else (y, x), x1 - x0, 0, 1.0, 0))
                continue
            seen, most = (0.0, 99.0) if over else _outline(L, way)
            if seen < line or _open(T, M, L, a, b, way, level=through):
                y, x0, x1 = (int(np.median(way[:, k])) for k in range(3))
                ends = np.array([[x0 - 1 - inside, y], [x1 + inside, y]])
                asked.append((a, b, ends if axis else ends[:, ::-1], x1 - x0, over, 1 if most < clear else least))
    left = asked
    for window in windows:
        again = []
        spots = [tuple(q[2].mean(0)) for q in left]
        for q, v in zip(left, look_alikes(metal, spots, window=window) if left else ()):
            a, b, ends, gap, over, need = q
            move = v[:, :2] - ends.mean(0)
            t = []
            for e in ends:
                x, y = (np.clip(np.round(e[k] + move[:, k]).astype(int), 0, metal.shape[1 - k] - 1) for k in (0, 1))
                t.append(tiles[y, x])
            one = [lab[i] == lab[a] == lab[j] and strip(int(i)) == strip(int(j)) for i, j in zip(*t) if i and j]     # 0: on an outline
            if len(one) < need:
                again.append(q)
            elif np.mean(one) >= share[gap > near]:
                out.append(Bridge(a, b, tuple(int(c) for c in ends.mean(0)), gap, over, float(np.mean(one)), len(one)))
        left = again
    return out


def mend(seg, metal, marks, ridge, *, reach=24, level=3, clear=3.5, old=20.0, tight=(6, 8.0, 3.0), conf=0.8):
    """(new segmentation, [(box, tile, text)]): strips that are broken where neither photo shows a line made whole.

    This is the lane rule of ``bridges`` before transistors are looked for: a strip in pieces has gates that look too narrow.
    Each end of a region is followed outwards, so a small piece also finds the side of a large one.
    Between two wires their own outlines reach into the gap. ``tight``: up to that many px, a line does not fit in; marks up
    to the second number do not matter if the old photo is plain there, below the third.
    """
    found, done, lab, own = [], set(), seg.label, lambda t: t
    for axis in (1, 0):
        T, M, L, R = (q if axis else q.T for q in (seg.tiles, metal, marks, ridge))
        st, w = seg.stats if axis else seg.stats[:, [1, 0, 3, 2, 4]], T.shape[1]
        turned = st.copy()
        turned[:, 0] = w - st[:, 0] - st[:, 2]
        for back in (False, True):
            t, m, q, r = (v[:, ::-1] if back else v for v in (T, M, L, R))
            for (a, b), (way, over) in _facing(t, lab, m, turned if back else st, own, reach=reach, level=level, foreign=26).items():
                if over or (min(a, b), max(a, b), axis) in done:
                    continue
                close = np.median(way[:, 2] - way[:, 1]) <= tight[0]
                if not (_open(t, m, q, a, b, way, level=clear) and _open(t, m, r, a, b, way, level=old)) and \
                        not (close and _outline(q, way)[1] <= tight[1] and _outline(r, way)[1] <= tight[2]):
                    continue
                done.add((min(a, b), max(a, b), axis))
                if back:
                    way = np.stack([way[:, 0], w - way[:, 2], w - way[:, 1]], 1)
                y0, x0, y1, x1 = int(way[:, 0].min()), int(way[:, 1].min()), int(way[:, 0].max()) + 1, int(way[:, 2].max())
                on = np.zeros((y1 - y0, x1 - x0), bool)
                for y, i, j in way:
                    on[y - y0, i - x0:j - x0] = True
                corner, box = ((x0, y0), (x0, y0, x1, y1)) if axis else ((y0, x0), (y0, x0, y1, x1))
                found.append((int(lab[a]), (corner, on if axis else on.T, box), [int(a), int(b)],
                              "the strip looked broken here, but neither photo shows a line across it"))
    return paste(seg, metal, found, conf=conf, rim=True)


def ends_at_wire(cross, stats, metal, marks, *, wire=(8, 24), level=8, edges=(2.5, 6.0), line=6.0):
    """Which crossings are none: two strips of equal width end on both sides of the wire. A list of booleans.

    If one strip passed below, both its edges would show on the metal. Here neither does, and a line runs across it.
    In the clean photo of the UM66T this holds at 1 of 1,923 level crossings of thin wires.
    """
    soft, depth = cv2.GaussianBlur(marks.astype(np.float32), (0, 0), 1), cv2.distanceTransform((metal > 0).astype(np.uint8), cv2.DIST_L2, 3)
    out = []
    for s in cross:
        out.append(False)
        i, (x0, y0, x1, y1) = s.axis, s.box                  # the strip runs along y if axis is 0, so x tells its sides
        a, b = ((int(stats[t, i]), int(stats[t, i] + stats[t, 2 + i])) for t in (s.a, s.b))
        if s.a == s.b or abs(a[0] - b[0]) > level or abs(a[1] - b[1]) > level:
            continue
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        on = np.flatnonzero((metal[y0:y1, x0:x1] > 0).mean(1 - i) > 0.6)
        if hi - lo < 8 or not len(on) or not wire[0] <= len(on) <= wire[1]:
            continue
        p, q = (y0, x0)[i] + int(on[0]), (y0, x0)[i] + int(on[-1]) + 1
        box = (lo, p, hi, q) if i == 0 else (p, lo, q, hi)
        seen = edge_lines(soft, metal, box, i, both=True)
        out[-1] = seen is not None and min(seen) < edges[0] and max(seen) < edges[1] and line_across(marks, depth, box, i) >= line
    return out


def below_supply(tiles, lab, stats, metal, ml, marks, supplies, *, bar=(18, 60), slit=44, level=6, line=3.0):
    """Strips that run on below a supply line, where dirt in the slit right behind it hides them.

    Returns [(tile, tile, (x, y), strength)]. The strip has to be in line on both sides, and the metal on both
    sides of the slit has to show both its edges: a strip that ends there has no edges below the metal.
    """
    out, done, soft = [], set(), cv2.GaussianBlur(marks.astype(np.float32), (0, 0), 1)
    for axis in (1, 0):                                      # 1: the strip runs along the rows
        T, M = (tiles, ml) if axis else (tiles.T, ml.T)
        st = stats if axis else stats[:, [1, 0, 3, 2, 4]]
        for a in np.flatnonzero(np.isin(lab, (PD, ND)) & (stats[:, 4] >= 60)):
            x0, y0, w, h = (int(v) for v in st[a, :4])
            y = y0 + h // 2
            row, met = T[y, x0 + w:x0 + w + 2 * bar[1] + slit + 40], M[y, x0 + w:x0 + w + 2 * bar[1] + slit + 40]
            on = np.flatnonzero(np.diff(np.r_[0, (met > 0).astype(int), 0]))
            if len(on) < 4 or on[0] > 14:
                continue
            (p0, p1, q0, q1), b = on[:4], 0
            for v in row[q1:q1 + 14]:
                b = b or int(v)
            if not b or lab[b] != lab[a] or not {int(met[p0]), int(met[q0])} & set(supplies) or (a, b) in done:
                continue
            between = {int(v) for v in np.unique(row[p1:q0]) if v}
            if max(p1 - p0, q1 - q0) > bar[1] or max(p1 - p0, q1 - q0) < bar[0] or q0 - p1 > slit or any(lab[v] == lab[a] for v in between):
                continue
            if abs(int(st[b, 1]) - y0) > level or abs(int(st[b, 1] + st[b, 3]) - y0 - h) > level:
                continue
            seen = []
            for u, v in ((p0, p1), (q0, q1)):
                box = (x0 + w + int(u), y0, x0 + w + int(v), y0 + h)
                seen.append(edge_lines(soft, metal, box if axis else (box[1], box[0], box[3], box[2]), axis))
            if None in seen or min(seen) < line:
                continue
            done |= {(a, b), (b, a)}
            at = (x0 + w + (p1 + q0) // 2, y)
            out.append((int(a), b, tuple(int(c) for c in (at if axis else at[::-1])), float(min(seen))))
    return out


def two_lines(p):
    """(height, first, second): the best two peaks of a profile, by the height of the lower one above the valley between."""
    p, best = np.asarray(p, float), (0.0, 0, 0)
    for j in range(2, len(p) - 3):
        v = min(p[:j].max(), p[j + 1:].max()) - p[j]
        if v > best[0]:
            best = float(v), int(p[:j].argmax()), int(j + 1 + p[j + 1:].argmax())
    return best


def ends_before_wire(sites, stats, metal, ridge, *, into=7, far=45, look=28, least=19.0, gap=6, width=15, share=0.5):
    """At which sites does a strip end in plain sight before it reaches the metal? A list of strengths, 0 for no.

    Two lines lie between the strip and the metal then: the strip's own edge and, ``gap`` or more pixels on, the edge
    of the metal. A strip that goes on below the metal shows the second one only. Such a place is neither a passage
    nor a transistor.
    """
    out = []
    for s in sites:
        i, (x0, y0, x1, y1) = s.axis, s.box
        wide = min(int(stats[s.a, i] + stats[s.a, 2 + i]), int(stats[s.b, i] + stats[s.b, 2 + i])) - max(int(stats[s.a, i]), int(stats[s.b, i]))
        out.append(0.0)
        if s.a == s.b or (x1 - x0, y1 - y0)[i] < max(width, share * wide):
            continue
        q = (slice(max(y0 - into, 0), y1 + into), slice(x0, x1)) if i == 0 else (slice(y0, y1), slice(max(x0 - into, 0), x1 + into))
        m, r = metal[q] > 0, ridge[q].astype(np.float32)
        m, r = (m, r) if i == 0 else (m.T, r.T)
        for mm, rr in ((m, r), (m[::-1], r[::-1])):
            has = mm.any(0)
            if has.mean() < 0.7:
                continue
            first = mm.argmax(0)
            n = int(np.median(first[has]))
            if not into + 4 <= n <= far:
                continue
            w = min(n, look)                                 # rows before the metal, the columns brought in line at its edge
            cols = [c for c in np.flatnonzero(has) if abs(first[c] - n) <= 6 and first[c] >= w]
            if len(cols) < max(6, 0.5 * m.shape[1]):
                continue
            p = np.percentile([rr[first[c] - w:first[c] + 2, c] for c in cols], 30, axis=0)
            h, a, b = two_lines(p[max(into - 2 - (n - w), 0):])
            if h >= least and b - a >= gap:
                out[-1] = max(out[-1], h)
    return out

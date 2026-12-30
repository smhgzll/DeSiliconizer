"""Regions of dies that show two colours only: one for p silicon, one for n, whatever its doping.

On such a die p+ looks like the p-well and n+ like the substrate. The colour of a region then leaves
one question open: does it lie inside a well? Inside, p is field and n is diffusion; outside it is the
other way round. So the well is what is searched for here, on a grid that goes on below the metal, with
one minimum cut for the whole die. What tells the inside from the outside:

* Metal over thin oxide (gates, contacts) is yellower than metal over field, and it lies on diffusion.
  In a contact window it is darker besides.
* No diffusion is drawn as a strip thinner than a wire's surroundings. A long thin line of p between n on
  both sides is the rim of a well.
* Wide areas far from any metal are field.
* Gates and straps end over the body, never over diffusion.
* A straight strip of one type with the other type all round it and nothing in it is diffusion: a well is drawn to hold n.
* A well ends where n outside meets p inside, never the other way round.

Lengths are pixels at the scale of the technology profile.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import fusion
from .classes import CLASSES, ND, NF, PD, PF
from .repair import _tips

CELL = 8                 # px of a grid cell
TINT = 0.8               # nats per cell for metal of clear tint beside it
RIM = 3.0                # nats per cell on a rim
ALONE = 4.0              # nats per cell of a strip that lies alone in the other type
OPEN = 0.6               # nats per cell far from metal
EDGE = 0.7               # cost per cell side of a well edge that is seen
HIDDEN = 1.0             # the same below metal or where the colour is not clear
WRONG = 6.0              # well edges where the colours forbid them
VOTE = 12.0              # nats for the end of a gate or of a strap
WIDE = 1.5                  # nats per cell of a wide area of one type
PAIR = 40.0                 # nats for a row of channels whose place follows from the row that it faces (channels.py)
OPEN_PX = 33
RARE_WIDTH = 0.35          # a width this rare, against the lower of the peaks on both sides, parts wires from gates
RIM_PX = 28, 46          # rims up to the first width are sure; up to the second they may be strips of diffusion
LOCAL_PX = 200           # over this distance colours drift


def _samples(lab, seeds):
    out = {}
    for x0, y0, x1, y1, c in seeds:
        q = lab[y0:y1, x0:x1].reshape(-1, 3)
        if len(q):
            out.setdefault(CLASSES.index(c) if isinstance(c, str) else int(c), []).append(np.median(q, 0))
    return {c: np.mean(v, 0) for c, v in out.items()}


def two_coloured(lab, seeds, *, most=0.35):
    """Do the samples show one colour for all p silicon and one for all n silicon?"""
    s = _samples(lab, seeds)
    if len(s) < 4:
        return False
    d = lambda a, b: float(np.hypot(*(a - b)[1:]))                     # noqa: E731
    return max(d(s[PD], s[PF]), d(s[ND], s[NF])) < most * d((s[ND] + s[NF]) / 2, (s[PD] + s[PF]) / 2)


def level(q, free, *, reach=LOCAL_PX, rounds=3, s=8, least=0.006):
    """Shift and scale ``q`` so that both groups of its values lie at +1 and -1 everywhere on the die."""
    F = (free > 0).astype(np.float32)
    Q = q.astype(np.float32) * F
    small = lambda i: cv2.GaussianBlur(cv2.resize(i, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA), (0, 0), reach / s)  # noqa: E731
    large = lambda i: cv2.resize(i, (q.shape[1], q.shape[0]))                                                                    # noqa: E731
    for _ in range(rounds):
        P, N = (Q > 0.25) * F, (Q < -0.25) * F
        if not P.any() or not N.any():
            break
        hi, lo = ((small(Q * M) + least * (Q * M).sum() / M.sum()) / (small(M) + least) for M in (P, N))
        Q = (Q - large((hi + lo) / 2)) / large(np.maximum((hi - lo) / 2, 0.3)) * F
    return Q


def p_or_n(lab, metal, seeds, *, sigma=1.6):
    """(value, free): about +1 on n silicon and -1 on p silicon, and where it can be told: not on metal nor at its edge."""
    s = _samples(lab, seeds)
    n, p = (s[ND] + s[NF]) / 2, (s[PD] + s[PF]) / 2
    d = (n - p) * [0.0, 1, 1]
    v = ((lab.astype(np.float32) - (n + p) / 2) @ (2 * d / (d @ d))).astype(np.float32)
    free = (cv2.dilate((metal > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    w = cv2.GaussianBlur(free, (0, 0), sigma)
    q = np.where(w > 0.05, cv2.GaussianBlur(v * free, (0, 0), sigma) / np.maximum(w, 1e-3), 0) * (free > 0)
    return level(q, free), free


def colour_edges(q, free, *, sure=0.25, least=60):
    """Pixels where p meets n. They part regions whose outline is too faint to be seen."""
    k, both = np.ones((3, 3), np.uint8), []
    for m in (q > sure, q < -sure):
        _, lbl, st, _ = cv2.connectedComponentsWithStats((m & (free > 0)).astype(np.uint8), connectivity=4)
        m = st[lbl, 4] >= least
        both.append((m & (lbl > 0)).astype(np.uint8))
    a, b = both
    for _ in range(3):
        c, d = cv2.dilate(a, k), cv2.dilate(b, k)
        a, b = c & (1 - b), d & (1 - a)
    return ((cv2.dilate(a, k) & cv2.dilate(b, k)) > 0) & (free > 0)


def run_length(mask, axis):
    """Length of the run of ``mask`` that every pixel lies in, along ``axis``; 0 outside."""
    m = np.ascontiguousarray((mask > 0).T if axis == 0 else mask > 0)
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    (y, a), b = np.nonzero(d > 0), np.nonzero(d < 0)[1]
    out = np.zeros((m.shape[0], m.shape[1] + 1), np.int32)
    out[y, a] += b - a
    np.subtract.at(out, (y, b), b - a)
    out = np.cumsum(out, 1)[:, :-1]
    return out.T if axis == 0 else out


def surface(lab, metal, *, s=11, lines=7, reach=301, along=31, across=9):
    """(known, tint, dark, shade) of the metal's own surface, where ``known``.

    ``tint`` is +1 where the metal lies over thin oxide and -1 over field. ``dark`` is how much darker it is than the
    metal around, in levels of lightness: metal dips into a contact window and looks darker there. Dark lines that cross
    the metal are the edges of what lies below; they are closed first. ``shade`` tells windows on wires: darker and
    yellower than the metal around, over ``along`` px of the wire.
    """
    m = (metal > 0).astype(np.uint8)
    core = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(np.float32)
    box = lambda a, k: cv2.boxFilter(a, -1, k if isinstance(k, tuple) else (k, k), normalize=False)  # noqa: E731
    w = box(core, s)
    known = (core > 0) & (w > 20)
    none = np.zeros(m.shape, np.float32)
    if not known.any():
        return known, none, none, none
    v = box((lab[..., 2].astype(np.float32) - lab[..., 1].astype(np.float32)) * core, s) / np.maximum(w, 1)
    tint = level((v - np.median(v[known])) / 3, known, reach=150, rounds=4)
    bare = lab[..., 0] * m
    light = cv2.morphologyEx(bare, cv2.MORPH_CLOSE, np.ones((lines, lines), np.uint8)).astype(np.float32) * core
    around = box(light, reach) / np.maximum(box(core, reach), 1)
    dark = (around - box(light, s) / np.maximum(w, 1)) * (core > 0)
    edge = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32)
    far = np.maximum(box(edge, reach), 1)
    out = []
    for k, line in (((across, along), (1, 5)), ((along, across), (5, 1))):                           # a wire along y, one along x
        n = np.maximum(box(edge, k), 1)
        one = none
        for c, f in ((cv2.morphologyEx(bare, cv2.MORPH_CLOSE, np.ones(line[::-1], np.uint8)), -1), (lab[..., 2], 2)):
            c = c.astype(np.float32) * edge
            one = one + f * (box(c, k) / n - box(c, reach) / far)
        out.append(one)
    return known, tint, dark, np.where(run_length(m, 0) >= run_length(m, 1), *out) * (edge > 0)


def contact_like(tint, dark, *, least=5.0, full=20.0):
    """0 to 1: does the metal look as it does in a contact window, dark and yellowish? Dark and pinkish is a thin wire over field."""
    return np.clip((dark - least) / (full - least), 0, 1) * (tint > 0)


def tint_beside(known, tint, dark, *, reach=24, window=4.5):
    """Tint of the nearest metal for every pixel within ``reach`` of it, else NaN: +1 over thin oxide, -1 over field, more in a contact window."""
    if not known.any():
        return np.full(known.shape, np.nan, np.float32)
    v = tint + window * contact_like(tint, dark)
    d, lbl = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    near = np.zeros(lbl.max() + 1, np.float32)
    near[lbl[known]] = v[known]
    return np.where(d < reach, near[lbl], np.nan)


def _short_runs(s, most, slack, least=5):
    """Pixels of runs down the columns of ``s`` that are short and have the other sign right at both ends."""
    h, w = s.shape
    f = np.zeros((w, h + 2), np.int8)
    f[:, 1:-1] = s.T
    f = f.ravel()
    e = np.flatnonzero(np.diff(f)) + 1
    a, b, v = e[:-1], e[1:], f[e[:-1]]
    k = v != 0
    a, b, v = a[k], b[k], v[k]
    n, i = b - a, np.arange(1, max(len(a) - 1, 1))
    if len(a) < 3:
        return np.zeros_like(s)
    ok = np.zeros(len(a), bool)
    ok[i] = ((v[i - 1] == -v[i]) & (v[i + 1] == -v[i]) & (a[i] - b[i - 1] <= slack) & (a[i + 1] - b[i] <= slack)
             & (n[i] <= most) & (n[i] >= least) & (n[i - 1] >= least) & (n[i + 1] >= least))
    d = np.zeros(len(f) + 1, np.int32)
    np.add.at(d, a[ok], v[ok])
    np.add.at(d, b[ok], -v[ok])
    return np.cumsum(d)[:-1].reshape(w, h + 2)[:, 1:-1].T.astype(np.int8)


def rims(q, free, most, *, sure=0.2, slack=6, join=75, long=110, seen=0.12, gap=3):
    """Long lines of one type, at most ``most`` px thin, between the other type: +1 for n, -1 for p, also below wires that cross them.

    ``gap`` is the least width of silicon between two such wires that shows the line.
    """
    s = np.where((free > 0) & (np.abs(q) > sure), np.sign(q), 0).astype(np.int8)
    out = np.zeros(s.shape, np.int8)
    for turned in (False, True):
        r = _short_runs(s.T if turned else s, most, slack)
        for v in (1, -1):
            m = cv2.morphologyEx((r == v).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, gap), np.uint8))
            m = cv2.copyMakeBorder(m, 0, 0, join, join, cv2.BORDER_CONSTANT)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, join), np.uint8))[:, join:-join]
            m = cv2.dilate(m, np.ones((3, 1), np.uint8))
            n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = (st[:, 2] >= long) & (st[:, 3] <= most + 14) & (np.bincount(lbl.ravel(), (r == v).ravel(), n) >= seen * st[:, 4])
            keep[0] = False
            k = keep[lbl]
            k = k.T if turned else k
            out[k & (out == 0)] = v
    return out


def strips(q, free, *, sure=0.2, wide=(18, 90), tall=6, tol=9, hidden=58, least=60, around=12, clear=0.85):
    """(x0, y0, x1, y1, type, pieces) of straight strips of one type (+1 n, -1 p) that lie alone in the other type.

    Wires and gates cross such a strip and part it. Its pieces lie in line, are equally wide, and between them nothing but
    metal is seen. Beside it and beyond both of its ends there is the other type (the more pieces, the less of it is
    asked for). The rim of a well is as thin, but it turns a corner at its ends and goes on.
    """
    s = np.where((free > 0) & (np.abs(q) > sure), np.sign(q), 0).astype(np.int8)
    out = []
    for turned in (False, True):
        S = np.ascontiguousarray(s.T) if turned else s
        H, W = S.shape
        for v in (1, -1):
            m = cv2.morphologyEx((S == v).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            _, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            st = st[1:]
            st = st[(st[:, 2] >= wide[0]) & (st[:, 2] <= wide[1]) & (st[:, 3] >= tall) & (st[:, 4] >= 0.6 * st[:, 2] * st[:, 3])]
            st = st[np.argsort(st[:, 1])]
            if not len(st):
                continue
            x0, y0, x1, y1 = st[:, 0], st[:, 1], st[:, 0] + st[:, 2], st[:, 1] + st[:, 3]
            after, first = np.full(len(st), -1), np.ones(len(st), bool)
            for i in range(len(st)):
                k = np.flatnonzero((y0 >= y1[i] - 2) & (y0 <= y1[i] + hidden) & (np.abs(x0 - x0[i]) <= tol) & (np.abs(x1 - x1[i]) <= tol))
                if len(k):
                    j = k[y0[k].argmin()]
                    gap = S[y1[i]:y0[j], max(x0[i], x0[j]) + 3:min(x1[i], x1[j]) - 3]
                    if not gap.size or (gap == -v).mean() < 0.25 or (gap == v).mean() > 0.1:      # both colours: dirt
                        after[i] = j
                        first[j] = False
            for i in np.flatnonzero(first):
                chain = [i]
                while after[chain[-1]] >= 0:
                    chain.append(after[chain[-1]])
                a, b, c, d = int(np.median(x0[chain])), int(y0[chain[0]]), int(np.median(x1[chain])), int(y1[chain[-1]])
                if d - b < least and len(chain) < 3 or d - b < 0.8 * (c - a):
                    continue
                beside = np.concatenate([S[y0[j]:y1[j], max(a - around - 4, 0):max(a - 3, 0)].ravel() for j in chain]
                                        + [S[y0[j]:y1[j], c + 3:c + around + 4].ravel() for j in chain])
                ends = [S[max(b - hidden, 0):max(b - 3, 0), a + 3:c - 3], S[d + 3:d + hidden, a + 3:c - 3]]
                seen = [e[e != 0] for e in (beside, *ends)]
                if len(seen[0]) < 40 or (seen[0] == -v).mean() < clear - min(0.03 * (len(chain) - 1), 0.15):
                    continue
                if any(len(e) >= 30 and (e == -v).mean() < 0.7 for e in seen[1:]) or max(len(e) for e in seen[1:]) < 30:
                    continue
                out.append(((b, a, d, c) if turned else (a, b, c, d)) + (v, len(chain)))
    return out


def two_widths(widths, *, lo=8, hi=60, few=100, share=0.12):
    """(how rare, width) of the rarest width between two peaks, compared with the lower of the two; None if there are no two peaks."""
    v = np.asarray([q for q in widths if lo <= q < hi])
    if len(v) < few:
        return None
    n = np.convolve(np.bincount(np.round(v).astype(int), minlength=hi + 1).astype(float), (0.25, 0.5, 0.25), "same")
    best = None
    for k in range(lo + 2, hi - 4):
        rare = n[k] / max(min(n[lo:k].max(), n[k + 1:].max()), 1e-9)
        if (v > k).mean() >= share and (v < k).mean() >= share and (best is None or rare < best[0]):
            best = float(rare), k, k + 1 + int(n[k + 1:].argmax())
    return best


def gate_widths(widths, *, most=RARE_WIDTH):
    """(least, most) width of the metal above a channel, if the chip was drawn with two clearly different widths; else None.

    ``widths`` are those of the metal between two diffusions of one type: wires over one strip, and gates. A process has
    a least width for either, and both are used nearly everywhere. The width between two peaks that is the rarest, compared
    with the lower of the two, parts them; it has to be rare indeed, ``most`` of that peak. Metal much wider than a gate, such as a supply line, is left undecided.
    """
    best = two_widths(widths)
    return (best[1], int(round(1.5 * best[2]))) if best and best[0] <= most else None


def end_votes(metal, q, free, *, deep=(8, 14, 20, 26), reach=16, slack=7, longest=320, least=60):
    """[(x, y, is it inside a well?)] at the ends of metal that is known to end over the body and not over diffusion.

    A gate is drawn longer than its channel is wide, so it ends over field on either side. A lone thin bar that no wire
    leads to is a strap, and its ends reach over the body as well. The colour around such an end is that of the body: n
    outside a well, p inside. Wires end both ways and say nothing.
    """
    _, ml, ms, _ = cv2.connectedComponentsWithStats((metal > 0).astype(np.uint8), connectivity=4)
    H, W = metal.shape
    views = [(lambda a: a, lambda x, y: (x, y)), (lambda a: a[:, ::-1], lambda x, y: (W - 1 - x, y)),
             (lambda a: a.T, lambda x, y: (y, x)), (lambda a: a.T[:, ::-1], lambda x, y: (y, H - 1 - x))]
    found = []
    for view, back in views:
        M, Q, F, L = (np.ascontiguousarray(view(a)) for a in (metal, q, free, ml))
        for x, y0, y1 in _tips(M, wmin=7, wmax=34):
            c, w = (y0 + y1) // 2, []
            for b in deep if x >= deep[-1] else ():
                r = M[max(c - 60, 0):c + 61, x - b]
                m = min(c, 60)
                if not r[m]:
                    break
                o = np.flatnonzero(r == 0)
                w.append(o[o > m].min(initial=len(r)) - o[o < m].max(initial=-1) - 1)
            if len(w) < len(deep) or max(w) - min(w) > slack or M[max(y0 - 6, 0):y1 + 7, x + 3:x + 3 + reach].any():
                continue                                     # a corner, or something right behind it
            p = slice(max(y0 - 2, 0), y1 + 3), slice(x + 3, x + 3 + reach)
            f = F[p] > 0
            if f.sum() < least:
                continue
            v = Q[p][f]
            if abs(v.mean()) > 0.3 and (np.sign(v) == np.sign(v.mean())).mean() > 0.8:
                found.append((*back(x + 8, c), float(np.median(w)), v.mean() < 0, int(L[c, x - 8])))
    wide = gate_widths([w for _, _, w, _, _ in found])
    if wide is None:
        return []
    lone = lambda m: min(ms[m, 2:4]) < wide[0] and max(ms[m, 2:4]) < longest      # noqa: E731
    return [(int(x), int(y), bool(p)) for x, y, w, p, m in found if wide[0] < w <= wide[1] or w < wide[0] and lone(m)]


def _cells(a, c):
    h, w = a.shape[0] // c, a.shape[1] // c
    return a[:h * c, :w * c].astype(np.float32).reshape(h, c, w, c).mean((1, 3))


def wide_areas(q, thin, *, reach=25, sure=0.15):
    """+1 in wide p areas on thick oxide, -1 in wide n areas, 0 elsewhere: diffusions are drawn as strips, wells and the open field are not.

    ``thin`` marks thin oxide, below metal as well: source and drain lie side by side there, and what parts them is hidden.
    A pixel counts if there is neither thin oxide nor the other type within ``reach`` px; whatever metal lies in between does
    not matter. On the CD4035A 95 % of such p pixels are well and all of the n pixels are field.
    """
    out = np.zeros(q.shape, np.float32)
    for side in (-1, 1):
        clear = (~((q * side < -sure) | thin)).astype(np.uint8)
        out[(q * side > sure) & (cv2.distanceTransform(clear, cv2.DIST_L2, 5) >= reach)] = -side
    return out


def find_wells(q, free, tint, dist, *, votes=(), known=(), pairs=(), wide=None, alone=ALONE, c=CELL):
    """(inside, evidence): a map of the wells in cells of ``c`` px, and what spoke for each cell.

    ``votes`` are those of ``end_votes`` or, with the sign of the colour that they speak about, of ``oxide.gate_votes``. ``known`` holds boxes (x0, y0, x1, y1, inside) given by hand.
    ``wide``: see ``wide_areas``. ``alone`` is the weight of a strip that lies alone in the other type; little where the gates are known, for field looks the same.
    ``pairs`` holds boxes (x0, y0, x1, y1, nats): see channels.py.
    """
    share = _cells(free > 0, c)
    v = _cells(np.where(free > 0, q, 0), c) / np.maximum(share, 1e-6)
    side = np.where((share > 0.3) & (np.abs(v) > 0.15), np.sign(v), 0)               # +1 n, -1 p, 0 not to be told
    ok = (free > 0) & ~np.isnan(tint)
    m = _cells(ok, c)
    active = np.where(m > 0.15, np.clip(_cells(np.where(ok, tint, 0), c) / np.maximum(m, 1e-6), -1, 1), 0)
    e = np.where(_cells(dist >= OPEN_PX, c) > 0.5, -OPEN, TINT * active) * side       # n below thin oxide lies in a well, p does not
    sure, broad = rims(q, free, RIM_PX[0]), rims(q, free, RIM_PX[1], long=150)
    rim = np.where(sure != 0, sure, np.where(broad < 0, 0.4 * broad, 0))
    e -= np.clip(4 * RIM * _cells(rim, c), -RIM, RIM)
    for x0, y0, x1, y1, v, pieces in strips(q, free):
        e[y0 // c:y1 // c + 1, x0 // c:x1 // c + 1] = alone * v * min(1.0, pieces / 3)
    if wide is not None:
        e += WIDE * _cells(wide, c) / np.maximum(share, 0.2)
    for x0, y0, x1, y1, v in pairs:
        k = slice(y0 // c, max(y1 // c, y0 // c + 1)), slice(x0 // c, max(x1 // c, x0 // c + 1))
        e[k] += v / max(e[k].size, 1)
    for x, y, inside, *colour in votes:
        k = slice(max(y // c - 1, 0), y // c + 2), slice(max(x // c - 1, 0), x // c + 2)
        here = side[k] == (colour[0] if colour else -1 if inside else 1)             # the cells of that colour around the end
        e[k] += np.where(here, (VOTE if inside else -VOTE) / max(here.sum(), 1), 0)
    for x0, y0, x1, y1, inside in known:
        e[y0 // c:max(y1 // c, y0 // c + 1), x0 // c:max(x1 // c, x0 // c + 1)] = 50.0 if inside else -50.0
    n = np.arange(e.size).reshape(e.shape)
    a, b = np.r_[n[:-1].ravel(), n[:, :-1].ravel()], np.r_[n[1:].ravel(), n[:, 1:].ravel()]
    s, t = side.ravel()[a], side.ravel()[b]
    told = (s != 0) & (t != 0)
    into = np.where(told, np.where((s > 0) & (t < 0), EDGE, WRONG), HIDDEN)          # a outside, b inside
    out = np.where(told, np.where((s < 0) & (t > 0), EDGE, WRONG), HIDDEN)
    e = e.ravel()
    inside = np.asarray(fusion._min_cut(e.size, np.maximum(-e, 0), np.maximum(e, 0), a, b, into, out), bool)
    inside, e = inside.reshape(n.shape), e.reshape(n.shape)
    return drop_empty(inside, side, (np.abs(e) >= 50) | (_cells(dist >= OPEN_PX, c) > 0.5)), e


def pairs_on_wires(gates, inside, *, true=0.85, wider=0.75, clearly=1.2, few=2, many=12, c=CELL):
    """How much better than chance the well map ``inside`` makes pairs of the gates on every wire, in nats.

    In CMOS a wire that drives gates drives an NMOS transistor for every PMOS one, and only NMOS lie in wells. And holes move
    more slowly than electrons, so of such a pair the PMOS transistor is drawn wider, or both alike (UM66T), which then says
    nothing: only gates that differ by ``clearly`` times count. ``gates``: array of (wire, x, y, length); the length of a
    gate is the width of its transistor. ``true`` and ``wider``: share of the wires where the one and the other shows; a
    gate that was missed or a contact taken for one spoils it. Wires with ``many`` gates would have both types by chance."""
    if not len(gates):
        return 0.0
    v = inside[np.minimum(gates[:, 2] // c, inside.shape[0] - 1), np.minimum(gates[:, 1] // c, inside.shape[1] - 1)].astype(bool)
    p, out = v.mean(), 0.0
    order = np.argsort(gates[:, 0], kind="stable")
    for own in np.split(order, np.flatnonzero(np.diff(gates[order, 0])) + 1):
        n, k = len(own), int(v[own].sum())
        if not few <= n <= many:
            continue
        chance = np.clip(1 - p ** n - (1 - p) ** n, 0.02, 0.98)
        out += np.log(true / chance if 0 < k < n else (1 - true) / (1 - chance))
        if 0 < k < n:
            ratio = np.median(gates[own[~v[own]], 3]) / np.median(gates[own[v[own]], 3])
            out += np.log(2 * wider) if ratio > clearly else np.log(2 * (1 - wider)) if ratio < 1 / clearly else 0
    return float(out)


def rim_in_wells(inside):
    """Share of the edge of the die that would lie in a well. There is substrate all around a circuit."""
    return float(np.r_[inside[0], inside[-1], inside[:, 0], inside[:, -1]].mean())


def drop_empty(inside, side, keep, *, most=1000, few=0.2):
    """Turn small wells that hold no n, and small gaps in a well that hold no p: there is nothing to draw them for.

    ``keep`` marks cells known otherwise: by hand, or because they lie too far from any metal to be diffusion.
    """
    inside = inside.copy()
    for kind, needs in ((True, 1), (False, -1)):
        n, lbl, st, _ = cv2.connectedComponentsWithStats((inside == kind).astype(np.uint8), connectivity=4)
        l = lbl.ravel()                                                                                # noqa: E741
        told, has = np.bincount(l, (side != 0).ravel(), n), np.bincount(l, (side == needs).ravel(), n)
        turn = (st[:, 4] <= most) & (has <= few * told) & (told > 0) & (np.bincount(l, keep.ravel(), n) == 0)
        turn[0] = False
        inside[turn[lbl]] = not kind
    return inside


def classes_of(tiles, n, q, inside, *, c=CELL):
    """(class, trust) of each region: p or n from its colour, field or diffusion from the well."""
    h, w = tiles.shape
    y, x = np.minimum(np.arange(h) // c, inside.shape[0] - 1), np.minimum(np.arange(w) // c, inside.shape[1] - 1)
    t = tiles.ravel()
    size = np.maximum(np.bincount(t, minlength=n), 1)
    colour = np.bincount(t, np.clip(q, -1, 1).ravel(), n) / size
    well = np.bincount(t, inside[y][:, x].ravel(), n) / size
    out = np.where(colour > 0, np.where(well > 0.5, ND, NF), np.where(well > 0.5, PF, PD))
    return out, np.clip(np.abs(colour) * 2, 0, 1) * np.abs(2 * well - 1)

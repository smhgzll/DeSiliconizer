"""What a supply line crosses is no transistor.

With its gate at the supply of its own body a transistor never conducts, so nobody draws one.
Switched-off cells of a mask ROM are the exception. There the metal is a tab above the channel,
while a supply line runs straight on.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..segmentation.classes import ND, PD
from ..segmentation.supply import Supply, beside, metal_of


def runs_on(metal, s, *, far=26, near=9):
    """On how many sides does the metal run on past the diffusion, as wide as it is above it?"""
    M = metal if s.axis == 0 else metal.T
    x0, y0, x1, y1 = s.box
    p0, p1, a, b = (x0, x1, y0, y1) if s.axis == 0 else (y0, y1, x0, x1)
    top = max(a - 12, 0)
    band, mid = M[top:b + 12] > 0, (a + b) // 2 - top

    def width(c):
        col = band[:, c]
        if not col[mid]:
            return 0
        gap = np.flatnonzero(~col)
        k = np.searchsorted(gap, mid)
        return (gap[k] if k < len(gap) else len(col)) - (gap[k - 1] + 1 if k else 0)
    own, n = float(np.median([width(c) for c in range(p0, p1)])), 0
    for q in (range(p0 - far, p0 - near + 1), range(p1 + near - 1, p1 + far)):
        w = [width(c) for c in q if 0 <= c < M.shape[1]]
        n += len(w) == len(q) and min(w) >= 0.8 * own and max(w) <= 1.35 * own + 3
    return n


def edge_below(lines, metal, s, *, thr=5.0):
    """Share of the metal's width on which the diffusion's edges can be seen to run on."""
    A, M = (lines, metal) if s.axis == 0 else (lines.T, metal.T)
    x0, y0, x1, y1 = s.box
    p0, p1, a, b = (x0, x1 - 1, y0, y1 - 1) if s.axis == 0 else (y0, y1 - 1, x0, x1 - 1)
    got = []
    for p in (p0, p1):
        lo, best = max(p - 9, 0), 0.0
        for u, v in ((max(a - 9, 0), max(a - 1, 1)), (b + 2, b + 10)):
            w = np.where(M[u:v, lo:p + 10] > 0, 0, A[u:v, lo:p + 10]).astype(float)
            if not w.size or w.mean(0).max() < 4:
                continue
            q = lo + int(w.mean(0).argmax())
            on = A[a + 5:b - 4, max(q - 3, 0):q + 4]
            if on.size:
                best = max(best, float((on.max(1) >= thr).mean()))
        got.append(best)
    return sum(got) / 2


def _covers(w, s, *, along=0.9, across=0.3):
    """Does a contact window span the place from side to side? The rim of a gate's thin oxide can pass
    for the end of a window, but such a window begins inside the gate and covers a part of it."""
    x0, y0, x1, y1 = s.box
    over = [(min(x1, w[2]) - max(x0, w[0])) / (x1 - x0), (min(y1, w[3]) - max(y0, w[1])) / (y1 - y0)]
    return over[s.axis] >= along and over[1 - s.axis] > across


def reread(sites, supplies, windows, lab, ml, metal, lines, *, seen=0.7):
    """Correct the places on supply lines in place; returns those that remain."""
    cut, out = defaultdict(list), []
    for w in windows:
        cut[metal_of(ml, w)].append(w)
    for s in sites:
        q = supplies.get(s.metal)
        if q is None or s.kind != "gate":
            out.append(s)
            continue
        if any(_covers(w, s) for w in cut[s.metal]):
            continue                                         # the metal touches the silicon here
        n, dead = runs_on(metal, s), (lab[s.a] == ND) == q.ground
        if n == 2 or n == 1 and dead or n and edge_below(lines, metal, s) >= seen:
            s.kind, s.plain, s.tip, s.wrapped, s.conf = "cross", True, False, False, 0.9
            s.why = f"rule: a {'ground' if q.ground else 'power'} line runs straight over it, and a transistor there would {'never' if dead else 'always'} conduct; here: {s.why}"
        out.append(s)
    return out


def led_to(d, raw, *, sure=450):
    """{metal: Supply} for the metal that contacts connect to a supply, except inputs of gates.

    A metal over a PMOS at power and an NMOS at ground is the input of a gate. If a single contact seems to lead from
    there to a supply, that contact is what to doubt; several good ones (``sure``, as min_cut counts them) say that the
    transistors are misread.
    """
    from .connect import min_cut
    at, out = defaultdict(set), {}
    for t in d.transistors:
        x0, y0, x1, y1 = (int(v) for v in t.bbox)
        below = np.bincount(raw.metal_lbl[y0:y1 + 1, x0:x1 + 1].ravel())
        below[0] = 0
        at[int(below.argmax())] |= {(t.type, r) for r in (d.vdd, d.gnd) if r in (t.source, t.drain)}
    for n in d.nets:
        if n.id not in (d.vdd, d.gnd):
            continue
        for m in (int(m) for m in n.metal if m not in raw.supplies):
            if {("pmos", d.vdd), ("nmos", d.gnd)} <= at[m] and min_cut(raw.links, ("m", m), ("s", 0 if n.id == d.gnd else 1))[1] < sure:
                continue
            x, y, w, h = (int(v) for v in raw.metal_stats[m, :4])
            out[m] = Supply(n.id == d.gnd, 0, 0, (x + w // 2, y + h // 2))
    return out


def fed(windows, seg, ml):
    """(metal, tile, window) where a window lies inside diffusion: the metal is wired to it."""
    lab, out = seg.label, []
    for w in windows:
        a, b = beside(seg.tiles, w, reach=14)
        for k in (PD, ND):
            if len(a) and len(b) and min((lab[a] == k).mean(), (lab[b] == k).mean()) > 0.8:
                m = metal_of(ml, w)
                out += [(m, int(t), w) for t in {int(np.bincount(v[lab[v] == k]).argmax()) for v in (a, b)}]
    return out

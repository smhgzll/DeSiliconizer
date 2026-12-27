"""The layout drawn anew: every wire, strip, contact and transistor as a standard part on the grid of the chip.

A photograph gives edges that wobble by a pixel or two. The people who drew the chip placed everything on a grid, and that grid
can be found again: the edges of the wires repeat with its step. Here it is measured, and every part is put back on it.
The result says the same as the design: which net a part belongs to is taken from there and never from the drawing.
"""
from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context

import cv2
import numpy as np
from scipy import ndimage

from ..segmentation.metalgate import ND, PD
from . import strips

WIRE = 3                    # units: the thinnest wire
SEEN = 0.2                  # share of the wires that have to lie on a grid, beyond chance
CONTACT = 3                 # units: side of a contact
APART = 8                   # units between two contacts of one wire
FOLDED = 14                 # units: a gate whose box is wider than this both ways is folded
NEAR = 0.9                  # units within which two edges are one


@dataclass
class Grid:
    unit: float = 4.0
    found: bool = False
    share: float = 0.0
    step: int = 100                                       # px between the places where the offset is known
    dx: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    dy: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))

    def offset(self, x, y):
        q = [[min(max(y / self.step, 0), self.dx.shape[0] - 1)], [min(max(x / self.step, 0), self.dx.shape[1] - 1)]]
        return float(ndimage.map_coordinates(self.dx, q, order=1)[0]), float(ndimage.map_coordinates(self.dy, q, order=1)[0])

    def box(self, q):
        """A box in pixels in units, not rounded."""
        ox, oy = self.offset((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
        return (q[0] - ox) / self.unit, (q[1] - oy) / self.unit, (q[2] - ox) / self.unit, (q[3] - oy) / self.unit

    @property
    def origin(self):
        return float(np.mean(self.dx)), float(np.mean(self.dy))


def find_grid(rects, shape):
    """The step of the drawing grid and its offset over the picture, from thin wires: [(x0, y0, x1, y1, upright?)]."""
    q = np.array([r[:4] for r in rects if r[4] is not None], float).reshape(-1, 4)
    up = np.array([bool(r[4]) for r in rects if r[4] is not None])
    across = np.where(up, q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    along = np.where(up, q[:, 3] - q[:, 1], q[:, 2] - q[:, 0])
    if not len(q):
        return Grid()
    long_ = along > 4 * across
    thin = float(np.median(across[long_][across[long_] <= np.percentile(across[long_], 60)])) if long_.any() else float(np.median(across))
    k = long_ & (np.abs(across - thin) < 0.25 * thin)
    g = Grid(unit=thin / WIRE)
    if not k.any():
        return g
    q, up = q[k], up[k]
    mid = np.where(up, q[:, 0] + q[:, 2], q[:, 1] + q[:, 3]) / 2
    for a, name in ((True, "dx"), (False, "dy")):          # without a common grid: at least the offset that suits most wires
        z = np.exp(2j * np.pi * (mid[up == a] / g.unit - WIRE / 2)).sum()
        setattr(g, name, np.full((2, 2), np.angle(z) / (2 * np.pi) * g.unit))
    if len(mid) < 60:
        return g
    at = np.c_[(q[:, 0] + q[:, 2]) / 2, (q[:, 1] + q[:, 3]) / 2]

    def share(u, size):
        s = n = 0
        for a in (True, False):
            cell = (at[up == a] // size) @ (1, 1000)
            z = np.exp(2j * np.pi * mid[up == a] / u)
            for c in np.unique(cell):
                w = z[cell == c]
                if len(w) >= 8:
                    s, n = s + (abs(w.sum()) ** 2 - len(w)) / len(w), n + len(w)
        return s / max(n, 1)
    # half a grid step would fit just as well, so a coarser one is taken if it fits
    us = np.arange(0.8, 1.25, 0.004) * thin / WIRE
    s = np.array([share(u, 800) for u in us])
    u = us[s.argmax()]
    fine = u * np.arange(0.994, 1.006, 0.0004)
    u = fine[np.argmax([share(v, 2500) for v in fine])]
    g.share = float(share(u, 800))
    if g.share < SEEN:
        return g
    g.unit, g.found = float(u), True
    h, w = (int(np.ceil(v / g.step)) + 1 for v in shape)
    gy, gx = np.mgrid[:h, :w] * float(g.step)
    for a, name in ((True, "dx"), (False, "dy")):
        z = np.exp(2j * np.pi * (mid[up == a] / u - WIRE / 2))
        p = at[up == a]
        f = np.zeros((h, w), complex)
        for (x, y), v in zip(p, z):
            f += v * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * 450.0 ** 2))
        ph = np.angle(f * np.exp(-1j * np.angle(z.sum())))
        ph = np.unwrap(np.unwrap(ph, axis=0), axis=1) + np.angle(z.sum())
        setattr(g, name, ph / (2 * np.pi) * u)
    return g


def standard(w):
    """Width in units of what was measured as ``w``: wires all alike, gates and supply lines in whole units."""
    n = int(round(w))
    return WIRE if n <= WIRE + 1 else 6 if n == 5 else n


def _touch(a, b, by=0.0):
    """Do two boxes overlap or share an edge? A common corner is not enough."""
    x, y = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return x >= -by and y >= -by and max(x, y) > 0


def snap(rects, grid, *, stops=(), lanes=None):
    """Strips of one shape, in pixels, to whole units. Edges in line stay in line, and what touched still touches.

    ``stops``: boxes in units at which a strip has to end, with the free edges as measured: [(measured, whole)].
    ``lanes``: the edges across every strip, where they are known already.
    """
    raw = [grid.box(r) for r in rects]
    n = len(raw)
    out = [[None] * 4 for _ in range(n)]
    order = sorted(range(n), key=lambda i: -max(raw[i][2] - raw[i][0], raw[i][3] - raw[i][1]))
    # across the strip first
    done = {0: [], 1: []}
    for i in order:
        up = rects[i][4]
        if up is None:
            continue
        k = 0 if up else 1
        if lanes and lanes[i]:
            out[i][k], out[i][k + 2] = lanes[i]
            done[k].append(i)
            continue
        a, b, s0, s1 = raw[i][k], raw[i][k + 2], raw[i][1 - k], raw[i][3 - k]
        w, lo, hi = standard(b - a), None, None
        for j in done[k]:
            if min(s1, raw[j][3 - k]) - max(s0, raw[j][1 - k]) < -1.5 or min(b, raw[j][k + 2]) - max(a, raw[j][k]) < 0:
                continue
            for e in (k, k + 2):
                lo = out[j][e] if lo is None and abs(raw[j][e] - a) < NEAR else lo
                hi = out[j][e] if hi is None and abs(raw[j][e] - b) < NEAR else hi
        if lo is None and hi is None:
            lo = int(np.floor((a + b - w) / 2 + 0.5))
        if lo is None:
            lo = hi - w
        elif hi is None or hi - lo < 2 or abs(hi - lo - w) > 1:
            hi = lo + w
        out[i][k], out[i][k + 2] = lo, hi
        done[k].append(i)
    # then the ends: flush with the strip that the end lies in, or at a stop
    for i in range(n):
        for e in range(4):
            if out[i][e] is not None:
                continue
            v, k, best = raw[i][e], e % 2, None
            for q, s in stops:
                if min(q[3 - k], raw[i][3 - k]) - max(q[1 - k], raw[i][1 - k]) > 1:
                    o = (e + 2) % 4                       # a low end meets the high side of the stop
                    if abs(q[o] - v) < 2.6 and (best is None or abs(q[o] - v) < best[0]):
                        best = (abs(q[o] - v), s[o])
            if best is None:
                for j in range(n):
                    if j != i and out[j][e] is not None and rects[j][4] is not None and _touch(raw[i], raw[j], 0.6) and abs(raw[j][e] - v) < 1.2:
                        if best is None or abs(raw[j][e] - v) < best[0]:
                            best = (abs(raw[j][e] - v), out[j][e])
            out[i][e] = int(np.floor(v + 0.5)) if best is None else best[1]
    for q in out:
        q[2], q[3] = max(q[2], q[0] + 1), max(q[3], q[1] + 1)
    _rejoin(raw, out)
    keep = []
    for i in order:                                       # what lies inside another part says nothing
        q = out[i]
        if not any(p[0] <= q[0] and p[1] <= q[1] and p[2] >= q[2] and p[3] >= q[3] for p in keep):
            keep.append(q)
    return keep


def _groups(boxes):
    """Number of the group of every box; boxes that touch are in one group."""
    n = len(boxes)
    p = list(range(n))

    def find(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i
    if n:
        b = np.array(boxes, float)
        for i in range(n):
            x = np.minimum(b[i, 2], b[i + 1:, 2]) - np.maximum(b[i, 0], b[i + 1:, 0])
            y = np.minimum(b[i, 3], b[i + 1:, 3]) - np.maximum(b[i, 1], b[i + 1:, 1])
            for j in np.flatnonzero((x >= 0) & (y >= 0) & (np.maximum(x, y) > 0)):
                p[find(i)] = find(i + 1 + int(j))
    return [find(i) for i in range(n)]


def _rejoin(raw, out):
    """Rounding may part two strips that touched: the end of one is moved until they touch again."""
    for _ in range(len(out)):
        g = _groups(out)
        if len(set(g)) <= 1:
            return
        best = None
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if g[i] != g[j]:
                    a, b = raw[i], raw[j]
                    far = max(max(a[0], b[0]) - min(a[2], b[2]), 0) + max(max(a[1], b[1]) - min(a[3], b[3]), 0)
                    if best is None or far < best[0]:
                        best = (far, i, j)
        _, i, j = best
        a, b = out[i], out[j]
        if (a[2] - a[0]) * (a[3] - a[1]) > (b[2] - b[0]) * (b[3] - b[1]):
            a, b = b, a
        for k in (0, 1):                                   # the smaller one grows towards the other
            if a[k] > b[k + 2]:
                a[k] = b[k + 2]
            elif a[k + 2] < b[k]:
                a[k + 2] = b[k]
        if not _touch(a, b):                               # only a corner in common
            a[0] -= a[0] == b[2]
            a[2] += a[2] == b[0]


def _pads(m, side):
    """Where a square of this side covers most of a shape that dirt or a bond ball has spoiled: x0, y0, or None."""
    h, w = m.shape
    p = np.pad(m.astype(np.float32), side // 3)
    s = cv2.boxFilter(p, -1, (side, side), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return (x - side // 3, y - side // 3) if s[y, x] > 0.6 else None


_job = {}


def _cut(k):
    y, x = (s.start for s in _job["at"][k])
    m = _job["lbl"][_job["at"][k]] == k + 1
    return [(q[0] + x, q[1] + y, q[2] + x, q[3] + y, q[4]) for q in strips.rectangles(m)]


def _cut_all(lbl, least):
    """{label: strips in pixels} for every shape in an image of labels."""
    at = ndimage.find_objects(lbl)
    size = np.bincount(lbl.ravel(), minlength=len(at) + 1)
    todo = [k for k, s in enumerate(at) if s is not None and size[k + 1] >= least]
    todo.sort(key=lambda k: -(at[k][0].stop - at[k][0].start) * (at[k][1].stop - at[k][1].start))
    _job.update(lbl=lbl, at=at)
    try:
        n = min(max((os.cpu_count() or 2) - 2, 1), 6)
        if n > 1 and len(todo) > 200:
            try:
                with ProcessPoolExecutor(n, mp_context=get_context("fork")) as ex:
                    return dict(zip([k + 1 for k in todo], ex.map(_cut, todo, chunksize=4)))
            except (ValueError, OSError):                  # no fork on this system
                pass
        return {k + 1: _cut(k) for k in todo}
    finally:
        _job.clear()


def diffusion_nets(r):
    """Image of net ids of the diffusion, continued below wires that only cross it; -1 elsewhere."""
    of_tile = np.full(len(r.seg.label), -1, np.int32)
    for n in r.design.nets:
        of_tile[n.tiles] = n.id
    of_tile[~np.isin(r.seg.label, (ND, PD))] = -1
    of_tile[0] = -1
    im = of_tile[r.seg.tiles]
    for s in r.raw.sites:
        if s.kind in ("cross", "end", "cover") and of_tile[s.a] >= 0:
            x0, y0, x1, y1 = s.box
            im[max(y0 - 2, 0):y1 + 2, max(x0 - 2, 0):x1 + 2] = of_tile[s.a]
    return im


@dataclass
class Layout:
    grid: Grid
    metal: list = field(default_factory=list)             # (net or None, x0, y0, x1, y1), all in units
    diff: list = field(default_factory=list)              # (net, is it n-type?, x0, y0, x1, y1)
    contacts: list = field(default_factory=list)          # (net, x0, y0, x1, y1, confidence)
    channels: dict = field(default_factory=dict)          # transistor id: for each of its parts [(x0, y0, x1, y1, does the current run upright?)]
    cells: list = field(default_factory=list)             # places of a mask ROM, see program.py


def _channel(q, grid, gate, axis):
    """The part of a gate over a strip, as measured but cut to the gate metal: (box, box as measured, fixed length edges or None)."""
    raw = grid.box(q)
    k = 1 if axis == 0 else 0                              # the channel is long in this direction
    best = (0, None)
    for m in gate:
        if m[k + 2] - m[k] <= raw[k + 2] - raw[k] + 2.5:
            over = [min(m[e + 2], raw[e + 2]) - max(m[e], raw[e]) for e in (0, 1)]
            if min(over) > 0 and over[0] * over[1] > best[0]:
                best = (over[0] * over[1], m)
    m, out = best[1], list(raw)
    if m is None or min(m[3 - k], raw[3 - k]) - max(m[1 - k], raw[1 - k]) < 0.35 * (raw[3 - k] - raw[1 - k]):
        n = max(standard(raw[k + 2] - raw[k] - 3), 2)      # the gap seen is wider than the gate by both outlines
        lo = int(np.floor((raw[k] + raw[k + 2] - n) / 2 + 0.5))
        return out, raw, (lo, lo + n)
    if out[1 - k] < m[1 - k] - 1.5:                        # the gate begins later than the strips beside it
        out[1 - k] = float(m[1 - k])
    if out[3 - k] > m[3 - k] + 1.5:
        out[3 - k] = float(m[3 - k])
    return out, raw, (m[k], m[k + 2])


def _lanes(items, far=12.0, by=1.6):
    """Common edges for pieces of one strip: [(across0, across1, along0, along1, upright?)] in; whole edges and groups out.

    A strip goes on behind every gate; seen piece by piece, its edges would jump by a unit.
    """
    n = len(items)
    q = np.array([i[:4] for i in items], float).reshape(-1, 4)
    up = np.array([bool(i[4]) for i in items])
    p = list(range(n))

    def find(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i
    for u in (True, False):
        o = np.flatnonzero(up == u)
        o = o[np.argsort(q[o, 0])]
        for a, i in enumerate(o):
            for j in o[a + 1:]:
                if q[j, 0] - q[i, 0] > by:
                    break
                if abs(q[j, 1] - q[i, 1]) <= by and max(q[i, 2], q[j, 2]) - min(q[i, 3], q[j, 3]) <= far:
                    p[find(int(i))] = find(int(j))
    group = defaultdict(list)
    for i in range(n):
        group[find(i)].append(i)
    out = [None] * n
    for g in group.values():
        w = q[g, 3] - q[g, 2] + 1.0
        o = np.argsort(q[g, 0]), np.argsort(q[g, 1])
        lo, hi = (float(q[g, e][o[e]][np.searchsorted(np.cumsum(w[o[e]]), w.sum() / 2)]) for e in (0, 1))
        size = max(standard(hi - lo), 2)
        a = int(np.floor((lo + hi - size) / 2 + 0.5))
        for i in g:
            out[i] = (a, a + size)
    return out, list(group.values())


def _meet(items, edges, groups, gates, most=3.6):
    """Move the long edges of strips to the gates that lie along them. ``gates``: [(box, does the current run upright?)] in units."""
    lo = {u: sorted((q[1 if u else 0], q[0 if u else 1], q[2 if u else 3], q[3 if u else 2]) for q, a in gates if a == u) for u in (True, False)}
    for g in groups:
        if items[g[0]][4] is None:
            continue
        u, (e0, e1) = not items[g[0]][4], edges[g[0]]       # the current crosses the strip
        far = {0: [], 1: []}
        for a, s0, s1, b in lo[u]:                         # gate from a to b in the direction across the strip
            if a > e1 + most:
                break
            if any(min(items[i][3], s1) - max(items[i][2], s0) > 1 for i in g):
                if 0 <= a - e1 <= most or -1 <= a - e1 < 0:
                    far[1].append(a)
                elif abs(e0 - b) <= most and b - 1 <= e0:
                    far[0].append(b)
        e = [int(np.median(far[0])) if far[0] else e0, int(np.median(far[1])) if far[1] else e1]
        if e[1] - e[0] >= 2:
            for i in g:
                edges[i] = tuple(e)


def standard_layout(r, least=60) -> Layout:
    """Everything of the design as standard parts. Needs the images of an analysis."""
    d, ml = r.design, r.raw.metal_lbl
    shape = ml.shape
    of_metal = {m: n.id for n in d.nets for m in n.metal}
    cut = _cut_all(ml, least)
    border = set(np.unique(np.r_[ml[0], ml[-1], ml[:, 0], ml[:, -1]]).tolist())     # what the picture cuts off lies outside the chip
    cut = {k: v for k, v in cut.items() if k in of_metal or k not in border}
    grid = find_grid([q for v in cut.values() for q in v], shape)
    out = Layout(grid)
    # pads are squares of one size. Dirt and bond wires make them larger, seldom smaller, so the short side tells it
    square = {}
    for k, v in cut.items():
        p = [q for q in v if q[4] is None and min(q[2] - q[0], q[3] - q[1]) > 0]
        if p:
            x0, y0, x1, y1 = min(q[0] for q in p), min(q[1] for q in p), max(q[2] for q in p), max(q[3] for q in p)
            if min(x1 - x0, y1 - y0) > 60 * grid.unit:
                square[k] = (x0, y0, x1, y1, sum((q[2] - q[0]) * (q[3] - q[1]) for q in p) / ((x1 - x0) * (y1 - y0)))
    short = [min(q[2] - q[0], q[3] - q[1]) for q in square.values() if 0.74 < (q[2] - q[0]) / (q[3] - q[1]) < 1.35 and q[4] > 0.75]
    side = int(round(float(np.median(short)) / grid.unit)) if len(short) >= 2 else 0
    rim = (min(q[0] for q in square.values()), min(q[1] for q in square.values()), max(q[2] for q in square.values()), max(q[3] for q in square.values())) if square else None
    parts = {}
    for k, v in cut.items():
        fixed = []
        if side and k in square:
            x0, y0, x1, y1, _ = square[k]
            px = int(round(side * grid.unit))
            alone = all(0.75 * px < b - a < 1.6 * px for a, b in ((x0, x1), (y0, y1)))
            if alone or min(x1 - x0, y1 - y0) > 0.75 * px and min(x0 - rim[0], y0 - rim[1], rim[2] - x1, rim[3] - y1) < px / 4:       # or with more metal of its net, at the rim
                w = (max(x0 - px // 4, 0), max(y0 - px // 4, 0), x1 + px // 4, y1 + px // 4)
                at = _pads(ml[w[1]:w[3], w[0]:w[2]] == k, px)
                if at:
                    q = [int(np.floor(c + 0.5)) for c in grid.box((at[0] + w[0], at[1] + w[1], at[0] + w[0] + px, at[1] + w[1] + px))]
                    fixed = [[q[0], q[1], q[0] + side, q[1] + side]]
                    # what lies close around it is dirt, unless it is a wire that leads away or another plate
                    wide = lambda m: [fixed[0][0] - m, fixed[0][1] - m, fixed[0][2] + m, fixed[0][3] + m]                 # noqa: E731,B023
                    v = [s for s in v if not _inside(grid.box(s), wide(side / 4 if s[4] is None else side / 10)) and not (alone and s[4] is None)]
        parts[k] = fixed + snap(v, grid)
        if fixed:
            _rejoin([list(map(float, q)) for q in parts[k]], parts[k])
    by_net = defaultdict(list)
    for k, v in parts.items():
        net = of_metal.get(k)
        by_net[net] += v
        out.metal += [(net, *q) for q in v]
    # diffusion and the channels between: pieces in line get common edges
    axis = {tuple(q.box): q.axis for q in r.raw.sites if q.kind == "gate"}
    im = _healed(diffusion_nets(r))
    lbl = _label_nets(im)
    first, strips_of = ndimage.find_objects(lbl), _cut_all(lbl, least)
    items, where = [], []
    for k, v in strips_of.items():
        for i, q in enumerate(v):
            if q[4] is not None:
                u = grid.box(q)
                items.append((u[0], u[2], u[1], u[3], True) if q[4] else (u[1], u[3], u[0], u[2], False))
                where.append((k, i))
    chan, gate_of = [], {t.id: t.gate for t in d.transistors}
    for t in d.transistors:
        for b in t.parts:
            a = axis.get(tuple(b))
            a = _axis(im, b, t) if a is None else a
            q, raw, length = _channel(b, grid, by_net[t.gate], a)
            chan.append((t.id, raw, length, a))
            items.append((q[0], q[2], q[1], q[3], True) if a == 0 else (q[1], q[3], q[0], q[2], False))
    edges, groups = _lanes(items)
    gates = [((e[0], lo, e[1], hi) if a == 0 else (lo, e[0], hi, e[1]), a == 0) for (_, _, (lo, hi), a), e in zip(chan, edges[len(where):])]
    n = len(where)
    _meet(items, edges, [[i for i in g if i < n] for g in groups if g[0] < n or any(i < n for i in g)], gates)
    lanes = defaultdict(dict)
    for (k, i), e in zip(where, edges):
        lanes[k][i] = e
    stops, cell, near = [], 256, defaultdict(list)
    for (t, raw, (lo, hi), a), (x0, x1) in zip(chan, edges[len(where):]):
        q = (x0, lo, x1, hi) if a == 0 else (lo, x0, hi, x1)
        if min(raw[2] - raw[0], raw[3] - raw[1]) > FOLDED:                             # the gate winds between its strips: its metal is the channel
            fold = [(max(m[0], q[0]), max(m[1], q[1]), min(m[2], q[2]), min(m[3], q[3])) for m in by_net[gate_of[t]]]
            fold = [(*m, m[2] - m[0] > m[3] - m[1]) for m in fold if m[2] - m[0] > 1 and m[3] - m[1] > 1]
            if fold:
                out.channels.setdefault(t, []).append(fold)
                continue
        out.channels.setdefault(t, []).append([(*q, a == 0)])
        for cx in range(int(raw[0] - 4) // cell, int(raw[2] + 4) // cell + 1):
            for cy in range(int(raw[1] - 4) // cell, int(raw[3] + 4) // cell + 1):
                near[cx, cy].append(len(stops))
        stops.append((raw, q))
    for k, v in strips_of.items():
        s = first[k - 1]
        q = grid.box((s[1].start, s[0].start, s[1].stop, s[0].stop))
        ids = {i for cx in range(int(q[0]) // cell, int(q[2]) // cell + 1) for cy in range(int(q[1]) // cell, int(q[3]) // cell + 1) for i in near[cx, cy]}
        m = lbl[s] == k
        t = r.seg.label[r.seg.tiles[s][m]]
        ntype = bool(np.sum(t == ND) > np.sum(t == PD))
        net = int(im[s][m][0])
        out.diff += [(net, ntype, *q) for q in snap(v, grid, stops=[stops[i] for i in ids if _touch(stops[i][0], q, 4)], lanes=[lanes[k].get(i) for i in range(len(v))])]
    _reach(d, out)
    # contacts: in the middle of the wire
    seen = set()
    for c in sorted(d.contacts, key=lambda c: -c.ev.conf):
        net = of_metal.get(c.metal)
        x, y = grid.box((c.x, c.y, c.x, c.y))[:2]
        q = _contact(x, y, parts.get(c.metal, []))
        if net is not None and q is not None and not any((net, q[0] + i, q[1] + j) in seen for i in range(1 - APART, APART) for j in range(1 - APART, APART)):
            seen.add((net, q[0], q[1]))
            out.contacts.append((net, *q, c.ev.conf))
    whole = lambda v: None if v is None else bool(v) if isinstance(v, (bool, np.bool_)) else int(v)            # noqa: E731
    out.metal, out.diff = ([tuple(map(whole, q)) for q in v] for v in (out.metal, out.diff))
    out.contacts = [(*map(whole, q[:5]), float(q[5])) for q in out.contacts]
    out.channels = {t: [[tuple(map(whole, q)) for q in f] for f in v] for t, v in out.channels.items()}
    return out


def _reach(d, out, most=5):
    """Fill what is left between a channel and the strips at its ends, so that the drawing shows where the current goes."""
    of = defaultdict(list)
    for net, ntype, *q in out.diff:
        of[net].append((q, ntype))
    for t in d.transistors:
        for q in (f[0] for f in out.channels.get(t.id, ()) if len(f) == 1):
            k = 1 if q[4] else 0
            for net in {t.source, t.drain}:
                best = None
                for low in (True, False):
                    for p, ntype in of[net]:
                        if min(p[3 - k], q[3 - k]) - max(p[1 - k], q[1 - k]) < 1:
                            continue
                        gap = q[k] - p[k + 2] if low else p[k] - q[k + 2]
                        if -2 <= gap <= most and (best is None or gap < best[0]):
                            best = (gap, low, p, ntype)
                if best and best[0] > 0:
                    gap, low, p, ntype = best
                    f = list(q[:4])
                    f[k], f[k + 2] = (q[k] - gap, q[k]) if low else (q[k + 2], q[k + 2] + gap)
                    f[1 - k], f[3 - k] = max(p[1 - k], q[1 - k]), min(p[3 - k], q[3 - k])
                    out.diff.append((net, ntype, *f))


def _inside(a, b, by=1.0):
    return a[0] >= b[0] - by and a[1] >= b[1] - by and a[2] <= b[2] + by and a[3] <= b[3] + by


def _healed(im, most=10):
    """Close cracks in the diffusion: lines of an oxide step that run across a strip of one net."""
    for a in (im, im.T):
        prev = np.maximum.accumulate(np.where(a >= 0, np.arange(a.shape[1]), -1), axis=1)
        nxt = np.minimum.accumulate(np.where(a >= 0, np.arange(a.shape[1]), 1 << 30)[:, ::-1], axis=1)[:, ::-1]
        y, x = np.nonzero((a < 0) & (prev >= 0) & (nxt < 1 << 30) & (nxt - prev <= most + 1))
        p, q = a[y, prev[y, x]], a[y, nxt[y, x]]
        a[y[p == q], x[p == q]] = p[p == q]
    return im


def _label_nets(im):
    """Connected shapes of equal net id; where two nets meet, a line of pixels is left out."""
    edge = np.zeros(im.shape, bool)
    edge[:, 1:] |= (im[:, 1:] != im[:, :-1]) & (im[:, 1:] >= 0) & (im[:, :-1] >= 0)
    edge[1:] |= (im[1:] != im[:-1]) & (im[1:] >= 0) & (im[:-1] >= 0)
    return cv2.connectedComponents(((im >= 0) & ~edge).astype(np.uint8), connectivity=4)[1]


def _axis(im, b, t):
    """0 if the ends of the channel lie above and below the box."""
    x0, y0, x1, y1 = (int(v) for v in b)
    ends = [q for q in (t.source, t.drain)]
    tall = np.isin(np.r_[im[max(y0 - 8, 0):y0, x0:x1].ravel(), im[y1:y1 + 8, x0:x1].ravel()], ends).mean() if x1 > x0 else 0
    wide = np.isin(np.r_[im[y0:y1, max(x0 - 8, 0):x0].ravel(), im[y0:y1, x1:x1 + 8].ravel()], ends).mean() if y1 > y0 else 0
    return 0 if tall >= wide else 1


def _contact(x, y, metal):
    """A contact of standard size at this place, moved to the middle of the wire that it belongs to."""
    best = None
    for q in metal:
        far = max(q[0] - x, x - q[2], 0) + max(q[1] - y, y - q[3], 0)
        if best is None or far < best[0] or far == best[0] and min(q[2] - q[0], q[3] - q[1]) < best[2]:
            best = (far, q, min(q[2] - q[0], q[3] - q[1]))
    if best is None:
        return None
    q = best[1]
    c = []
    for k, v in ((0, x), (1, y)):
        w = q[k + 2] - q[k]
        if w <= 2 * CONTACT + 1:                          # across the wire: the middle
            c.append(q[k] + (w - CONTACT) // 2)
        else:
            c.append(int(np.floor(min(max(v - CONTACT / 2, q[k]), q[k + 2] - CONTACT) + 0.5)))
    return c[0], c[1], c[0] + CONTACT, c[1] + CONTACT

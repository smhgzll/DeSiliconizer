"""Regions that hold two: a strip and the field beside it, with a line between them too faint to part them."""
from __future__ import annotations

import numpy as np

from .classes import CLASSES, ND, NF, PD, PF
from .patch import paste

HOME = {ND: PF, PD: NF}                                      # the field a strip of each kind lies in


def _faint_lines(m, marks, ridge, *, new=6.0, old=3.0, near=8, least=8):
    """Columns in which both photographs show a line over the full height of a region (``m``, its mask), if only on average."""
    c = m.sum(0)
    p, q = ((v * m).sum(0) / np.maximum(c, 1) for v in (marks, ridge))
    i = np.arange(near, len(c) - near)
    span = np.lib.stride_tricks.sliding_window_view
    top, low = span(p, 7).max(1)[i - 3], span(np.pad(p, 9, mode="edge"), 5).min(1)       # no median is below the minimum
    out = []
    for k in i[(p[i] >= top) & (c[i] >= least) & (p[i] - np.maximum(low[i], low[i + 14]) >= new)]:
        l, r = slice(max(k - 9, 0), k - 4), slice(k + 5, k + 10)
        if c[k] >= 0.8 * max(np.median(c[l]), np.median(c[r])) and p[k] - max(np.median(p[l]), np.median(p[r])) >= new \
                and q[k - 2:k + 3].max() - max(np.median(q[l]), np.median(q[r])) >= old:
            out.append(int(k))
    return out


def _beyond(T, M, t, x, y, step, *, far=60, free=3, reach=12):
    """(region left of column ``x``, region right of it) behind the metal next to region ``t``, or None."""
    met = False
    for v in range(y + step, y + step * far, step):
        if not 0 <= v < len(T):
            return None
        met |= bool(M[v, x])
        row = T[v, max(x - reach, 0):x + reach + 1]
        l, r = row[:reach + 1 - free], row[reach + free:]
        l, r = l[l > 0], r[r > 0]
        if met and len(l) and len(r):
            return int(l[-1]), int(r[0])
    return None


def split_lines(seg, metal, ridge, marks, *, area=(300, 20000), wide=40, high=12):
    """[(region, axis, position, class before the line, class behind it)] where a region holds two.

    One pixel of the line is no stronger than noise, its average over the height of the region is, in both
    photographs. And behind the metal at both of its ends the edge of a strip goes on in line with it, with
    diffusion on one side and the field it lies in on the other, the same way round at both ends.
    """
    found, lab = {}, seg.label
    for ax in (0, 1):
        T, M, A, B = (seg.tiles, metal, marks, ridge) if ax == 0 else (seg.tiles.T, metal.T, marks.T, ridge.T)
        x, y, w, h = (seg.stats[:, k] for k in ((0, 1, 2, 3) if ax == 0 else (1, 0, 3, 2)))
        n, lines = seg.stats[:, 4], {}
        for t in np.flatnonzero((n >= area[0]) & (n <= area[1]) & (w >= wide) & (h >= high)):
            q = (slice(y[t], y[t] + h[t]), slice(x[t], x[t] + w[t]))
            if t and (got := _faint_lines(T[q] == t, A[q].astype(np.float32), B[q].astype(np.float32))):
                lines[int(t)] = [int(x[t]) + i for i in got]

        def end(t, c, step, seen=()):
            """Classes on both sides of the line where it leaves the regions that hold two."""
            q = _beyond(T, M, t, c, int(y[t] + h[t] - 1 if step > 0 else y[t]), step)
            if q is None or q[0] in seen or q[0] == t:
                return None
            if q[0] != q[1]:
                return int(lab[q[0]]), int(lab[q[1]])
            return next((k for o in lines.get(q[0], ()) if abs(c - o) <= 4 and (k := end(q[0], o, step, (*seen, t)))), None)

        for t, got in lines.items():
            for c in got:
                k = end(t, c, 1)
                if k and k == end(t, c, -1) and (HOME.get(k[0]) == k[1] or HOME.get(k[1]) == k[0]):
                    found.setdefault(t, (t, ax, c, *k))
    return list(found.values())


def part_halves(seg, metal, ridge, marks, **how):
    """(new segmentation, [(box, regions, text)]) with the regions of ``split_lines`` parted in two."""
    cuts, fields = [], []
    for t, ax, c, a, b in split_lines(seg, metal, ridge, marks, **how):
        x, y, w, h = (int(v) for v in seg.stats[t, :4])
        on = seg.tiles[y:y + h, x:x + w] == t
        at = (np.arange(w)[None] + x if ax == 0 else np.arange(h)[:, None] + y) - c
        kind = a if a in HOME else b
        on = on & (at < -3 if kind == a else at > 3)
        ys, xs = np.nonzero(on)
        if not len(ys):
            continue
        box = (x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1)
        fields.append((t, HOME[kind]))
        cuts.append((kind, ((x, y), on, box), [],
                     f"a faint line parts this region, in line with the edge of a strip at both ends: {CLASSES[kind]} on one side of it"))
    turn = [(t, k) for t, k in fields if seg.label[t] != k]
    if turn:
        seg = seg.with_classes([t for t, _ in turn], [k for _, k in turn], for_good=True)
    return paste(seg, metal, cuts, rim=True)

"""Paint regions into a segmentation: what other evidence says about places where the picture failed."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .classes import ND, PD
from .tiles import find_runs


def _clear(T, on, cx, cy, t, field, *, near=4, far=12, slim=7):
    """Take away field within ``near`` px of the place, and slivers of it within ``far`` px. Returns the regions concerned."""
    m = far + 2 * slim                                       # further than is cleared, or the cut would make slivers of good field
    q = slice(max(cy - m, 0), cy + on.shape[0] + m), slice(max(cx - m, 0), cx + on.shape[1] + m)
    v = T[q]
    isle = (v == t).astype(np.uint8)
    mine = (v != t) & field[np.minimum(v, len(field) - 1)] & (v < len(field))
    ring = lambda k: cv2.dilate(isle, np.ones((2 * k + 1,) * 2, np.uint8)) > 0                 # noqa: E731
    rest = (mine & ~ring(near)).astype(np.uint8)
    thin = (rest > 0) & (cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((slim, slim), np.uint8)) == 0)
    gone = mine & ring(near) | thin & ring(far)
    names = {int(k) for k in np.unique(v[gone])}
    v[gone] = 0
    return names


def paste(seg, metal, found, *, conf=0.8, rim=False):
    """(new segmentation, [(box, tiles, text)]) with the places in ``found``: (class, (corner, mask, box), tiles, text).

    ``tiles`` are regions of that class which the place completes; several become one. Without any a new region is
    made, at the end of the list, so the numbers of all others stay. ``rim`` also clears the crumbs of field that are
    left between the place and its outline: they belong to neither side.
    """
    if not found:
        return seg, []
    T, n = seg.tiles.copy(), len(seg.stats)
    field = np.r_[False, ~np.isin(seg.label[1:], (PD, ND))]
    stats, post, out, into, touched = [*seg.stats.copy()], [*seg.post], [], {}, set()

    def now(t):
        while t in into:
            t = into[t]
        return t

    for c, ((cx, cy), on, box), near, text in found:
        w = T[cy:cy + on.shape[0], cx:cx + on.shape[1]]
        near = sorted({now(t) for t in near}, key=lambda t: -stats[t][4])
        touched |= {int(t) for t in np.unique(w[on]) if t}
        if near:
            t = near[0]
        else:
            t = len(stats)
            stats.append(np.array([box[0], box[1], box[2] - box[0], box[3] - box[1], 0], seg.stats.dtype))
            p = np.full(4, (1 - conf) / 3, seg.post.dtype)
            p[c] = conf
            post.append(p)
        w[on] = t
        if rim:
            touched |= _clear(T, on, cx, cy, t, field)
        x0, y0, x1, y1 = box
        for q in near[1:]:                                   # one strip in the copies: the parts become one here
            x, y, ww, h, _ = (int(v) for v in stats[q])
            v = T[y:y + h, x:x + ww]
            v[v == q] = t
            into[q] = t
            x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x + ww), max(y1, y + h)
            touched.add(q)
        x, y, ww, h, _ = (int(v) for v in stats[t])
        x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x + ww), max(y1, y + h)
        stats[t] = np.array([x0, y0, x1 - x0, y1 - y0, 0], seg.stats.dtype)
        touched.add(t)
        out.append((tuple(box), t, text))
    for t in touched:                                        # what has lost or gained pixels
        x, y, ww, h, _ = (int(v) for v in stats[t])
        ys, xs = np.nonzero(T[y:y + h, x:x + ww] == t)
        stats[t] = np.array([xs.min() + x, ys.min() + y, np.ptp(xs) + 1, np.ptp(ys) + 1, len(xs)] if len(xs) else [x, y, ww, h, 0], seg.stats.dtype)
    more = len(stats) - n
    doubt = np.r_[seg.doubt, np.zeros(more, seg.doubt.dtype)] if seg.doubt.dtype == bool and len(seg.doubt) == n else seg.doubt
    return (replace(seg, tiles=T, stats=np.vstack(stats), post=np.vstack(post), runs=find_runs(T, metal), doubt=doubt),
            [(b, np.array([now(t)]), text) for b, t, text in out])

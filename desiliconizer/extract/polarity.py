"""Settle blocks whose polarity the colours leave open.

Such a block has two readings: as labelled, or with p and n, and strip and gap, all
exchanged (``DUAL``). Colours and neighbours weigh about the same for both. What the
metal does there tells more, by two measures that must agree:

* transistors: plates lie between two diffusions of one kind. Not enough alone, since a
  wire across open field looks like a gate once field is read as diffusion;
* wire ends: metal is not drawn to stop at nothing, so an end is a gate or a contact.

The result is an inference and is reported as one. docs/BENCHMARKS.md has its error rate.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..segmentation.metalgate import ND, NF, PD, PF, Segmentation, doubtful_blocks
from ..segmentation.repair import _tips

DUAL = np.zeros(4, int)
DUAL[[NF, PF, PD, ND]] = ND, PD, PF, NF


def _exchange(seg: Segmentation, tiles) -> Segmentation:
    post = seg.post.copy()
    post[np.ix_(tiles, DUAL)] = seg.post[tiles]
    return replace(seg, post=post, problem=seg.problem and seg.problem.given(tiles, DUAL[seg.label[tiles]]))


def _block_tiles(seg, box):
    t = np.flatnonzero(seg.doubt)
    q = seg.stats[t, :4]
    return t[(q[:, 0] >= box[0]) & (q[:, 1] >= box[1]) & (q[:, 0] + q[:, 2] <= box[2]) & (q[:, 1] + q[:, 3] <= box[3])]


def _gates(raw, n):
    """Number of gates at every tile."""
    c = np.zeros(n, int)
    for s in raw.sites:
        if s.kind == "gate":
            c[s.a] += 1
            c[s.b] += s.b != s.a
    return c


def wire_ends(metal, *, widest=60):
    """Points (x, y) just inside every free end of a wire or plate, in all four directions."""
    out = []
    for k in range(4):
        m = np.ascontiguousarray(np.rot90(metal, k))
        for x, y0, y1 in _tips(m, wmax=widest):
            x, y, (h, w) = int(x) - 4, int(y0 + y1) // 2, m.shape
            for _ in range(k):                               # back by one quarter turn at a time
                x, y, h, w = h - 1 - y, x, w, h
            out.append((x, y))
    return np.array(out, int).reshape(-1, 2)


def _used(raw, ends, *, near=14):
    """Which ends lie on a gate or on a contact?"""
    q = [s for s in raw.sites if s.kind in ("gate", "end", "cover") or s.kind == "cross" and s.tip]
    b, m = np.array([s.box for s in q]).reshape(-1, 4), np.array([s.metal for s in q], int)
    own = raw.metal_lbl[ends[:, 1], ends[:, 0]]
    return np.array([bool(((b[:, 0] - near <= x) & (x <= b[:, 2] + near) & (b[:, 1] - near <= y) & (y <= b[:, 3] + near) & (m == o)).any())
                     for (x, y), o in zip(ends, own)], bool)


def measure(seg, raw, ends, box, tiles, *, rim=30):
    """(transistors on the tiles, ends inside the box, how many of them do something)"""
    g = _gates(raw, len(seg.stats))[tiles].sum() / 2           # a gate lies between two tiles
    on = ((ends >= np.array(box[:2]) - rim) & (ends <= np.array(box[2:]) + rim)).all(1) if len(ends) else np.zeros(0, bool)
    return int(g), int(on.sum()), int(_used(raw, ends[on]).sum()) if on.any() else 0


def decide(a, b, *, least=12, ratio=5.0, least_ends=5, gain=0.2):
    """Which of two readings do both measures prefer? 0, 1 or None."""
    k = int(b[0] > a[0])
    win, lose = (b, a) if k else (a, b)
    if win[0] < least or win[0] < ratio * max(lose[0], 1) or win[1] < least_ends or win[2] - lose[2] < gain * win[1]:
        return None
    return k


def settle(seg: Segmentation, extract, metal):
    """Returns (segmentation, extraction, decisions); ``extract`` maps a segmentation to sites.

    A decision is (box, tiles, exchanged, text). Blocks without a clear answer stay doubtful.
    """
    raw = extract(seg)
    blocks = [(b, _block_tiles(seg, b)) for b, _ in doubtful_blocks(seg)]
    if not blocks:
        return seg, raw, []
    other, ends = extract(_exchange(seg, np.concatenate([t for _, t in blocks]))), wire_ends(metal)
    doubt, out = seg.doubt.copy(), []
    for box, t in blocks:
        m = measure(seg, raw, ends, box, t), measure(seg, other, ends, box, t)
        k = decide(*m)
        if k is None:
            continue
        doubt[t] = False
        out.append((box, t, bool(k), f"p or n settled by what the metal does: {m[k][0]} transistors and {m[k][2]} of {m[k][1]} wire ends in use; "
                                     f"the other way {m[1 - k][0]} and {m[1 - k][2]}"))
    turned = [t for _, t, x, _ in out if x]
    seg = replace(seg, doubt=doubt)
    if turned:
        seg = _exchange(seg, np.concatenate(turned))
        raw = extract(seg)
    return seg, raw, out

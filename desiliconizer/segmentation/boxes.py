"""Diffusion round a contact whose outline is too faint to part it from the field.

Metal is let through to diffusion only. If just field was read beside the contact of a signal wire, the outline was
missed. Between the wires around it a much fainter line is enough to close it, as long as it closes.
"""
from __future__ import annotations

import cv2
import numpy as np

from .classes import ND, NF, PD, PF
from .contacts import beside, wire_tips
from .patch import paste

LEVELS = ((9.0, 5.0), (7.0, 4.0), (6.0, 3.0))                # (first photo, clean photo): what counts as a line, plain ones first


def enclosed(metal, ridge, marks, x, y, *, reach=70, levels=LEVELS, area=(120, 4000), grow=3, near=16, least=20):
    """(corner, mask, level) of the surface that lines and other wires close round the contact at (x, y), or None.

    At a low limit the lines are wide and leave a narrow surface; ``grow`` px of them are given back. Every piece of
    surface within ``near`` px of the contact has to be closed.
    """
    h, w = metal.shape
    x0, y0 = max(x - reach, 0), max(y - reach, 0)
    q = slice(y0, min(y + reach + 1, h)), slice(x0, min(x + reach + 1, w))
    M = metal[q] > 0
    if not M[y - y0, x - x0]:
        return None
    soft = cv2.GaussianBlur(marks[q].astype(np.float32), (0, 0), 1)
    yy, xx = np.ogrid[:M.shape[0], :M.shape[1]]
    here = np.maximum(abs(yy - (y - y0)), abs(xx - (x - x0))) <= near
    for k, (r, m) in enumerate(levels):
        free = ((ridge[q] < r) & (soft < m) & ~M).astype(np.uint8)
        _, part, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
        mine = np.unique(part[here & (part > 0)])
        mine = mine[st[mine, 4] >= least]
        if not len(mine):
            continue
        b = st[mine]
        if b[:, 0].min() == 0 or b[:, 1].min() == 0 or (b[:, 0] + b[:, 2]).max() == M.shape[1] or (b[:, 1] + b[:, 3]).max() == M.shape[0]:
            continue                                         # still open
        on = cv2.dilate(np.isin(part, mine).astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8)) > 0
        on &= ~M & ((part == 0) | np.isin(part, mine))
        if area[0] <= on.sum() <= area[1]:
            return (x0, y0), on, k
    return None


def looks_p(lab, metal, tiles, label, corner, on, *, reach=150, shade=16, least=150, sure=0.85):
    """Is all of a surface p-type (True), all of it n-type (False), or neither for certain (None)?

    Its colour is compared with regions around it whose class is known. Beside metal every colour is another
    than on open ground, so only what lies within ``shade`` px of metal counts, there and here.
    """
    (cx, cy), (h, w) = corner, on.shape
    y0, x0 = max(cy - reach, 0), max(cx - reach, 0)
    q = np.s_[y0:cy + h + reach, x0:cx + w + reach]
    close = cv2.distanceTransform((metal[q] == 0).astype(np.uint8), cv2.DIST_L2, 3)
    close = (close > 3) & (close <= shade)
    kind, colour = label[tiles[q]], lab[q][..., 1:].astype(np.float32)
    known = close & (tiles[q] > 0)
    here = np.zeros_like(known)
    here[cy - y0:cy - y0 + h, cx - x0:cx - x0 + w] = cv2.erode(on.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    known &= ~here
    n, p = colour[known & np.isin(kind, (NF, ND))], colour[known & np.isin(kind, (PF, PD))]
    v = colour[here & close]
    if min(len(n), len(p)) < least or len(v) < least // 2:
        return None
    var = (n.var(0) + p.var(0)) / 2 + 1.5 ** 2
    far = [((v - np.median(k, 0)) ** 2 / var).sum(1) for k in (n, p)]
    share = float((far[1] < far[0]).mean())
    return True if share >= sure else False if share <= 1 - sure else None


def in_field(seg, metal, ridge, marks, supplies=(), *, lab=None, strength=12.0, off=14, clear=18, bar=90, small=12000, cost=25.0,
             thin=17, largest=2000):
    """What to correct at contacts of signal wires that have only field beside them.

    Returns (cuts, turns). ``cuts`` are surfaces to cut out of a large region, for ``patch.paste``; ``turns`` are
    (x, y, class, text) for small regions read as field that are diffusion of the same colour. Only the ends of wires
    count, where nothing else looks like a contact, and lone bars: metal that touches nothing would have no purpose.
    """
    c, T, label = seg.contacts.rows, seg.tiles, seg.label
    n, ml, ms, _ = cv2.connectedComponentsWithStats((metal > 0).astype(np.uint8), connectivity=4)
    found = wire_tips(metal)
    widths = [b - a for _, _, a, b, _ in found]
    tips = np.array([((a + b) // 2, v - s * 10) if ax == 0 else (v - s * 10, (a + b) // 2) for ax, s, a, b, v in found], int).reshape(-1, 2)
    diff = np.r_[False, np.isin(label[1:], (PD, ND))]
    # An end without a contact seen there: both photos have to show some mark inside, and the box has to be small.
    ends = [(x, y, 0, 0) for (x, y), wide in zip(tips.tolist(), widths) if wide <= thin and not (len(c) and np.abs(c[:, :2] - (x, y)).max(1).min() <= 20)
            and min(p[max(y - 5, 0):y + 6, max(x - 3, 0):x + 4].max() for p in (marks, ridge)) >= strength]
    c = np.vstack([c[:, :4], np.array(ends, c.dtype).reshape(-1, 4)])
    cuts, turns, taken = [], [], np.zeros(T.shape, bool)
    for (x, y, _, z), q in zip(c, beside(c, metal, T)):
        x, y = int(x), int(y)
        m = int(ml[y, x])
        if not q:                                            # lines all around: what lies behind them?
            t = T[max(y - 30, 0):y + 31, max(x - 30, 0):x + 31]
            t = t[t > 0]
            kind = {int(np.bincount(label[t]).argmax())} if len(t) else set()
        else:
            kind = {int(label[t]) for t in q}
        if len(kind) != 1 or max(kind) > PF or 0 < z < strength or not m or m in supplies:
            continue
        w = (slice(max(y - clear, 0), y + clear + 1), slice(max(x - clear, 0), x + clear + 1))
        if max(ms[m, 2:4]) <= bar:
            a, b, ww, h, _ = (int(v) for v in ms[m])
            w = (slice(max(b - clear, 0), b + h + clear), slice(max(a - clear, 0), a + ww + clear))
        elif not len(tips) or np.abs(tips - (x, y)).max(1).min() > off:
            continue
        if diff[T[w]].any():
            continue
        field = kind.pop()
        i = [t for t in q if t < len(seg.problem.grp)]
        g = {int(seg.problem.grp[t]) for t in i}
        if z and len(g) == 1 and len(i) == len(q) > 0 and max(ms[m, 2:4]) > bar:
            g, table = g.pop(), np.arange(4)
            table[field] = {NF: ND, PF: PD}[field]
            px = seg.stats[:len(seg.problem.grp)][seg.problem.grp == g][:, 4].sum()
            if px <= small and (more := float(seg.problem.other(g, table)[1])) <= cost:
                turns.append((x, y, int(table[field]), [int(t) for t in q], f"a signal wire has a contact here, so this is diffusion; the colours are {more:.0f} against it"))
                continue
        e = enclosed(metal, ridge, marks, x, y)
        if e is None or not z and e[1].sum() > largest:
            continue
        (cx, cy), on, _ = e
        near = T[cy:cy + on.shape[0], cx:cx + on.shape[1]]
        on = on & (cv2.dilate(diff[near].astype(np.uint8), np.ones((13, 13), np.uint8)) == 0)       # keep off what was read well
        ys, xs = np.nonzero(on)
        if on.sum() < 100 or taken[cy + ys, cx + xs].mean() > 0.3:
            continue
        taken[cy + ys, cx + xs] = True
        # A signal wire has no contact in p field. If the box looks like p all the same, it is p+. A lone bar may
        # only touch it, and belong to a strip beside it.
        p_type = lab is not None and max(ms[m, 2:4]) > bar and looks_p(lab, metal, T, label, (cx, cy), on)
        cuts.append((PD if p_type or field == NF else ND, ((cx, cy), on, (cx + int(xs.min()), cy + int(ys.min()), cx + int(xs.max()) + 1, cy + int(ys.max()) + 1)), [],
                     "a wire has a contact here, and faint lines close a box round it: diffusion that had been read as field"))
    return cuts, turns


def below_contacts(seg, metal, ridge, marks, supplies=(), **how):
    """(new segmentation, [(box, tiles, text)]) with what ``in_field`` finds."""
    if seg.contacts is None or seg.problem is None:
        return seg, []
    cuts, turns = in_field(seg, metal, ridge, marks, supplies, **how)
    out = []
    for x, y, c, tiles, text in turns:
        q = np.flatnonzero(np.isin(seg.problem.grp, seg.problem.grp[tiles]))
        seg = seg.with_classes(q, [c] * len(q), for_good=True)
        out.append(((x - 20, y - 20, x + 20, y + 20), q, text))
    seg, new = paste(seg, metal, cuts, rim=True)
    return seg, out + new

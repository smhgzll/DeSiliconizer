"""Bridge scratched-off metal by following the footprint it left in the oxide.

Removed metal leaves both of its edge outlines behind.  From every broken end we
walk forward while both outlines persist; reaching metal again gives a repair.
A second photo of the same layout helps too: a break it does not show is no break (``bridge_seen``).
Repairs are inferences: each is returned with its score and never silently merged.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Repair:
    box: tuple          # x0, y0, x1, y1
    axis: int           # 1: horizontal wire, 0: vertical wire
    score: float        # share of the gap where both edge outlines are visible
    length: int



SPECK_PX = 16


def _tips(metal, back=9, wmin=8, wmax=36):
    """Ends of wires pointing towards +x, as (x, y0, y1) with the width taken behind the end."""
    edge = metal.copy()
    edge[:, :-1] &= 1 - metal[:, 1:]
    n, _, st, _ = cv2.connectedComponentsWithStats(edge, connectivity=8)
    x, y, w, h = st[1:, 0], st[1:, 1], st[1:, 2], st[1:, 3]
    ok = (h >= wmin * 0.6) & (h <= wmax) & (w <= 26)
    H, W = metal.shape
    out = []
    for x, y, w, h in zip(x[ok], y[ok], w[ok], h[ok]):
        xb, yc = x - back, y + h // 2
        if xb < 0 or x + w + 4 >= W:
            continue
        col = metal[max(yc - 40, 0):yc + 41, xb]
        c = min(yc, 40)
        if not col[c]:
            continue
        up = c - np.argmax(col[c::-1] == 0) + 1 if (col[c::-1] == 0).any() else 0
        dn = c + np.argmax(col[c:] == 0) - 1 if (col[c:] == 0).any() else len(col) - 1
        y0, y1 = max(yc - 40, 0) + up, max(yc - 40, 0) + dn
        if wmin <= y1 - y0 + 1 <= wmax and h >= 0.6 * (y1 - y0 + 1):
            out.append((x + w - 1, y0, y1))
    return out


def free_ends(metal, *, narrow=8, wide=36, free=12, ahead=45):
    """(axis, side, tip, from, to) of the ends of bars of metal: nothing but silicon on both sides of the last ``free`` px and before the tip.

    ``axis`` 0 means that the bar runs along x, ``side`` +1 that it ends towards larger coordinates; ``from`` and ``to`` are
    its edges across. An end that faces another one as wide, at most ``ahead`` px away, is left out: dirt has parted a wire there.
    """
    out = []
    for axis in (0, 1):
        for side in (1, -1):
            m = metal if axis == 0 else metal.T
            m = np.ascontiguousarray(m if side > 0 else m[:, ::-1])
            for x, y0, y1 in _tips(m, wmin=narrow, wmax=wide):
                if m[max(y0 - 9, 0):max(y0 - 3, 1), x - free:x + 1].any() or m[y1 + 4:y1 + 10, x - free:x + 1].any() \
                        or m[max(y0 - 3, 0):y1 + 4, x + 2:x + 10].any():
                    continue
                c, w = (y0 + y1) // 2, y1 - y0 + 1
                on = np.flatnonzero(m[c, x + 2:x + ahead])
                if len(on):
                    col = m[:, min(x + 5 + on[0], m.shape[1] - 1)]
                    off = np.flatnonzero(col[max(c - 40, 0):c + 41] == 0) - min(c, 40)
                    if col[c] and off[off > 0].min(initial=41) - off[off < 0].max(initial=-41) - 1 < w + 10:
                        continue
                out.append((axis, side, int(x if side > 0 else m.shape[1] - 1 - x), int(y0), int(y1) + 1))
    return out


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _straps(metal, long_px=(26, 75), short_px=(8, 26)):
    """Mask of isolated short bars. They are complete shapes, never the stump of a broken wire."""
    n, lb, st, _ = cv2.connectedComponentsWithStats(metal, connectivity=4)
    lng, sht = np.maximum(st[:, 2], st[:, 3]), np.minimum(st[:, 2], st[:, 3])
    ok = ((lng >= long_px[0]) & (lng <= long_px[1]) & (sht >= short_px[0]) & (sht <= short_px[1])
          & (st[:, 4] > 0.7 * st[:, 2] * st[:, 3]))
    ok[0] = False
    return ok[lb]


def _bridge(metal, ridge, light, tips, max_gap, thr, min_score, strap, clean_l=177):
    H, W = metal.shape
    out = []
    for x, y0, y1 in tips:
        if strap[(y0 + y1) // 2, x - 4]:
            continue
        xe = min(x + max_gap, W - 1)
        yc = (y0 + y1) // 2
        ctr = metal[yc - 2:yc + 3, x + 2:xe].min(0) if yc >= 2 else np.zeros(0)
        hit = np.flatnonzero(ctr)
        if not len(hit):
            continue
        g = int(hit[0]) + 2
        if strap[yc, min(x + g + 4, W - 1)]:
            continue
        if g <= SPECK_PX:                                     # closer than wires are ever drawn: a speck of dirt
            stump = metal[max(y0 - 12, 0):y1 + 13, min(x + g + 3, W - 1)].sum()
            if abs(int(stump) - (y1 - y0 + 1)) <= 6:
                out.append(((x + 1, y0, x + g, y1 + 1), 0.9, g))
                continue
        a = ridge[max(y0 - 5, 0):y0 + 4, x + 1:x + g].max(0) > thr
        b = ridge[y1 - 3:y1 + 6, x + 1:x + g].max(0) > thr
        if not a.size:
            continue
        s = float((a & b).mean())
        core = light[y0 + 3:y1 - 2, x + 3:x + g - 2]
        # A clean, bright gap is intact oxide between two separate shapes, not damage.
        if g >= 12 and core.size:
            med = np.median(core)
            if (g < 60 and med > clean_l) or (med > 182 and core.std() < 20):
                continue
        # A broken wire continues as a stump of the same width. A wire end facing the long
        # side of another wire is ordinary layout, unless the damage is large enough to see.
        if g >= 18:
            far = metal[max(y0 - 12, 0):y1 + 13, min(x + g + 6, W - 1)]
            side = far.sum() > (y1 - y0 + 1) + 8 or far[:6].all() or far[-6:].all()
            if side and (g < 60 or s < 0.95):
                continue
        if s >= min_score:
            out.append(((x + 1, y0, x + g, y1 + 1), s, g))
    return out


def bridge_seen(metal, other, light, *, max_gap=90, least=0.97, clean=5.0, reach=4):
    """Repairs of breaks between two facing wire ends where the metal of another photo runs on.

    ``light`` is the lightness of the photo ``metal`` comes from. An even surface in the gap is
    bare oxide: there the two dies differ, as in a ROM, and nothing is bridged.
    """
    out = []
    for axis in (1, 0):
        m, o, l = (np.ascontiguousarray(v if axis else v.T) for v in (metal, other, light))
        for x, y0, y1 in _tips(m, wmax=60):
            yc = (y0 + y1) // 2
            hit = np.flatnonzero(m[yc - 2:yc + 3, x + 2:x + max_gap].min(0)) if yc >= 2 else ()
            if not len(hit):
                continue
            g = int(hit[0]) + 2
            q = max((y1 - y0) // 4, 1)                        # the middle of the wire; its edges differ by a pixel or two
            seen = o[yc - q:yc + q + 1, x + 1:x + g]
            core = l[y0 + 3:y1 - 2, x + 1:x + g].astype(float)
            stump = m[max(y0 - 12, 0):y1 + 13, min(x + g + reach, m.shape[1] - 1)].sum()
            if not seen.size or not core.size or seen.mean() < least or core.std() < clean or stump > (y1 - y0 + 1) + 6:
                continue
            a, b, c, d = x + 1, y0, x + g, y1 + 1
            out.append(Repair(tuple(int(v) for v in ((a, b, c, d) if axis else (b, a, d, c))), axis, round(float(seen.mean()), 3), g))
    return out


def drawn_gap(metal, *, lo=8, hi=60, most=0.25, few=2000):
    """The least gap between two wires that this chip was drawn with, or None if its photo does not show one clearly.

    Between parallel wires the same gap is found again and again. Below it only cracks and notches are left,
    fewer the wider they are, down to a clear minimum right before the drawn gaps set in.
    """
    n = np.zeros(hi + 1)
    for m in (metal, metal.T):
        d = np.diff(np.pad((np.ascontiguousarray(m[::2]) == 0).astype(np.int8), ((0, 0), (1, 1))), axis=1)
        w = np.nonzero(d < 0)[1] - np.nonzero(d > 0)[1]
        n += np.bincount(w[w <= hi], minlength=hi + 1)
    n = np.convolve(n, np.ones(3) / 3, "same")
    top = lo + int(n[lo:hi - 1].argmax())
    if n[top] < few:                                         # too few wires to tell
        return None
    k = lo + int(n[lo:top + 1].argmin())
    return k if k > lo and n[k] <= most * n[top] else None


def end_to_end(metal, most, *, least=8, step=3, slack=8):
    """Breaks no wider than ``most`` px where a wire ends and another as wide as it begins right behind, in line.

    The dark rim of a contact window cuts wires like that. Two wires side by side are no such place, however close
    they come: there the metal goes on much further along the gap than the gap is narrow.
    """
    out = []
    for axis in (1, 0):                                      # 1: the wire runs along y
        M = np.ascontiguousarray((metal if axis == 1 else metal.T) > 0)
        h, w = M.shape
        f = np.zeros((w, h + 2), np.int8)
        f[:, 1:-1] = ~M.T
        d = np.diff(f, axis=1)
        x, a = np.nonzero(d > 0)
        b = np.nonzero(d < 0)[1]
        k = (b - a <= most) & (a > 0) & (b < h)
        G = np.zeros((h + 1, w), np.int8)
        np.add.at(G, (a[k], x[k]), 1)
        np.add.at(G, (b[k], x[k]), -1)
        G = np.cumsum(G, 0)[:-1].astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(G, connectivity=8)
        for i in np.flatnonzero((st[:, 2] >= least) & (st[:, 2] <= 60) & (st[:, 3] <= most + slack))[0:]:
            if i == 0:
                continue
            x0, y0, ww, hh = (int(v) for v in st[i, :4])
            c, wide = x0 + ww // 2, []
            for y in (y0 - step, y0 + hh + step - 1):
                if not 0 <= y < h or not M[y, c]:
                    break
                row = M[y, max(c - 90, 0):c + 91]
                o = np.flatnonzero(~row)
                m = min(c, 90)
                lo, hi = o[o < m].max(initial=-1), o[o > m].min(initial=len(row))
                wide.append(hi - lo - 1)
            if len(wide) == 2 and max(wide) <= 1.4 * ww + slack:
                box = (x0, y0, x0 + ww, y0 + hh) if axis == 1 else (y0, x0, y0 + hh, x0 + ww)
                out.append(Repair(box, axis, 1.0, hh))
    return out


def stepped(metal, like, most, *, widest=28, slack=4, more=4, deep=1.2):
    """Gaps between the ends of two wires in line that are only a dark line across one wire.

    A wire looks dark where it climbs a step of the oxide. Along the middle of the wire that line is narrow, at most
    ``most`` px, which is less than any two wires are apart; the mask is wider there, because the corners are dark too.
    ``like`` is above 0 where a pixel looks like metal (colours.learned_metal). Up to ``more`` px are added if the line is
    not as dark as the edges of two wires: at most ``deep`` times as far below 0 as metal is above it.
    """
    out, level = [], float(np.median(like[::3, ::3][metal[::3, ::3] > 0])) if metal.any() else 0.0
    for q in end_to_end(metal, widest, slack=slack):
        x0, y0, x1, y1 = q.box
        v = like if q.axis == 0 else like.T
        a, b, lo, hi = (x0, x1, y0, y1) if q.axis == 0 else (y0, y1, x0, x1)
        c, w = (lo + hi) // 2, max(2, (hi - lo) // 4)
        v = np.median(v[max(c - w, 0):c + w + 1, max(a - 8, 0):b + 8], 0)
        if (v < 0).sum() <= most + (more if v.min() >= -deep * level else 0):
            out.append(q)
    return out


def one_wire(metal, like, most, *, small=150, reach=24, place=48, lines=5, slack=2):
    """Pieces of metal with less than a drawn gap between them in the photo: [(Repair, (rows, columns))].

    Where metal climbs a step of the oxide it shows a dark line, and the mask is cut there, wider than the line is. Between
    two pieces the photo is followed on the shortest lines from one to the other. If it is darker than metal (``like``
    below 0, see colours.learned_metal) for at most ``most`` px on the best ``lines`` of them, no two wires were drawn like
    that. This also finds a wire that meets the side of another one, which ``stepped`` does not look for.
    """
    n, lbl, st, _ = cv2.connectedComponentsWithStats((metal > 0).astype(np.uint8), connectivity=4)
    d, src = cv2.distanceTransformWithLabels((lbl == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    y, x = np.nonzero(lbl)
    if n < 3:
        return []
    at = np.zeros((src.max() + 1, 2), np.int32)
    at[src[y, x]] = np.c_[y, x]
    own, near = lbl[at[src][..., 0], at[src][..., 1]], []
    for dy, dx in ((0, 1), (1, 0)):
        p, q = (slice(0, lbl.shape[0] - dy), slice(0, lbl.shape[1] - dx)), (slice(dy, None), slice(dx, None))
        k = (own[p] != own[q]) & (d[p] <= reach / 2 + 2)
        a, b, turn = at[src[p][k]], at[src[q][k]], own[p][k] > own[q][k]
        near.append(np.where(turn[:, None], np.c_[b, a], np.c_[a, b]))
    near = np.unique(np.concatenate(near), axis=0)
    far = np.hypot(near[:, 0] - near[:, 2], near[:, 1] - near[:, 3])
    a, b = lbl[near[:, 0], near[:, 1]], lbl[near[:, 2], near[:, 3]]
    k = (far > 0) & (far <= reach) & (st[a, 4] >= small) & (st[b, 4] >= small)
    near, far, a, b = near[k], far[k], a[k], b[k]
    if not len(near):
        return []
    t, like = np.arange(-4, reach + 4.5, 0.5), like.astype(np.float32)
    way = (near[:, 2:] - near[:, :2]) / far[:, None]
    r, c = ((near[:, i, None] + way[:, i, None] * t).astype(np.float32) for i in (0, 1))
    v = np.concatenate([cv2.remap(like, c[i:i + 30000], r[i:i + 30000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        for i in range(0, len(r), 30000)])
    dark = ((v < 0) & (t <= far[:, None] + 4)).sum(1) / 2
    cell = np.c_[a, b, (near[:, 0] + near[:, 2]) // (2 * place), (near[:, 1] + near[:, 3]) // (2 * place)]
    _, of = np.unique(cell, axis=0, return_inverse=True)
    order = np.lexsort((dark, of.ravel()))
    out = []
    for q in np.split(order, np.flatnonzero(np.diff(of.ravel()[order])) + 1):
        if len(q) < lines or np.median(dark[q[:lines]]) > most:
            continue
        q = q[dark[q] <= most + slack]
        x0, y0 = near[q][:, [1, 3]].min(), near[q][:, [0, 2]].min()
        x1, y1 = near[q][:, [1, 3]].max(), near[q][:, [0, 2]].max()
        line = np.zeros((y1 - y0 + 5, x1 - x0 + 5), np.uint8)
        for u0, v0, u1, v1 in near[q].tolist():
            cv2.line(line, (v0 - int(x0) + 2, u0 - int(y0) + 2), (v1 - int(x0) + 2, u1 - int(y0) + 2), 1, 3)
        r, c = np.nonzero(line)
        r, c = r + y0 - 2, c + x0 - 2
        ok = (r >= 0) & (c >= 0) & (r < lbl.shape[0]) & (c < lbl.shape[1])
        r, c = r[ok], c[ok]
        ok = lbl[r, c] == 0
        i = q[0]
        out.append((Repair((int(x0), int(y0), int(x1) + 1, int(y1) + 1), int(abs(way[i, 0]) > abs(way[i, 1])), 0.8, int(round(far[i]))),
                    (r[ok], c[ok])))
    return out


def outlined_gaps(metal, light, most=70, *, dark=7.0, reach=4, least=0.7, both=0.85):
    """Breaks where dirt hides a wire: it goes on right behind in line, and both of its edge lines run on through the gap.

    ``light``: lightness, 0 to 100. An edge line is ``dark`` levels darker than the silicon beside the wire. It has to show
    on ``least`` of the gap on either side and on ``both`` of it on average.
    """
    out = []
    for r in end_to_end(metal, most):
        x0, y0, x1, y1 = r.box if r.axis == 1 else (r.box[1], r.box[0], r.box[3], r.box[2])
        q = light if r.axis == 1 else light.T
        seen = []
        for x, away in ((x0, -1), (x1, 1)):
            line = q[y0:y1, max(x - reach, 0):x + reach + 1].min(1)
            beside = q[y0:y1, max(x + away * 14, 0) if away < 0 else x + 8:max(x - 7, 1) if away < 0 else x + 15]
            seen.append(float((line < np.median(beside, 1) - dark).mean()) if beside.shape[1] else 0.0)
        if min(seen) >= least and sum(seen) / 2 >= both:
            out.append(Repair(r.box, r.axis, sum(seen) / 2, r.length))
    return out


def dark_gaps(metal, light, *, silicon=None, most=34, near=22, small=150, darker=25.0, back=(5, 14), end=36, slim=30, wide=9):
    """[(Repair, (rows, columns))]: gaps between two pieces of metal that look much ``darker`` than silicon all the way across.

    Between two wires bare silicon is seen. Where there is only dark dirt or a crack and one of the pieces ends there
    (it is at most ``end`` px wide along the gap), the wire goes on below. Dirt between two wires side by side joins nothing.
    ``silicon`` is the lightness of the darkest kind of bare silicon; that of most of it is used if none is given.
    Over more than ``near`` px both pieces have to end there and lead towards each other, at most ``slim`` px wide.
    """
    n, lbl, st, _ = cv2.connectedComponentsWithStats((metal > 0).astype(np.uint8), connectivity=4)
    light = cv2.medianBlur(light, 3)
    d, src = cv2.distanceTransformWithLabels((lbl == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    if n < 3 or not (d > 9).any():
        return []
    silicon = float(np.median(light[d > 9])) if silicon is None else silicon
    y, x = np.nonzero(lbl)
    at = np.zeros((src.max() + 1, 2), np.int32)
    at[src[y, x]] = np.c_[y, x]
    own = lbl[at[src][..., 0], at[src][..., 1]]
    h, w = lbl.shape
    pairs = {}
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p, q = (slice(0, h - dy), slice(max(0, -dx), w - max(dx, 0))), (slice(dy, h), slice(max(0, dx), w - max(-dx, 0)))
        k = (own[p] != own[q]) & (d[p] <= most)
        a, b = at[src[p][k]], at[src[q][k]]
        g = np.hypot(*(a - b).T)
        for u, v, c in zip(a[g <= most].tolist(), b[g <= most].tolist(), g[g <= most].tolist()):
            m = lbl[u[0], u[1]], lbl[v[0], v[1]]
            if min(st[m[0], 4], st[m[1], 4]) >= small:
                pairs.setdefault((min(m), max(m)), set()).add((c, *u, *v) if m[0] < m[1] else (c, *v, *u))

    def across(m, p, to, back):
        """Width of piece ``m`` along the gap, ``back`` px behind its point ``p``; ``to`` leads over the gap."""
        q, e = p - to * back, 0
        for s in (1, -1):
            for i in range(end + 1):
                r, c = np.round(q + s * i * np.array([-to[1], to[0]])).astype(int)
                if not (0 <= r < h and 0 <= c < w) or lbl[r, c] != m:
                    break
                e += 1
        return e
    out = []
    for (m, o), found in sorted(pairs.items()):
        best = None
        for g, y0, x0, y1, x1 in sorted(found):
            k = int(g) + 2
            r, c = np.linspace(y0, y1, k).round().astype(int), np.linspace(x0, x1, k).round().astype(int)
            v = light[r, c][lbl[r, c] == 0]
            v = float(v[len(v) // 4:max(len(v) - len(v) // 4, len(v) // 4 + 1)].max()) if len(v) else 255.0
            if best is None or v < best[0]:
                best = v, y0, x0, y1, x1
        v, *b = best
        p, q = np.array(b[:2], float), np.array(b[2:], float)
        to = (q - p) / max(np.hypot(*(q - p)), 1e-6)
        if v > silicon - darker or min(across(m, p, to, back[0]), across(o, q, -to, back[0])) > end:
            continue
        if np.hypot(*(q - p)) > near and not all(0 < across(*z, k) <= slim for z in ((m, p, to), (o, q, -to)) for k in back):
            continue
        y0, x0, y1, x1 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
        Y, X = max(y0 - wide, 0), max(x0 - wide, 0)
        line = np.zeros((y1 + wide + 1 - Y, x1 + wide + 1 - X), np.uint8)
        cv2.line(line, (b[1] - X, b[0] - Y), (b[3] - X, b[2] - Y), 1, wide)
        r, c = np.nonzero(line)
        ok = (r + Y < h) & (c + X < w)
        r, c = r[ok] + Y, c[ok] + X
        ok = lbl[r, c] == 0
        out.append((Repair((x0, y0, x1 + 1, y1 + 1), int(y1 - y0 > x1 - x0), 0.6, int(np.hypot(*(q - p)))), (r[ok], c[ok])))
    return out


def cracks(metal, *, closest=8, smallest=60):
    """Cracks between pieces of metal that are closer to each other than any two are drawn.

    In the clean photo of the UM66T separate pieces are 15 px or more apart. The four pairs closer than
    that are one piece each, with dirt or the edge of a pad opening between them.
    """
    n, lbl, st, _ = cv2.connectedComponentsWithStats(metal, connectivity=4)
    big = st[:, 4] >= smallest
    big[0] = False
    near = cv2.distanceTransform(1 - metal, cv2.DIST_L2, 5)
    halo = (near > 0) & (near <= closest)
    grown = cv2.dilate((lbl * big[lbl]).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * closest + 1,) * 2))
    low = cv2.erode(np.where(big[lbl], lbl, 1e9).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * closest + 1,) * 2))
    y, x = np.nonzero(halo & (grown > 0) & (low < 1e9) & (grown != low))
    out = []
    for a, b in np.unique(np.c_[low[y, x], grown[y, x]].astype(int), axis=0).tolist():
        k = (low[y, x] == a) & (grown[y, x] == b)
        x0, y0, x1, y1 = (int(v) for v in (x[k].min() - closest, y[k].min() - closest, x[k].max() + closest + 1, y[k].max() + closest + 1))
        q = slice(max(y0, 0), y1), slice(max(x0, 0), x1)
        da, db = (cv2.distanceTransform((lbl[q] != c).astype(np.uint8), cv2.DIST_L2, 5) for c in (a, b))
        gap = float(da[lbl[q] == b].min(initial=1e9))
        if gap > closest:
            continue
        v, u = np.nonzero((da + db <= gap + 1.5) & (metal[q] == 0))
        if len(v):
            v, u = v + q[0].start, u + q[1].start
            box = int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1
            out.append(Repair(box, int(box[2] - box[0] >= box[3] - box[1]), 1.0, int(round(gap))))
    return out


def repair_metal(metal, ridge, light, *, max_gap=320, thr=9, min_score=0.7, roi=None, seen=()):
    """Return (metal with bridges filled, bridge mask, list of Repair). ``seen`` are repairs known already."""
    x0, y0, x1, y1 = roi or (0, 0, metal.shape[1], metal.shape[0])
    m, r, l = (v[y0:y1, x0:x1] for v in (metal, ridge, light))
    st = _straps(np.ascontiguousarray(m))
    found = []
    for axis, M, R, LL, S in ((1, m, r, l, st), (0, *(cv2.transpose(np.ascontiguousarray(v)) for v in (m, r, l)), st.T)):
        M = np.ascontiguousarray(M)
        for (a, b, c, d), s, g in _bridge(M, R, LL, _tips(M), max_gap, thr, min_score, S):
            box = (a, b, c, d) if axis == 1 else (b, a, d, c)
            found.append(Repair((box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0), axis, round(s, 3), g))
    mask = np.zeros_like(metal)
    found = [*seen, *(q for q in found if not any(_overlap(q.box, k.box) for k in seen))]
    for q in found:
        a, b, c, d = q.box
        mask[b:d, a:c] = 1
    mask &= 1 - metal
    return metal | mask, mask, found


def slivers(metal, *, thin=7.0, small=200):
    """Mask of small pieces thinner than any wire: light rims and reflections between two wires, no metal."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats((metal > 0).astype(np.uint8), connectivity=4)
    d = cv2.distanceTransform((metal > 0).astype(np.uint8), cv2.DIST_L2, 5)
    deep = np.zeros(n)
    np.maximum.at(deep, lbl.ravel(), d.ravel())
    gone = (st[:, 4] < small) & (2 * deep < thin)
    gone[0] = False
    return gone[lbl]


def too_near(metal, most, *, small=150, longest=48, around=70):
    """Breaks between two pieces that lie closer to each other than any two wires were drawn: [(Repair, mask)].

    ``most`` is a gap well below the least drawn one. The pieces have to be larger than ``small`` px, or they may be
    dirt that would join two wires. Along two wires side by side they are near each other for more than ``longest`` px:
    then the edge of one is off, and nothing is cut.
    """
    n, lbl, st, _ = cv2.connectedComponentsWithStats((metal > 0).astype(np.uint8), connectivity=4)
    lbl = np.where(st[lbl, 4] >= small, lbl, 0)
    d, src = cv2.distanceTransformWithLabels((lbl == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(src.max() + 1, lbl.dtype)
    of[src[lbl > 0]] = lbl[lbl > 0]
    near, found = of[src], {}
    for a, b, da, db, step in ((near[:-1], near[1:], d[:-1], d[1:], (1, 0)), (near[:, :-1], near[:, 1:], d[:, :-1], d[:, 1:], (0, 1))):
        y, x = np.nonzero((a != b) & (da + db <= most + 1))
        for i in range(len(y)):
            p = int(a[y[i], x[i]]), int(b[y[i], x[i]])
            found.setdefault((min(p), max(p)), []).append((float(da[y[i], x[i]] + db[y[i], x[i]]), int(x[i]), int(y[i])))
    out = []
    for (a, b), v in found.items():
        v = np.array(v)
        while len(v):                                        # one pair can be near each other at several places
            g, x, y = v[v[:, 0].argmin()]
            here = (abs(v[:, 1] - x) <= around) & (abs(v[:, 2] - y) <= around)
            if max(np.ptp(v[here, 1]), np.ptp(v[here, 2])) <= longest:
                r = int(g) + 16
                x, y = int(x), int(y)
                q = slice(max(y - r, 0), y + r + 1), slice(max(x - r, 0), x + r + 1)
                both = np.isin(lbl[q], (a, b)).astype(np.uint8)
                k = 2 * (int(g) // 2 + 2) + 1
                fill = (cv2.morphologyEx(np.pad(both, k), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))[k:-k, k:-k] > 0) & (metal[q] == 0)
                fill &= (cv2.distanceTransform((lbl[q] != a).astype(np.uint8), cv2.DIST_L2, 5) <= g + 2) \
                    & (cv2.distanceTransform((lbl[q] != b).astype(np.uint8), cv2.DIST_L2, 5) <= g + 2)
                ends = []                                    # two corners that face each other leave closing nothing to fill
                for c in (a, b):
                    py, px = np.nonzero(lbl[q] == c)
                    i = ((py - (y - q[0].start)) ** 2 + (px - (x - q[1].start)) ** 2).argmin()
                    ends.append((int(px[i]), int(py[i])))
                fill |= (cv2.line(np.zeros(fill.shape, np.uint8), *ends, 1, 7) > 0) & (metal[q] == 0)
                yy, xx = np.nonzero(fill)
                if len(yy):
                    box = (q[1].start + int(xx.min()), q[0].start + int(yy.min()), q[1].start + int(xx.max()) + 1, q[0].start + int(yy.max()) + 1)
                    ax = 1 if box[3] - box[1] < box[2] - box[0] else 0
                    out.append((Repair(box, ax, 1.0, int(round(g))), (yy + q[0].start, xx + q[1].start)))
            v = v[~here]
    return out

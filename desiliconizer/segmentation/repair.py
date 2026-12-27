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

"""What the copies of a cell agree on, pixel by pixel, where dirt has hidden it in one of them.

``recurring`` corrects a region that was found but read as another class. Dirt also hides regions, cuts them in
two or lets one run into the next. A clean photo of the metal shows which places are drawn alike. Where at
least ``copies`` of them have the same class at a pixel and this one has another or none, theirs is taken.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.metalgate import NK, _chan, _dist_bin, tile_unary
from ..segmentation.patch import paste
from .alike import look_alikes


def agreement(seg, metal, *, window=176, step=88, core=68, box=None, copies=4, share=0.8, around=0.85, min_sim=0.93, rich=150, richer=350):
    """Class + 1 that most places with the same metal have at each pixel, and how many of them; 0 where they do not agree.

    A place counts only if its surroundings are read like here too (``around``): p and n side often share their metal.
    Straight wires look alike whatever lies below. So the metal needs ``rich`` px of edges both along x and along y, and
    ``richer`` px for a vote that there is no strip. Each window speaks for ``core`` px round its middle; where two
    windows say different things, neither counts.
    """
    T, half, c = seg.tiles, window // 2, step // 2
    pad = half + 24
    kind = cv2.copyMakeBorder(np.where(T > 0, seg.label[T] + 1, 0).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    tiles = cv2.copyMakeBorder(T, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    H, W = T.shape
    on = cv2.resize((metal > 0).astype(np.float32), (W // step, H // step), interpolation=cv2.INTER_AREA)
    some = cv2.resize((T > 0).astype(np.float32), (W // step, H // step), interpolation=cv2.INTER_AREA)
    v, u = np.nonzero((on > 0.05) & (on < 0.95) & (some > 0.02))
    at = np.stack([u * step + c, v * step + c], 1)
    m = (metal > 0).astype(np.int8)
    ex, ey = (cv2.integral(np.abs(np.diff(m, axis=a, prepend=0)).astype(np.uint8)) for a in (1, 0))
    lo, hi = np.maximum(at - half, 0), np.minimum(at + half, (W, H))
    edge = [e[hi[:, 1], hi[:, 0]] - e[lo[:, 1], hi[:, 0]] - e[hi[:, 1], lo[:, 0]] + e[lo[:, 1], lo[:, 0]] for e in (ex, ey)]
    edge = np.minimum(*edge)
    at, edge = at[edge >= rich], edge[edge >= rich]
    if box is not None:
        k = (at[:, 0] >= box[0]) & (at[:, 1] >= box[1]) & (at[:, 0] < box[2]) & (at[:, 1] < box[3])
        at, edge = at[k], edge[k]
    want, count, at_odds = np.zeros(T.shape, np.uint8), np.zeros(T.shape, np.uint8), np.zeros(T.shape, bool)

    def cut(x, y, r):
        return kind[y + pad - r:y + pad + r, x + pad - r:x + pad + r]

    for (x, y), full, like in zip(at, edge >= richer, look_alikes(metal, at, window=window, min_sim=min_sim, coarse=16, loose=0.55, most=24, wander=16)):
        if len(like) < copies:
            continue
        mine, own, votes = cut(x, y, half), tiles[y + pad - half:y + pad + half, x + pad - half:x + pad + half], []
        for x2, y2, _ in like.astype(int):
            b = cut(x2, y2, half)
            both = (mine > 0) & (b > 0)
            off = np.bincount(own[both & (mine != b)]) if both.any() else np.zeros(1, int)
            if both.any() and off.any():                     # the one region that differs most may be the misread one
                both &= own != off.argmax()
            if both.sum() >= 1500 and (mine[both] == b[both]).mean() >= around:
                votes.append(cut(x2, y2, core))
        if len(votes) < copies:
            continue
        n = np.stack([(np.stack(votes) == k).sum(0) for k in range(5)])
        n[0] = np.where(n[1:].sum(0) >= copies, n[0], len(votes))
        k = n.argmax(0)
        good = (n.max(0) >= np.maximum(copies, share * len(votes))) & (k > (0 if full else 2))
        x0, y0, x1, y1 = max(x - core, 0), max(y - core, 0), min(x + core, W), min(y + core, H)
        q, r = (slice(y0, y1), slice(x0, x1)), (slice(y0 - y + core, y1 - y + core), slice(x0 - x + core, x1 - x + core))
        good, k, n = good[r], k[r], n.max(0)[r]
        at_odds[q] |= good & (want[q] > 0) & (want[q] != k)
        want[q], count[q] = np.where(good, k, want[q]), np.where(good, np.maximum(n, count[q]), count[q])
    want[at_odds] = 0
    want[metal > 0] = 0
    return want, count


def fill_in(seg, metal, *, area=40, thick=5, reach=3, **how):
    """[(class, region, tiles it takes in, copies)] for what the copies have and this place lacks.

    ``region`` is (corner, mask, box), as ``faint`` uses it. Parts of the same class that the copies show as one belong to it.
    """
    want, count = agreement(seg, metal, **how)
    T, lab, out = seg.tiles, seg.label, []
    kind = np.where(T > 0, lab[T] + 1, 0)
    for c in range(1, 5):
        whole = (want == c).astype(np.uint8)
        _, part = cv2.connectedComponents(whole, connectivity=4)
        lack = cv2.morphologyEx(((whole > 0) & (kind != c)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((thick, thick), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(lack, connectivity=4)
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            if a < area:
                continue
            m = 60
            x0, y0, x1, y1 = max(x - m, 0), max(y - m, 0), min(x + w + m, T.shape[1]), min(y + h + m, T.shape[0])
            q = slice(y0, y1), slice(x0, x1)
            on = lbl[q] == i
            p = np.bincount(part[q][on]).argmax()
            if c <= 2 and not (kind[q][on] > 2).mean() > 0.5:   # which field it is matters little, a strip that is none does
                continue
            rim = cv2.dilate(on.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) > 0
            near = np.unique(T[q][rim & (kind[q] == c) & (part[q] == p)])
            out.append((c - 1, ((x0, y0), on, (x, y, x + w, y + h)), [int(t) for t in near if t], int(np.median(count[q][on]))))
    return out


def colour_odds(f, seg, corner, mask, new, old, *, calm=14, least=25):
    """Log-odds of class ``new`` against ``old`` by the colour of a place, or None if dirt or metal cover most of it."""
    q = slice(corner[1], corner[1] + mask.shape[0]), slice(corner[0], corner[0] + mask.shape[1])
    ok = mask & (f.cdist[q] >= 4) & (f.ridge[q] < calm)
    if ok.sum() < max(least, 0.6 * mask.sum()):
        return None
    px, k = _chan(f.lab[q][ok]).astype(float), _dist_bin(f.cdist[q][ok])
    cnt = np.bincount(k, minlength=NK).astype(float)
    mean = np.stack([np.bincount(k, px[:, c], NK) / np.maximum(cnt, 1) for c in range(3)], -1)
    w = tile_unary(cnt[None], mean[None], seg.mu, seg.sd)[0]
    return float(w[new] - w[old])


def _in_plain_sight(f, seg, c, corner, mask, *, against=-8.0):
    """Is the place clean here, and does its own colour speak against class ``c``? Then the copies do not matter."""
    t = seg.tiles[corner[1]:corner[1] + mask.shape[0], corner[0]:corner[0] + mask.shape[1]][mask]
    n = np.bincount(seg.label[t[t > 0]], minlength=4)
    old = int(n.argmax())
    if old == c or n.sum() < 0.5 * mask.sum():
        return False
    odds = colour_odds(f, seg, corner, mask, c, old)
    return odds is not None and odds < against


def _whole(seg, found, *, most=0.75, inside=0.8):
    """({region: class}, what is left of ``found``) where the places found take up nearly all of a region.

    The region was misread then. Pasted into it, they would leave a frame that keeps a strip away from its gate.
    Places that complete other regions are left alone: pasting also joins those.
    """
    px, on = {}, []
    for c, ((x, y), mask, _), near, _ in found:
        if near:
            on.append({})
            continue
        t, n = np.unique(seg.tiles[y:y + mask.shape[0], x:x + mask.shape[1]][mask], return_counts=True)
        on.append(dict(zip(t.tolist(), n.tolist())))
        for i, k in on[-1].items():
            px[i, c] = px.get((i, c), 0) + k
    new = {t: c for (t, c), k in px.items() if t and seg.label[t] != c and k >= most * seg.stats[t, 4]}
    ours = lambda c, n: any(new.get(t) == c for t in n) and sum(k for t, k in n.items() if not t or new.get(t) == c) >= inside * sum(n.values())       # noqa: E731
    rest = [q for q, n in zip(found, on) if not ours(q[0], n)]
    return new, rest


def as_in_copies(seg, metal, *, f=None, conf=0.8, **how):
    """(new segmentation, [(box, tiles, text)]): regions completed, joined or taken back as the copies of the cell have them.

    With the features ``f`` the copies are not asked where the picture is clean and its colour says something else.
    """
    found = [q for q in fill_in(seg, metal, **how) if f is None or f.cdist is None or not _in_plain_sight(f, seg, q[0], *q[1][:2])]
    new, rest = _whole(seg, found)
    out = []
    if new:
        seg = seg.with_classes(list(new), list(new.values()), for_good=True)
        for t in new:
            x, y, w, h = (int(v) for v in seg.stats[t, :4])
            out.append(((x, y, x + w, y + h), np.array([t]), "misread here, taken as in the copies of the cell"))
    seg, more = paste(seg, metal, [(c, *q, f"hidden or misread here, taken as in {n} copies of the cell") for c, *q, n in rest], conf=conf)
    return seg, out + more

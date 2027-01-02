"""Tile graph: outline- and metal-bounded regions plus how they touch each other.

A *tile* is a connected region that is neither metal nor a dark outline.  Two
tiles facing each other across an outline or a metal shape form a *run*.  Runs
carry the geometry (extent, gap) that device extraction later relies on.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Runs:
    """Facing pairs. For axis 0 (vertical scan) ``p`` is x and ``s``/``e`` are y."""
    a: np.ndarray
    b: np.ndarray
    p0: np.ndarray
    p1: np.ndarray       # inclusive extent along the facing edge
    s: np.ndarray        # median last pixel of tile a before the gap
    e: np.ndarray        # median first pixel of tile b after the gap
    metal: np.ndarray    # median metal pixels in the gap
    axis: np.ndarray     # 0: a above b, 1: a left of b
    most: np.ndarray | None = None     # is there metal along most of the facing edge, or only at an end of it?

    def __len__(self):
        return len(self.a)

    @property
    def length(self):
        return self.p1 - self.p0 + 1

    def take(self, sel):
        return Runs(*(getattr(self, f)[sel] for f in ("a", "b", "p0", "p1", "s", "e", "metal", "axis")), None if self.most is None else self.most[sel])


NECK_CLEAR = 3                    # least width of a strip where the colours are known well enough to tell one from an edge
EDGE_PX = 5                       # how far the metal of one die may be off against that of another


def outline_level(ridge, dist, *, share=0.45, least=14, most=36, off=9):
    """Threshold for the outlines of the silicon in this photograph: a share of what its plain ones reach.

    In a photo with much contrast a fixed low value finds lines in the blur beside every outline.
    """
    r = np.where(dist > off, ridge, 0)
    k = (ridge >= cv2.dilate(ridge, np.ones((1, 7), np.uint8))) | (ridge >= cv2.dilate(ridge, np.ones((7, 1), np.uint8)))
    v = r[k & (r > 6)]
    return float(np.clip(share * np.percentile(v, 75), least, most)) if len(v) > 1000 else float(least)


def outline_mask(metal, ridge, *, line_thr=14, marks=None, light=None):
    """1 on every outline that parts two tiles, see ``make_tiles``."""
    line = (ridge > line_thr).astype(np.uint8)
    if marks is not None:
        line &= 1 - only_dirt(line, metal, marks)
        line |= faint_line(line, metal, ridge, marks)
        if light is not None:
            line |= below_dirt(line, metal, marks, light)
        line |= up_to_metal(line, metal, marks)
    # Bridge short breaks in long straight outlines, without thickening them.
    r = ridge.astype(np.float32)
    for k in ((1, 13), (13, 1)):
        line |= ((cv2.blur(r, k[::-1]) > line_thr * 0.8) & (ridge > line_thr * 0.4)).astype(np.uint8)
    return line


def make_tiles(metal, ridge, *, line_thr=14, min_area=40, dist=None, sliver_px=5.5, neck_px=5, link_px=3, marks=None, light=None,
               clear=None):
    """Label tiles; returns (labels int32 with 0 = none, stats array indexed by label, links).

    Tiles with the same number in ``links`` can reach each other through a narrow passage
    without crossing metal or an outline: they are one region of the die.
    ``marks`` is the outline response of a second photo; it helps where the first is faint, or
    dirty: that shows in ``light``, the lightness of the first. ``clear`` tells where the surface looks like one of the
    marked colours: there a thin strip beside metal is one, not the dark edge of the metal.
    """
    line = outline_mask(metal, ridge, line_thr=line_thr, marks=marks, light=light)
    free = ((metal == 0) & (line == 0)).astype(np.uint8)
    wide = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((link_px, link_px), np.uint8))
    if clear is not None:
        neck_px = min(neck_px, NECK_CLEAR)
    if neck_px > 1:                   # cut slits far thinner than any drawn diffusion
        free = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((neck_px, neck_px), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    keep = st[:, cv2.CC_STAT_AREA] >= min_area
    if dist is not None:              # drop slivers hugging a metal edge
        far = np.bincount(lbl[dist > sliver_px], minlength=n) > 0
        keep &= far if clear is None else far | (np.bincount(lbl[clear], minlength=n) > 0.6 * st[:, cv2.CC_STAT_AREA])
    keep[0] = False
    remap = np.zeros(n, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    lbl = remap[lbl]
    n = int(keep.sum()) + 1
    if marks is not None and dist is not None:
        # The outlines are those of another die, so they can end short of the metal. What is left
        # open there, along the edge of the metal, is no passage.
        wide = cv2.morphologyEx(wide & (dist > EDGE_PX), cv2.MORPH_OPEN, np.ones((link_px, link_px), np.uint8))
    _, whole = cv2.connectedComponents(wide, connectivity=4)
    links = -1 - np.arange(n, dtype=np.int64)
    inside = whole > 0
    links[lbl[inside]] = whole[inside]           # a tile lies in one component of the wider mask, or in none
    links[0] = -1
    return lbl, np.vstack([st[:1], st[keep]]), links


def slits_between_metal(seen, metal, taken, *, wide=(2, 5), long=(10, 60), near=14, least=0.6, share=0.8):
    """[(x, y, w, h)]: strips between two pieces of metal so close to each other that only a slit of them is in sight.

    Beside a gate lies its source, and in the source the next contact. The dark edges of both take up nearly all of the gap. That
    there is a gate on one side and a contact on the other has to be asked for elsewhere (``channels.between_gate_and_contact``). ``seen``:
    where the colour is known for sure and no outline lies, ``taken``: what is a region already. The boxes are 1 px wider on both sides."""
    free = (seen & (cv2.dilate(taken.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    out = []
    for x, y, w, h, area in st[1:].tolist():
        a, b = min(w, h), max(w, h)
        if not (wide[0] <= a <= wide[1] and long[0] <= b <= long[1]) or area < least * a * b or a == b:
            continue
        M, u, v, p, q = (metal, x, y, w, h) if h > w else (metal.T, y, x, h, w)
        sides = M[v:v + q, max(u - near, 0):u], M[v:v + q, u + p:u + p + near]
        if all(s.size and s.any(1).mean() >= share for s in sides):
            x0, y0, x1, y1 = (x - 1, y, x + w + 1, y + h) if h > w else (x, y - 1, x + w, y + h + 1)
            x0, y0 = max(x0, 0), max(y0, 0)
            out.append((x0, y0, min(x1, metal.shape[1]) - x0, min(y1, metal.shape[0]) - y0))
    return out


def only_dirt(line, metal, marks, *, clear=8, off=4, new=4, least=30):
    """Lines of the first photo that the second does not show at all: specks and scratches.

    Of the outlines that must be there, between two regions of different kind read beyond doubt, the
    clean photo of the UM66T shows 99 % (docs/BENCHMARKS.md). Within ``clear`` of metal its edge hides
    what is there, so nothing is taken away. The dies may lie ``off`` px apart.
    """
    away = cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 3) >= clear
    near = cv2.dilate(np.where(away, marks, 0), np.ones((2 * off + 1, 2 * off + 1), np.uint8))
    lone = ((line > 0) & away & (near < new)).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(lone, connectivity=8)
    big = st[:, cv2.CC_STAT_AREA] >= least
    big[0] = False
    return big[lbl].astype(np.uint8)


def faint_line(line, metal, ridge, marks, *, old=9, new=5, clear=7, plain=(6, 14), least=8):
    """Where an outline goes on faintly: both photos show something, and it joins two parts of ``line``.

    Next to metal both photos have a faint response everywhere, so nothing is added there.
    What the second photo shows ``plain``ly needs less of the first, and may also lead from ``line`` to metal.
    """
    away = cv2.erode((metal == 0).astype(np.uint8), np.ones((2 * clear + 1, 2 * clear + 1), np.uint8))
    near = cv2.dilate(marks, np.ones((3, 3), np.uint8))
    faint = ((ridge >= old) & (near >= new)).astype(np.uint8) & away & (1 - line)
    sure = ((ridge >= plain[0]) & (near >= plain[1])).astype(np.uint8) & away & (1 - line)
    return _joining(faint, line, 3) | _joining(sure, line | (1 - away), least)


def below_dirt(line, metal, marks, light, *, dark=140, new=11, clear=12, least=8):
    """Where dirt on the first photo hides an outline that the second one shows plainly.

    The limit is half of what marks reach along a clean outline. Within ``clear`` of metal the
    edge of the metal looks the same, so nothing is added there.
    """
    away = cv2.erode((metal == 0).astype(np.uint8), np.ones((2 * clear + 1, 2 * clear + 1), np.uint8))
    dirt = cv2.dilate((cv2.blur(light.astype(np.float32), (5, 5)) < dark).astype(np.uint8), np.ones((9, 9), np.uint8))
    plain = (cv2.blur(marks.astype(np.float32), (3, 3)) >= new).astype(np.uint8)
    return _joining(plain & away & dirt & (1 - line), line, least)


def up_to_metal(line, metal, marks, *, straight=15, reach=10, seen=22, new=4, beside=8):
    """The last few pixels of straight outlines that end just before metal.

    No outline ends in the open. The metal of the second die is a little narrower or lies a little
    off, and next to the metal of the first one the outline is lost in its shade. Up to ``reach``
    px that is taken for granted, up to ``seen`` px only where the second photo shows the outline.
    A line with metal within ``beside`` px at its side is the shade of a wire.
    """
    out, shown = np.zeros_like(line), (cv2.dilate(marks, np.ones((7, 7), np.uint8)) >= new).astype(np.uint8)
    for turned in (False, True):
        a, m, w = (np.ascontiguousarray(q.T if turned else q) for q in (line, metal, shown))
        free = cv2.dilate(m, np.ones((1, 2 * beside + 1), np.uint8)) == 0
        core = cv2.morphologyEx(a * free, cv2.MORPH_OPEN, np.ones((straight, 1), np.uint8))
        rows, far = np.arange(len(a), dtype=np.int32)[:, None], 1 << 20
        new = np.zeros_like(a)
        for flip in (False, True):
            c, k, v = (core[::-1], m[::-1], w[::-1]) if flip else (core, m, w)
            above = rows - np.maximum.accumulate(np.where(c > 0, rows, -far), axis=0)             # px since the outline
            below = np.minimum.accumulate(np.where(k > 0, rows, far)[::-1], axis=0)[::-1] - rows  # px to the metal
            since = rows - np.maximum.accumulate(np.where(k > 0, rows, -far), axis=0)             # metal in between?
            hit = ((above + below <= np.where(v > 0, seen, reach)) & (since > above) & (k == 0)).astype(np.uint8)
            new |= hit[::-1] if flip else hit
        out |= new.T if turned else new
    return out & (1 - line)


def _joining(faint, line, least):
    """The pieces of ``faint``, ``least`` px long or longer, that join two parts of ``line``."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(faint, connectivity=8)
    _, part = cv2.connectedComponents(line, connectivity=8)
    grown = cv2.dilate(lbl.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)     # the pixel just outside
    k = (grown > 0) & (line > 0)
    pairs = np.unique(np.c_[grown[k], part[k]], axis=0)
    ends = np.bincount(pairs[:, 0], minlength=n)
    return ((ends >= 2) & (np.maximum(st[:, 2], st[:, 3]) >= least))[lbl].astype(np.uint8) & faint


def cut_islands(tiles, stats, links, spots, ridge, marks, *, reach=110, ridge_thr=9, marks_thr=5, area=(150, 6000), share=0.25, least=3500):
    """Cut out the region round a contact where a faint outline let it run into its surroundings.

    ``spots`` are rows (x, y, tile) next to contacts beyond doubt. Around them the outlines of both
    photos count, down to a lower limit; what they close is a tile of its own. At most ``share`` of
    the region is cut out: a strip that was read well shows such lines too, near its own rim.
    """
    h, w = tiles.shape
    new, n = [], len(stats)
    for x, y, t in spots:
        if tiles[y, x] != t or stats[t, 4] < least:
            continue                                         # cut out already
        x0, y0 = max(x - reach, 0), max(y - reach, 0)
        q = slice(y0, min(y + reach + 1, h)), slice(x0, min(x + reach + 1, w))
        mine = tiles[q] == t
        line = (cv2.GaussianBlur(marks[q].astype(np.float32), (0, 0), 1) >= marks_thr) | (ridge[q] >= ridge_thr)
        _, lbl, st, _ = cv2.connectedComponentsWithStats((mine & ~line).astype(np.uint8), connectivity=4)
        near = lbl[max(y - y0 - 3, 0):y - y0 + 4, max(x - x0 - 3, 0):x - x0 + 4]
        near = near[near > 0]
        if not len(near):
            continue
        i = int(np.bincount(near).argmax())
        bx, by, bw, bh, a = st[i]
        if bx == 0 or by == 0 or bx + bw == mine.shape[1] or by + bh == mine.shape[0]:
            continue                                         # still open
        if not area[0] <= a <= min(area[1], share * stats[t, 4]):
            continue
        isle = lbl == i
        rim = mine & ~isle & (cv2.dilate(isle.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        # Crumbs and slivers between the island and its outline belong to neither side.
        rest = (mine & ~isle).astype(np.uint8)
        thin = (rest > 0) & (cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) == 0)
        rim |= thin & (cv2.dilate(isle.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
        tiles[q][rim] = 0
        tiles[q][isle] = n + len(new)
        new.append((bx + x0, by + y0, bw, bh, a))
        stats[t, 4] -= a + int(rim.sum())
    if not new:
        return tiles, stats, links
    return tiles, np.vstack([stats, np.array(new, stats.dtype)]), np.r_[links, links.max() + 1 + np.arange(len(new))]


def _scan(lbl, metal, y0, y1, max_gap):
    w = lbl.shape[1]
    L = lbl[y0:y1].ravel()
    cum = np.cumsum(metal[y0:y1].ravel(), dtype=np.int32)
    idx = np.flatnonzero(L)
    if len(idx) < 2:
        return np.zeros((0, 6), np.int32)
    gap = np.diff(idx)
    sel = np.flatnonzero((gap > 1) & (gap <= max_gap))
    i, j = idx[sel], idx[sel + 1]
    ok = i // w == j // w
    i, j = i[ok], j[ok]
    return np.stack([L[i], L[j], i // w + y0, i % w, j % w, cum[j] - cum[i]], 1).astype(np.int32)


def _group(rows, axis, nlab):
    if not len(rows):
        return None
    key = rows[:, 0].astype(np.int64) * nlab + rows[:, 1]
    # A pair can face itself at several places; the coarse gap start separates those.
    o = np.lexsort((rows[:, 2], rows[:, 3] // 24, key))
    o2 = np.lexsort((rows[:, 2], key))
    o = o2 if len(o2) else o
    r, k = rows[o], key[o]
    brk = np.ones(len(r), bool)
    brk[1:] = (k[1:] != k[:-1]) | (np.diff(r[:, 2]) > 4) | (np.abs(np.diff(r[:, 3])) > 14)
    st = np.flatnonzero(brk)
    en = np.append(st[1:], len(r)) - 1
    mid = (st + en) // 2
    m = np.maximum.reduceat(r[:, 5], st)
    most = 2 * np.add.reduceat((r[:, 5] > 0).astype(int), st) >= en - st + 1
    return np.stack([r[st, 0], r[st, 1], r[st, 2], r[en, 2], r[mid, 3], r[mid, 4],
                     np.minimum(m, r[mid, 5] + 6), np.full(len(st), axis), most], 1)


def find_runs(lbl, metal, *, max_gap=90, min_len=5, workers=None) -> Runs:
    workers = workers or os.cpu_count() or 4
    nlab = int(lbl.max()) + 1
    out = []
    for axis, (L, M) in ((1, (lbl, metal)), (0, (lbl.T.copy(), metal.T.copy()))):
        ed = np.linspace(0, L.shape[0], workers * 2 + 1).astype(int)
        with ThreadPoolExecutor(workers) as ex:
            parts = list(ex.map(lambda i: _scan(L, M, ed[i], ed[i + 1], max_gap), range(len(ed) - 1)))
        g = _group(np.vstack(parts), axis, nlab)
        if g is not None:
            out.append(g[g[:, 3] - g[:, 2] + 1 >= min_len])
    q = np.vstack(out) if out else np.zeros((0, 9), np.int64)
    return Runs(*(q[:, i].astype(np.int64) for i in range(8)), q[:, 8] > 0)


def with_boxes(tiles, stats, links, metal, boxes):
    """(tiles, stats, links) with every box (x, y, w, h) as one more tile, where no metal and no other tile lies."""
    tiles, stats, links = tiles.copy(), stats.tolist(), links.tolist()
    for x, y, w, h in boxes:
        q = slice(y, y + h), slice(x, x + w)
        on = (metal[q] == 0) & (tiles[q] == 0)
        tiles[q][on] = len(stats)
        links.append(-1 - len(stats))
        stats.append([x, y, w, h, int(on.sum())])
    return tiles, np.array(stats, np.int32), np.array(links, np.int64)

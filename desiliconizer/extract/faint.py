"""Follow a strip into a place where its outline is too faint to be found.

Where a photo is out of focus, an outline can sink below the limit at some point. The strip is then
one region with the field around it, and is read as field. Lower limits everywhere would cut the
field to pieces, so they are used only where the circuit asks for a strip: a net that is driven one
way only has a strip that ends below a thin wire, and right beyond the wire, in line and just as
wide, even the faint lines close. From there the way goes on in the same manner below gates, and it
has to lead to a contact or to a strip that is known already.

Whatever is found is an inference and is reported as one.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from ..segmentation.classes import ND, NF, PD, PF
from ..segmentation.tiles import find_runs

FIELD = {PD: NF, ND: PF}
FACING = {**FIELD, **{field: strip for strip, field in FIELD.items()}}      # what lies on the other side of an outline
SHADE = 11                 # this close to metal its edge answers like an outline


class _Closer:
    """Regions that the faint outlines close, one at a time."""

    def __init__(self, tiles, metal, ridge, marks, *, ridge_thr=9, marks_thr=5, line_thr=14, reach=110, least=14, area=(200, 6000), solid=0.6):
        self.tiles, self.metal, self.reach, self.least, self.area, self.solid = tiles, metal, reach, least, area, solid
        self.low = (cv2.GaussianBlur(marks.astype(np.float32), (0, 0), 1) >= marks_thr) | (ridge >= ridge_thr)
        away = cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 3)
        self.shade, self.hard = away <= SHADE, (ridge > line_thr) & (away > SHADE)

    def at(self, x, y):
        """(corner, mask, box) of the closed region at a point, or None."""
        h, w = self.tiles.shape
        if not (0 <= y < h and 0 <= x < w) or not (t := self.tiles[y, x]):
            return None
        x0, y0 = max(x - self.reach, 0), max(y - self.reach, 0)
        q = slice(y0, y + self.reach + 1), slice(x0, x + self.reach + 1)
        free = cv2.morphologyEx(((self.tiles[q] == t) & ~self.low[q]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, lbl, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
        near = lbl[max(y - y0 - 4, 0):y - y0 + 5, max(x - x0 - 4, 0):x - x0 + 5]
        near = near[near > 0]
        if not len(near):
            return None
        i = int(np.bincount(near).argmax())
        a, b, c, d, _ = st[i]
        if a == 0 or b == 0 or a + c == free.shape[1] or b + d == free.shape[0]:
            return None                                      # still open
        isle = _to_metal(lbl == i, self.metal[q] > 0, self.hard[q])
        isle = cv2.morphologyEx(isle.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(isle, connectivity=4)
        if n < 2:
            return None
        i = 1 + int(st[1:, 4].argmax())
        a, b, c, d, k = (int(v) for v in st[i])
        if min(c, d) < self.least or not self.area[0] <= k <= self.area[1] or k < self.solid * c * d:
            return None
        return (x0, y0), lbl == i, (a + x0, b + y0, a + x0 + c, b + y0 + d)


def _to_metal(core, metal, hard):
    """Along metal the lines are its shade: straight up to the metal the region takes that up, but passes no plain outline."""
    out = core.copy()
    for k in range(4):
        c, w, v = (np.rot90(z, k) for z in (core, metal, hard))
        np.rot90(out, k)[_up_to(c, w, v, SHADE + 2)] = True
    return out


def _up_to(core, metal, hard, far):
    """Pixels between the region and metal above it, if that is at most ``far`` px away and no outline is in between."""
    rows = np.arange(len(core))[:, None]
    big = 1 << 20
    below = np.minimum.accumulate(np.where(core, rows, big)[::-1], axis=0)[::-1]             # nearest region pixel below
    block = np.maximum.accumulate(np.where(metal | hard, rows, -big), axis=0)                 # nearest metal or outline above
    stop = np.where(block >= 0, np.take_along_axis(metal, np.maximum(block, 0), 0), False)    # is it metal?
    clear = np.minimum.accumulate(np.where(metal | hard, rows, big)[::-1], axis=0)[::-1] > below
    return ~core & ~metal & stop & clear & (below < big) & (below - block - 1 <= far)


def _beyond(metal, region, *, gate=(18, 70), slack=6):
    """Points right behind the gates at the four sides of a region: (x, y, axis, (low, high) of the shared side)."""
    (cx, cy), mask, (x0, y0, x1, y1) = region
    out = []
    for axis, M, on, c, d, p0, p1 in ((0, metal, mask, cy, cx, x0, x1), (1, metal.T, mask.T, cx, cy, y0, y1)):
        p = (p0 + p1) // 2
        own = np.flatnonzero(on[:, p - d]) + c
        if not len(own):
            continue
        for step, q in ((1, int(own[-1]) + 1), (-1, int(own[0]) - 1)):
            line = M[q:q + slack + gate[1] + 1, p] if step == 1 else M[max(q - slack - gate[1], 0):q + 1, p][::-1]
            hit = np.flatnonzero(line[:slack + 1])
            if not len(hit):
                continue
            off = np.flatnonzero(line[hit[0]:] == 0)
            if not len(off) or not gate[0] <= off[0] <= gate[1]:
                continue
            k = q + step * (int(hit[0] + off[0]) + 9)
            out.append((p, k, axis, (p0, p1)) if axis == 0 else (k, p, axis, (p0, p1)))
    return out


def follow(seg, metal, ridge, marks, needy, *, thin=(6, 17), width=(14, 70), off=12, gates=3, margin=8):
    """(segmentation, list of (box, tiles, text)). ``needy``: tiles of nets that are driven one way only."""
    if marks is None or not len(needy):
        return seg, []
    r, lab, st = seg.runs, seg.label, seg.stats
    close, found = _Closer(seg.tiles, metal, ridge, marks), []
    strip = np.isin(lab, (PD, ND))
    need = np.zeros(len(st), bool)
    need[list(needy)] = True
    for i in np.flatnonzero((r.metal >= thin[0]) & (r.metal <= thin[1]) & (strip[r.a] != strip[r.b]) & (need[r.a] | need[r.b])):
        s, o, down = (int(r.a[i]), int(r.b[i]), True) if strip[r.a[i]] else (int(r.b[i]), int(r.a[i]), False)
        ax, c = int(r.axis[i]), int(lab[s])
        lo, n = int(st[s, ax]), int(st[s, 2 + ax])
        if not need[s] or lab[o] != FIELD[c] or not width[0] <= n <= width[1] or r.length[i] < 0.75 * n:
            continue
        p, q = lo + n // 2, int(r.e[i]) + 8 if down else int(r.s[i]) - 8
        got = close.at(*((p, q) if ax == 0 else (q, p)))
        if got is None or max(abs(got[2][ax] - lo), abs(got[2][ax + 2] - lo - n)) > off:
            continue
        chain, ends = [got], False
        while not ends and len(chain) <= gates:
            more = None
            for x, y, axis, (a, b) in _beyond(metal, chain[-1]):
                w = seg.tiles[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
                t = np.unique(w[w > 0])
                if len(t) and (lab[t] == c).any():
                    ends = True                              # a gate between this strip and one that is known
                    continue
                far = close.at(x, y)
                if far is None or any(_overlap(far[2], v[2]) for v in chain):
                    continue
                shared = min(b, far[2][axis + 2]) - max(a, far[2][axis])
                if shared >= 0.6 * min(b - a, far[2][axis + 2] - far[2][axis]):
                    more = _clipped(far, axis, a - margin, b + margin)
            if ends or more is None:
                break
            chain.append(more)
            ends = _has_bar(more, metal)
        if ends and not any(_beside_strip(v, seg.tiles, lab == c, metal) for v in chain) and not any(_overlap(v[2], u[2]) for v in chain for q in found for u in q[1]):
            found.append((c, chain))
    if not found:
        return seg, []
    return _cut(seg, metal, found)


def other_half(seg, metal, ml, ridge, marks, wanted, *, gate=(18, 42), near=7, least=14):
    """(segmentation, list of (box, tiles, text)): the source of the missing half of a driver.

    An inverter needs a transistor of either type, both with the same gate. If a net has one of them only, a strip
    of the other type that belongs to the net and ends below the same gate is the drain of the second. Behind
    the gate its source has to follow, and it has to touch a strip that is known. ``wanted``: (class, tiles of
    the net, metal of the gate) for every net that is driven one way.
    """
    if marks is None or not wanted:
        return seg, []
    r, lab, st = seg.runs, seg.label, seg.stats
    close, found = _Closer(seg.tiles, metal, ridge, marks), []
    ends = np.flatnonzero((r.metal >= gate[0]) & (r.metal <= gate[1]) & (r.length >= least))
    mid = [(int(r.p0[i] + r.p1[i]) // 2, int(r.s[i] + r.e[i]) // 2) for i in ends]
    over = np.array([ml[q, p] if r.axis[i] == 0 else ml[p, q] for i, (p, q) in zip(ends, mid)])
    for c, tiles, gates in wanted:
        for i, (p, _) in ((ends[k], mid[k]) for k in np.flatnonzero(np.isin(over, list(gates)))):
            a, b = int(r.a[i]), int(r.b[i])
            down = a in tiles
            s, o = (a, b) if down else (b, a)
            if s not in tiles or lab[s] != c or lab[o] != FIELD[c]:
                continue
            q = int(r.e[i]) + 9 if down else int(r.s[i]) - 9
            got = close.at(*((p, q) if r.axis[i] == 0 else (q, p)))
            if got is None or any(_overlap(got[2], u[2]) for _, v in found for u in v):
                continue
            w, on = _patch(got, seg.tiles.shape, near + 1)
            ring = cv2.dilate((on > 0).astype(np.uint8), np.ones((2 * near + 1, 2 * near + 1), np.uint8)) > 0
            t, k = np.unique(seg.tiles[w][ring & (metal[w] == 0)], return_counts=True)
            if any(j and lab[j] == c and j not in tiles and n >= 2 * least for j, n in zip(t, k)):
                found.append((c, [got]))
    if not found:
        return seg, []
    return _cut(seg, metal, found, text="the source of the missing half of a driver, whose outline is too faint to be found without the other half")


def common_strips(seg, metal, ml, supplies, ridge, marks, *, least=4, gate=(17, 42), line=10, share=0.35, most=0.6, along=260, across=200):
    """(segmentation, list of (box, tiles, text)): the strip behind a row of strips that all end below one gate.

    Strips end below metal where they have a contact to it, and that is a supply or a wire of their own.
    Several that end side by side below one gate are drains of transistors, so what lies behind the
    gate is their common source, also where a gap in its outline let it run into the field.
    """
    if marks is None:
        return seg, []
    r, lab, st = seg.runs, seg.label, seg.stats
    close, found = _Closer(seg.tiles, metal, ridge, marks), []
    strip, groups = np.isin(lab, (PD, ND)), {}
    for i in np.flatnonzero((r.metal >= gate[0]) & (r.metal <= gate[1]) & (r.e - r.s <= 70) & (strip[r.a] != strip[r.b])):
        down = bool(strip[r.a[i]])
        s, o = (int(r.a[i]), int(r.b[i])) if down else (int(r.b[i]), int(r.a[i]))
        ax, p, q = int(r.axis[i]), int(r.p0[i] + r.p1[i]) // 2, int(r.s[i] + r.e[i]) // 2
        m = int(ml[q, p] if ax == 0 else ml[p, q])
        if m and m not in supplies and lab[o] == FIELD[int(lab[s])] and r.length[i] >= max(0.7 * st[s, 2 + ax], 14):
            groups.setdefault((m, ax, down, int(lab[s]), o), []).append((int(r.e[i] if down else r.s[i]), int(r.p0[i]), int(r.p1[i]) + 1, s))
    for (_, ax, down, c, o), rows in groups.items():
        rows.sort()
        cuts = np.flatnonzero(np.diff([q[0] for q in rows]) > line) + 1
        for row in np.split(np.array(rows), cuts):
            if len(np.unique(row[:, 3])) >= least:
                pieces = _behind(row, ax, down, seg.tiles, metal, close, o, most, along, across)
                if not pieces or sum(int(q[1].sum()) for q in pieces) > share * st[o, 4]:
                    pieces = _in_slit(row, ax, down, seg.tiles, metal, ridge, marks, o)
                if pieces:
                    found.append((c, pieces))
    if not found:
        return seg, []
    return _cut(seg, metal, found, text="the common source of a row of transistors, whose outline is too faint to be found without them")


def _behind(row, axis, down, tiles, metal, close, field, most, along, across, *, least=300):
    """What the faint outlines close behind the gate over most of a row of strip ends (edge, from, to, strip)."""
    T, M, low, hard = (tiles, metal, close.low, close.hard) if axis == 0 else (tiles.T, metal.T, close.low.T, close.hard.T)
    edge = int(np.median(row[:, 0]))
    v0, v1 = (max(edge - 20, 0), edge + across) if down else (max(edge - across, 0), edge + 20)
    u0, u1 = max(int(row[:, 1].min()) - along, 0), int(row[:, 2].max()) + along
    q = slice(v0, min(v1, T.shape[0])), slice(u0, min(u1, T.shape[1]))
    mine = T[q] == field
    free = cv2.morphologyEx((mine & ~low[q]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, _, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    is_open = np.zeros(n, bool)
    is_open[np.unique(np.r_[lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1], 0])] = True
    hit, leak = [], []
    for e, a, b, _ in row:
        w = lbl[slice(e + 2 - v0, e + 13 - v0) if down else slice(max(e - 12 - v0, 0), e - 1 - v0), a - u0:b - u0]
        w = w[w > 0]
        if len(w):
            k = int(np.bincount(w).argmax())
            (leak if is_open[k] else hit).append(k)
    if len(hit) < most * len(row):
        return []
    core = np.isin(lbl, hit)
    if leak:                                                 # it runs on behind the others of the row, as deep as here
        deep = np.flatnonzero(core.any(1))
        band = slice(int(deep[0]), int(deep[-1]) + 1), slice(int(row[:, 1].min()) - u0, int(row[:, 2].max()) - u0)
        core[band] |= np.isin(lbl[band], leak)
    whole = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) > 0
    core |= whole & mine & (lbl == 0)                        # pieces parted by a line across the strip
    core = _to_metal(core, M[q] > 0, hard[q])
    core = cv2.morphologyEx((core & mine).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    out = []
    for i in range(1, n):                                    # dirt may lie right across the strip
        a, b, w, h, k = (int(v) for v in st[i])
        if k >= least:
            box = (u0 + a, v0 + b, u0 + a + w, v0 + b + h)
            m = lbl[b:b + h, a:a + w] == i
            out.append((box[:2], m, box) if axis == 0 else (box[1::-1], m.T, (box[1], box[0], box[3], box[2])))
    return out


def _in_slit(row, axis, down, tiles, metal, ridge, marks, field, *, deep=(12, 32), reach=24, seen=8.0, rim=3, clear=6):
    """The same where a second wire runs along the gate, so close that their rims leave no surface free between them.

    Both wires close the strip then, except at its ends. A line has to cross the slit there, in both photos, within
    ``reach`` px of the outermost strips.
    """
    T, M, R, K = (tiles, metal, ridge, marks) if axis == 0 else (tiles.T, metal.T, ridge.T, marks.T)
    edge, u0, u1, step = int(np.median(row[:, 0])), int(row[:, 1].min()), int(row[:, 2].max()), 1 if down else -1
    if u0 < reach or u1 + reach > T.shape[1] or not deep[1] < edge < T.shape[0] - deep[1]:
        return []
    lines = edge + step * np.arange(1, deep[1] + 1)          # away from the gate
    solid = (M[lines, u0:u1] > 0).mean(1)
    free, wall = np.flatnonzero(solid < 0.1), np.flatnonzero(solid > 0.9)
    if not len(free) or not len(wall := wall[wall > free[0]]) or not deep[0] <= wall[0] - free[0] <= deep[1]:
        return []
    v0, v1 = sorted((int(lines[free[0]]), int(lines[wall[0]]) - step))
    v1 += 1
    q = slice(v0 + rim, v1 - rim)
    ends = []
    for lo, hi, out in ((u0 - reach, u0 + 4, -1), (u1 - 4, u1 + reach, 1)):
        both = np.minimum(*(cv2.blur(np.median(P[q, lo:hi], 0).astype(np.float32)[None], (3, 1))[0] for P in (R, K)))
        k = int(both.argmax())
        if both[k] < seen:
            return []
        ends.append(lo + k - out * (clear // 2))
    a, b = ends[0], ends[1] + 1
    on = (M[v0:v1, a:b] == 0) & np.isin(T[v0:v1, a:b], (0, field))
    if b - a < u1 - u0 - 8 or on.mean() < 0.8:
        return []
    box = (a, v0, b, v1)
    return [(box[:2], on, box) if axis == 0 else (box[1::-1], on.T, (box[1], box[0], box[3], box[2]))]


def _clipped(region, axis, lo, hi):
    """The part along the gate. Nothing is known of how far the strip goes on beside it."""
    (cx, cy), mask, _ = region
    mask = mask.copy()
    q = mask if axis == 1 else mask.T
    c = cy if axis == 1 else cx
    q[:max(lo - c, 0)] = False
    q[max(hi - c, 0):] = False
    ys, xs = np.nonzero(mask)
    return (cx, cy), mask, (int(xs.min()) + cx, int(ys.min()) + cy, int(xs.max()) + cx + 1, int(ys.max()) + cy + 1)


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _patch(region, shape, around):
    """Window around a region, and the region in it."""
    (cx, cy), mask, (x0, y0, x1, y1) = region
    a, b = max(x0 - around, 0), max(y0 - around, 0)
    q = slice(b, min(y1 + around, shape[0])), slice(a, min(x1 + around, shape[1]))
    out = np.zeros((q[0].stop - b, q[1].stop - a), np.uint8)
    ys, xs = np.nonzero(mask)
    out[ys + cy - b, xs + cx - a] = 1
    return q, out


def _has_bar(region, metal, *, around=60, near=5, area=(120, 3000)):
    """Does a lone bar of metal lie at the region? It touches no other metal, so it must touch what lies below it."""
    q, on = _patch(region, metal.shape, around)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(metal[q], connectivity=4)
    rim = np.unique(np.r_[lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]])                 # goes on outside the window
    hit = np.unique(lbl[cv2.dilate(on, np.ones((2 * near + 1, 2 * near + 1), np.uint8)) > 0])
    return any(i and i not in rim and area[0] <= st[i, 4] <= area[1] for i in hit)


def _beside_strip(region, tiles, same, metal, *, near=13, least=10):
    """Does a strip of the same kind lie right across an outline? An outline parts a strip from field, never from another strip."""
    q, on = _patch(region, tiles.shape, near + 2)
    strip, free = same[tiles[q]], metal[q] == 0
    for k in range(4):
        r, s, f = (np.rot90(v, k) for v in (on > 0, strip, free))
        got = np.zeros(r.shape[1], bool)
        for j in range(3, near):
            got |= (r[:-j] & s[j:] & np.logical_and.reduce([f[i:i - j if i < j else None] for i in range(j + 1)])).any(0)
        if got.sum() >= least:
            return True
    return False


def _cut(seg, metal, found, *, conf=0.6, text=None):
    tiles, stats, post, out = seg.tiles.copy(), [seg.stats], [seg.post], []
    n = len(seg.stats)
    for c, chain in found:
        ids = []
        for region in chain:
            box = region[2]
            q, mask = _patch(region, tiles.shape, 8)
            mask = mask > 0
            rim = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            w = tiles[q]
            w[rim & np.isin(w, np.flatnonzero(seg.label == FACING[c]))] = 0
            w[mask] = n
            stats.append(np.array([[box[0], box[1], box[2] - box[0], box[3] - box[1], int(mask.sum())]], seg.stats.dtype))
            p = np.full((1, 4), (1 - conf) / 3, seg.post.dtype)
            p[0, c] = conf
            post.append(p)
            ids.append(n)
            n += 1
        b = np.array([v[2] for v in chain])
        out.append(((*map(int, b[:, :2].min(0)), *map(int, b[:, 2:].max(0))), np.array(ids),
                    text or f"a strip goes on below a wire into {len(chain)} regions whose outline is too faint to be found without that hint"))
    doubt = np.r_[seg.doubt, np.zeros(n - len(seg.doubt), seg.doubt.dtype)] if seg.doubt.dtype == bool and len(seg.doubt) == len(seg.stats) else seg.doubt
    return replace(seg, tiles=tiles, stats=np.vstack(stats), post=np.vstack(post), runs=find_runs(tiles, metal), doubt=doubt), out

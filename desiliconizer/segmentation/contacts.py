"""Contact detection on thin metal lines.

A round contact cut under a metal line shows up as a ring: walking along the line
there are two dark dips a contact-diameter apart with a bright centre.  Seams of
buried outlines are single dips, or pairs much further apart, so the spacing test
separates them without any learned template.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree


def _offsets(lo, hi, side):
    k = np.zeros((1, 2 * hi + 1), np.uint8)
    if side < 0:
        k[0, : hi - lo + 1] = 1
    elif side > 0:
        k[0, hi + lo:] = 1
    else:
        k[0, hi - lo: hi + lo + 1] = 1
    return k


def _ring_h(ridge, inner, outer):
    """Ring response along x: both flanks dark, centre clean."""
    r = cv2.blur(ridge, (1, 5))
    # cv2.dilate reflects the kernel, but both flanks are needed so order is irrelevant
    a = cv2.dilate(r, _offsets(inner, outer, -1))
    b = cv2.dilate(r, _offsets(inner, outer, 1))
    c = cv2.dilate(r, _offsets(2, outer, 0))
    return cv2.subtract(cv2.min(a, b), c)


def ring_contacts(metal, ridge, *, inner=6, outer=9, core_px=4, thr=20, nms=33, max_halfwidth=11):
    """Return rows (x, y, strength, axis) of ring-shaped contacts; axis 0 = along x."""
    dt = cv2.distanceTransform(metal, cv2.DIST_L2, 5)
    thin = cv2.dilate(dt, np.ones((13, 13), np.uint8)) <= max_halfwidth
    core = (dt >= core_px) & thin
    with ThreadPoolExecutor(2) as ex:
        fh = ex.submit(_ring_h, ridge, inner, outer)
        fv = ex.submit(lambda: _ring_h(cv2.transpose(ridge), inner, outer))
        h, v = fh.result(), cv2.transpose(fv.result())
    # The flanks must lie on the line itself: demand metal further along the same axis,
    # otherwise the line's own borders pass for a pair of dips.
    c8 = core.astype(np.uint8)
    k = _offsets(outer + 3, outer + 6, -1) | _offsets(outer + 3, outer + 6, 1)
    h = np.where(core & (cv2.dilate(c8, k) > 0), h, 0)
    v = np.where(core & (cv2.dilate(c8, k.T) > 0), v, 0)
    s = np.maximum(h, v).astype(np.uint8)
    peak = (s >= thr) & (s == cv2.dilate(s, np.ones((nms, nms), np.uint8)))
    n, _, _, cen = cv2.connectedComponentsWithStats(peak.astype(np.uint8), connectivity=8)
    c = np.round(cen[1:]).astype(int)
    if not len(c):
        return np.zeros((0, 4), int)
    x, y = c[:, 0], c[:, 1]
    return np.c_[x, y, s[y, x], (v[y, x] > h[y, x]).astype(int)]


def off_bars(rings, metal, *, longest=70, thin=17, longer=300):
    """Drop the contacts on lone bars of metal: short ones, and longer ones too thin for a gate.

    Such a bar straps a source to the body next to it, so some of its contacts touch no diffusion.
    """
    if not len(rings):
        return rings
    _, ml, st, _ = cv2.connectedComponentsWithStats((metal > 0).astype(np.uint8), connectivity=4)
    size = st[ml[rings[:, 1].astype(int), rings[:, 0].astype(int)], 2:4]
    return rings[(size.max(1) > longest) & ((size.min(1) > thin) | (size.max(1) > longer))]


def confirmed(rings, *others, near=8):
    """The rings that one of the other lists has at the same place."""
    there = np.vstack([np.asarray(q, float).reshape(len(q), -1)[:, :2] for q in others if q is not None and len(q)] or [np.zeros((0, 2))])
    if not len(rings) or not len(there):
        return rings[:0]
    return rings[cKDTree(there).query(rings[:, :2])[0] <= near]


def not_outlines(rings, metal, outline, *, limit=8.0, reach=(7, 15)):
    """Keep the rings whose dark flanks end with the metal.

    The outline of a diffusion next to that of a well makes two dips as well, but these lines
    run on beside the wire. ``outline`` is the outline response around the metal.
    """
    if not len(rings):
        return rings
    dt = cv2.distanceTransform(metal, cv2.DIST_L2, 5)
    keep = np.zeros(len(rings), bool)
    for i, (x, y, _, ax) in enumerate(rings):
        A = outline if ax == 0 else outline.T
        u, v = (int(x), int(y)) if ax == 0 else (int(y), int(x))
        half, flank = int(np.ceil(dt[y, x])), []
        for c in (slice(max(u - 10, 0), max(u - 4, 1)), slice(u + 5, u + 11)):
            on = 0.0
            for q in (slice(max(v - half - reach[1] + 1, 0), max(v - half - reach[0] + 1, 1)), slice(v + half + reach[0], v + half + reach[1])):
                w = A[q, c]
                if w.size:                                   # unbroken, so take a low quantile along the line
                    on = max(on, float(np.quantile(cv2.blur(w.astype(np.float32), (3, 1)), 0.2, axis=0).max()))
            flank.append(on)
        keep[i] = min(flank) < limit
    return rings[keep]


def _window_ends(metal, ridge, *, narrow=22, wide=64, thr=5.0, share=0.75, near=5):
    """Lines across horizontal metal, as (x, y0, y1, bulge to the right, strength, misfit, strength beside the metal)."""
    h, w = metal.shape
    d = np.diff(np.pad(metal, ((1, 1), (0, 0))).astype(np.int8), axis=0).T
    (x, y0), (_, y1) = np.nonzero(d == 1), np.nonzero(d == -1)
    ok = (y1 - y0 >= narrow) & (y1 - y0 <= wide)
    x, y0, y1 = x[ok], y0[ok], y1[ok]
    hit = np.vstack([np.zeros((1, w), np.int32), np.cumsum(cv2.dilate(ridge, np.ones((1, 2 * near + 1), np.uint8)) >= thr, 0, dtype=np.int32)])
    ok = (hit[y1 - 5, x] - hit[y0 + 5, x]) >= share * (y1 - y0 - 10)
    rows = np.c_[(y0 + 3) // 6, x, y0, y1][ok]
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    out = []
    for g in np.split(rows, np.flatnonzero((np.diff(rows[:, 0]) != 0) | (np.diff(rows[:, 1]) > 2)) + 1) if len(rows) else ():
        a, b = max(int(g[0, 1]) - 2, 0), min(int(g[-1, 1]) + 3, w)
        if b - a > 35:
            continue
        top, end = int(np.median(g[:, 2])), int(np.median(g[:, 3]))
        q = ridge[top + 4:end - 4, a:b].astype(float)
        col, val = q.argmax(1), q.max(1)
        good = val >= thr
        if good.mean() < share:
            continue
        t = np.linspace(-1, 1, len(col))
        c = np.polyfit(t[good], col[good], 2, w=np.minimum(val[good], 20))
        xc, off = int(round(a + c[2])), 0.0
        if not 0 <= xc < w:
            continue
        for r in (np.arange(max(top - 15, 0), max(top - 4, 0)), np.arange(min(end + 4, h), min(end + 15, h))):
            r = r[metal[r, xc] == 0]
            if len(r) < 3:
                continue
            k = min(xc, 16)
            v = ridge[r][:, xc - k:xc + 17].astype(float)
            side = np.maximum(np.median(v[:, :max(k - 6, 1)], 1), np.median(v[:, k + 7:], 1)) if v.shape[1] > k + 8 else 0.0
            off = max(off, float(np.median(v[:, max(k - 4, 0):k + 5].max(1) - side)))
        out.append((a + c[2], top, end, -c[0], val[good].mean(), np.abs(np.polyval(c, t[good]) - col[good]).mean(), off))
    return sorted(out)


def _windows_h(metal, ridge, *, shortest=36, longest=520, bulge=0.7, misfit=1.6, beside=5.0, inner=0.5):
    # Dirt beside the metal gives a line too, but a weak one against the end of a window.
    lines = _window_ends(metal, ridge)
    ends = [e for e in lines if e[5] < misfit and e[6] < max(min(beside, 0.45 * e[4]), 0.2 * e[4])]
    out = []
    for i, a in enumerate(ends):
        b = next((q for q in ends[i + 1:] if abs(q[1] - a[1]) <= 4 and abs(q[2] - a[2]) <= 4 and q[0] - a[0] > 12), None)
        if b is None or not shortest <= b[0] - a[0] <= longest or b[3] - a[3] < bulge:
            continue
        # Another line in between: an end that was not recognised, or the edge of a strip that passes below.
        if any(a[0] + 12 < q[0] < b[0] - 12 and abs(q[1] - a[1]) <= 4 and abs(q[2] - a[2]) <= 4 and q[4] > inner * min(a[4], b[4]) for q in lines):
            continue
        x0, x1, mid = int(a[0]), int(b[0]), (a[1] + a[2]) // 2
        if metal[mid - 4:mid + 5, x0:x1].mean() > 0.98:
            out.append((x0, a[1], x1, a[2]))
    return out


def long_windows(metal, ridge):
    """Contact windows as long as a stretch of a broad line: rows (x0, y0, x1, y1, axis), axis 0 = along x.

    Each end shows as a line across the metal that bulges outwards and stops at the metal's edge.
    The outline of a diffusion or well below the metal is straight and goes on beside it.
    """
    metal = (metal > 0).astype(np.uint8)
    with ThreadPoolExecutor(2) as ex:
        h = ex.submit(_windows_h, metal, ridge)
        v = ex.submit(_windows_h, np.ascontiguousarray(metal.T), np.ascontiguousarray(ridge.T))
        rows = [(*q, 0) for q in h.result()] + [(q[1], q[0], q[3], q[2], 1) for q in v.result()]
    return np.array(rows, int).reshape(-1, 5)



def _edge_windows_h(metal, marks, *, depth=(8, 18), shortest=30, thr=8.0, close=5.0, share=0.75):
    """Windows open to a lower edge of the metal: rows (x0, y0, x1, y1), y1 the last row of metal."""
    h, w = metal.shape
    lo, hi = depth
    pad = np.pad(metal, ((0, 1), (0, 0)))
    ey, ex = np.nonzero((metal > 0) & (pad[1:] == 0))
    ok = (ey >= hi + 6) & (ey < h - 16) & (ex > 12) & (ex < w - 12)
    ey, ex = ey[ok], ex[ok]
    ds = np.arange(lo, hi + 1)
    v = marks[ey[:, None] - ds, ex[:, None]]
    solid = np.stack([metal[ey - k, ex] for k in range(0, hi + 6, 3)]).cumprod(0).sum(0) * 3      # metal without a break above the edge
    k = v.argmax(1)
    d, val = ds[k], v.max(1)
    ok = (val >= thr) & (d > lo) & (d < hi) & (solid >= d + 5)
    x, y, d, val = ex[ok], ey[ok], d[ok], val[ok]
    out, used, at = [], set(), {}
    for i, c in enumerate(x.tolist()):
        at.setdefault(c, []).append(i)
    for i in np.argsort(x, kind="stable"):                   # follow the line from its left end
        if i in used:
            continue
        run = [int(i)]
        while True:
            j = run[-1]
            nxt = [q for g in (1, 2, 3) for q in at.get(int(x[j]) + g, ()) if q not in used and abs(int(y[q]) - int(y[j])) <= 1 and abs(int(d[q]) - int(d[j])) <= 2]
            if not nxt:
                break
            run.append(nxt[0])
        used.update(run)
        a, b = int(x[run[0]]), int(x[run[-1]])
        if b - a < shortest:
            continue
        out.append((a, b, int(np.median(y[run])), int(np.median(d[run])), float(np.median(val[run]))))
    rows = []
    for a, b, e, dep, st in out:
        ends = []
        for c, sg in ((a, -1), (b, 1)):
            q = marks[e - dep + 4:e - 3, max(c - 5, 0):c + 6].astype(float)
            if not q.size:
                ends.append((0.0, 0.0))
                continue
            col = max(c - 5, 0) + int(np.median(q.argmax(1)))
            here = float(np.quantile(q.max(1), 1 - share))
            r = marks[e + 5:e + 15, max(col - 12, 0):col + 13].astype(float)
            side = np.maximum(np.median(r[:, :8], 1), np.median(r[:, -8:], 1))
            free = metal[e + 5:e + 15, col] == 0
            on = float(np.quantile((r[:, 8:17].max(1) - side)[free], 0.3)) if free.sum() >= 5 else 0.0
            ends.append((here, on))
        if min(q[0] for q in ends) >= close and max(q[0] for q in ends) >= thr and all(on < 0.45 * here for here, on in ends):
            rows.append((a, e - dep, b, e))
    return rows


def edge_windows(metal, marks):
    """Contact windows along the edge of broad metal: rows (x0, y0, x1, y1, side), side 0..3 = open below, right, above, left.

    Next to a strip of diffusion a supply line has windows that reach out to its edge. Three sides
    show in the metal: one along the edge, some way in, and two short ones that end at it.
    """
    metal = (metal > 0).astype(np.uint8)
    h, w = metal.shape

    def one(k):
        q = _edge_windows_h(np.ascontiguousarray(np.rot90(metal, -k)), np.ascontiguousarray(np.rot90(marks, -k)))
        back = {0: lambda a, b, c, d: (a, b, c, d), 1: lambda a, b, c, d: (b, h - 1 - c, d, h - 1 - a),
                2: lambda a, b, c, d: (w - 1 - c, h - 1 - d, w - 1 - a, h - 1 - b), 3: lambda a, b, c, d: (w - 1 - d, a, w - 1 - b, c)}[k]
        return [(*back(*r), k) for r in q]
    with ThreadPoolExecutor(4) as ex:
        rows = [r for q in ex.map(one, range(4)) for r in q]
    return np.array(rows, int).reshape(-1, 5)


def past_edge(windows, tiles, *, reach=(3, 15)):
    """For every window of ``edge_windows`` the regions beside its open side, one entry per pixel of its length."""
    out = []
    lo, hi = reach
    for x0, y0, x1, y1, side in windows.tolist():
        if side in (0, 2):
            q = tiles[y1 + lo:y1 + hi, x0:x1 + 1] if side == 0 else tiles[max(y0 - hi + 1, 0):max(y0 - lo + 1, 0), x0:x1 + 1][::-1]
        else:
            q = tiles[y0:y1 + 1, x1 + lo:x1 + hi].T if side == 1 else tiles[y0:y1 + 1, max(x0 - hi + 1, 0):max(x0 - lo + 1, 0)].T[::-1]
        first = (q > 0).argmax(0) if len(q) else np.zeros(0, int)
        t = q[first, np.arange(q.shape[1])] if len(q) else first
        out.append(t[t > 0])
    return out


def _slots_h(metal, marks, *, widths=(8, 21), thr=10.0, bow=0.8, span=(18, 420), beside=0.5):
    """Slots in thin horizontal wires: rows (x0, y, x1, strength of the weaker end)."""
    h, w = metal.shape
    d = np.diff(np.pad(metal, ((1, 1), (0, 0))).astype(np.int8), axis=0).T
    (x, y0), (_, y1) = np.nonzero(d == 1), np.nonzero(d == -1)
    ok = (y1 - y0 >= widths[0]) & (y1 - y0 <= widths[1]) & (x > 12) & (x < w - 12) & (y0 > 16) & (y1 < h - 16)
    x, mid = x[ok], (y0[ok] + y1[ok] - 1) // 2
    core = np.stack([marks[mid + k, x] for k in (-1, 0, 1)]).astype(np.float32).mean(0)
    # A line across the wire is a peak along it.
    here = np.zeros((h, w), np.float32)
    here[mid, x] = core
    wide = cv2.dilate(here, np.ones((3, 9), np.uint8))
    top = (core >= thr) & (core >= wide[mid, x])
    ends = []
    for c, m, v in sorted(zip(x[top].tolist(), mid[top].tolist(), core[top].tolist())):
        if ends and c - ends[-1][0] <= 6 and abs(m - ends[-1][1]) <= 3:
            continue
        q = marks[m - 6:m + 7, c - 6:c + 7].astype(float)
        at = (q * np.arange(-6, 7)).sum(1) / np.maximum(q.sum(1), 1)
        curve = float(np.median(at[5:8]) - (np.median(at[1:3]) + np.median(at[10:12])) / 2)
        out = [marks[r, max(c - 5, 0):c + 6].astype(float) for r in (*range(m - 16, m - 11), *range(m + 12, m + 17)) if metal[r, c] == 0]
        on = float(np.median([r.max() - min(r[0], r[-1]) for r in out])) if out else 0.0
        ends.append((c, m, v, curve, on))
    rows = []
    for a, b in ((a, b) for i, a in enumerate(ends) for b in [next((q for q in ends[i + 1:] if abs(q[1] - a[1]) <= 3), None)] if b):
        if a[3] > -bow or b[3] < bow or not span[0] <= b[0] - a[0] <= span[1] or max(a[4] / a[2], b[4] / b[2]) > beside:
            continue
        if metal[(a[1] + b[1]) // 2, a[0]:b[0]].all():
            rows.append((a[0], (a[1] + b[1]) // 2, b[0], min(a[2], b[2])))
    return rows


def slots(metal, marks):
    """Long contacts in thin wires: rows (x0, y0, x1, y1, strength), the ends of the middle line.

    Both ends show as arcs across the wire that bulge outwards. What crosses below is straight and
    can be seen to go on beside the wire.
    """
    metal = (metal > 0).astype(np.uint8)
    with ThreadPoolExecutor(2) as ex:
        a, b = ex.submit(_slots_h, metal, marks), ex.submit(_slots_h, np.ascontiguousarray(metal.T), np.ascontiguousarray(marks.T))
        rows = [(x0, y, x1, y, int(v)) for x0, y, x1, v in a.result()] + [(y, x0, y, x1, int(v)) for x0, y, x1, v in b.result()]
    return np.array(rows, int).reshape(-1, 5)


def _shift(a, dx, dy):
    """``a`` moved so that every pixel holds what lies (dx, dy) from it; zero beyond the image."""
    h, w = a.shape
    out = np.zeros_like(a)
    out[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)] = a[max(dy, 0):h - max(-dy, 0), max(dx, 0):w - max(-dx, 0)]
    return out


def closed_rings(metal, marks, *, thr=6, nms=15, small=8):
    """Round contacts of any metal shape: rows (x, y, radius, strength).

    The rim is closed: seen from the centre, it is there in every direction. Part of it may be
    the edge of the wire or its round end, for contacts fill narrow wires. Works at half size.
    Also returns the strength at every pixel of the half-size image, for rings up to radius ``small``.
    """
    h, w = (v // 2 * 2 for v in metal.shape)
    m = marks[:h, :w].reshape(h // 2, 2, w // 2, 2).max((1, 3))
    on = metal[:h:2, :w:2] > 0
    ang = np.arange(16) * np.pi / 8

    def ray(k):
        q = [_shift(m, round(r * np.cos(ang[k])), round(r * np.sin(ang[k]))) for r in (2, 3, 4, 5, 6)]
        return [cv2.max(cv2.max(q[j], q[j + 1]), q[j + 2]) for j in range(3)]

    with ThreadPoolExecutor(8) as ex:
        rays = list(ex.map(ray, range(16)))

    def rim(j):
        low = None
        for k in range(16):                                  # median of three neighbours: a small break is no gap
            a, b, c = rays[k - 1][j], rays[k][j], rays[(k + 1) % 16][j]
            v = cv2.max(cv2.min(a, b), cv2.min(cv2.max(a, b), c))
            low = v if low is None else cv2.min(low, v)
        return low

    with ThreadPoolExecutor(3) as ex:
        rims = np.stack(list(ex.map(rim, range(3))))
    s, r = rims.max(0), rims.argmax(0)
    s = np.where(on & (cv2.blur(m, (3, 3)) < 0.5 * s), s, 0).astype(np.uint8)
    peak = (s >= thr) & (s == cv2.dilate(s, np.ones((nms, nms), np.uint8)))
    n, _, _, cen = cv2.connectedComponentsWithStats(peak.astype(np.uint8), connectivity=8)
    c = np.round(cen[1:]).astype(int)
    x, y = c[:, 0], c[:, 1]
    rows = np.c_[2 * x, 2 * y, 2 * (r[y, x] + 3), s[y, x]] if len(c) else np.zeros((0, 4), int)
    return rows, np.where(on, rims[:small // 2 - 2].max(0), 0).astype(np.uint8)


@dataclass
class Seen:
    """What a photo that shows the metal tells about contacts."""
    rows: np.ndarray         # x, y, radius, strength of the contacts beyond doubt
    rim: np.ndarray          # how closed a ring is round each pixel, half size
    marks: np.ndarray
    metal: np.ndarray
    both: np.ndarray = None  # as ``rows``: rings that both photos have, contacts if diffusion lies beside them

    def ring(self, box):
        """Radius of the widest ring round a place in ``box``, 0 if there is none."""
        q = self.rim[box[1] // 2:box[3] // 2 + 1, box[0] // 2:box[2] // 2 + 1]
        return int(q.max()) if q.size else 0

    def shows(self, boxes, *, ring=6, least=8, share=0.7):
        """Can contacts of a kind be seen here at all? ``boxes`` are places that surely have one."""
        return len(boxes) >= least and float(np.mean([self.ring(b) >= ring for b in boxes])) >= share

    def nothing(self, box, axis, *, ring=6, arc=5):
        """Is the metal plain where it crosses the diffusion along ``axis`` in ``box``?

        This proves that there is no contact only if the photo ``shows`` that kind of contact.
        """
        if self.ring(box) >= ring:
            return False
        a = arcs_at(self.marks, self.metal, box, axis)
        return a < arc if a is not None else self.ring(box) < ring - 1 and plain_wire(self.marks, self.metal, box, axis)

    def no_rim(self, box, axis, *, arc=5):
        """Is there no rim of a contact on this very wire? Unlike ``nothing``, contacts of the next wire do not matter."""
        a = arcs_at(self.marks, self.metal, box, axis)
        return a is not None and a < arc or plain_wire(self.marks, self.metal, box, axis)


def wire_tips(metal, *, widest=21, body=30, whole=0.97, bitten=0.93):
    """Places where a wire ends: rows (axis, side, u0, u1, v).

    ``axis`` 0 is a wire that runs up and down. It covers u0..u1 across, v is its last pixel and
    ``side`` the direction in which it ends. The dark rim of a contact may bite into the wire for a
    few pixels (``bitten``); its width is the median over a stretch behind the end then.
    """
    out = []
    for ax in (0, 1):
        M = (metal > 0).astype(np.uint8) if ax == 0 else (metal.T > 0).astype(np.uint8)

        def width(A, v, c):
            c0 = max(c - widest, 0)
            gap = np.flatnonzero(A[v, c0:c + widest + 1] == 0) + c0
            a, b = gap[gap < c], gap[gap > c]
            return (int(a[-1]) + 1, int(b[0])) if A[v, c] and len(a) and len(b) else None

        for sg in (1, -1):
            A = M[::sg]
            e = np.zeros_like(A)
            e[1:] = (A[1:] == 0) & (A[:-1] == 1)
            st = cv2.connectedComponentsWithStats(cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8)), connectivity=8)[2]
            for x, y, w, h, _ in st[1:]:
                v, c = y + h - 2, x + w // 2
                if not 4 <= w <= widest or h > 9 or v < body + 4:
                    continue
                full = A[v - body:v - 2, c - 1:c + 2].mean()
                q = width(A, v - 12, c) if full >= whole else None
                if q is None or not 7 <= q[1] - q[0] <= widest:
                    ends = [k for k in (width(A, r, c) for r in range(v - 18, v - 7)) if k] if full >= bitten else []
                    q = tuple(int(k) for k in np.median(ends, 0)) if len(ends) >= 6 else None
                if q and 7 <= q[1] - q[0] <= widest:
                    out.append((ax, sg, *q, int(v if sg > 0 else len(A) - 1 - v)))
    return out


def enclosed_tips(metal, tiles, *, thin=17, back=(6, 12, 18), most=13):
    """Ends of thin wires and the regions met left, right and in front: rows (x, y, left, right, front), 0 for none.

    A wire too thin for a gate that ends between two pieces of one diffusion lies on that diffusion.
    Regions are cut back at corners, so each side is looked for a little further back as well.
    """
    out = []
    for ax, sg, a, b, v in wire_tips(metal, widest=thin):
        M, T = (metal, tiles) if ax == 0 else (metal.T, tiles.T)
        u = (a + b) // 2
        if not M[v - sg * back[0], u]:
            continue

        def meet(k0, dr, dc):
            y, x, k = v - sg * k0, u, 0
            while 0 <= y < len(M) and 0 <= x < M.shape[1] and M[y, x] and k < 40:
                y, x, k = y + dr, x + dc, k + 1
            for _ in range(most):
                if not (0 <= y < len(M) and 0 <= x < M.shape[1]) or M[y, x]:
                    return 0
                if T[y, x]:
                    return int(T[y, x])
                y, x = y + dr, x + dc
            return 0
        sides = [next((t for t in (meet(k, 0, dc) for k in back) if t), 0) for dc in (-1, 1)]
        r = v - sg * back[0]
        out.append(((u, r) if ax == 0 else (r, u)) + (*sides, meet(back[0], sg, 0)))
    return out


def flush_ends(metal, tiles, marks, *, thin=17, wide=(14, 32), beyond=1, line=8.0, edge=20.0):
    """Ends of thin wires that lie right at the far edge of a strip with nothing seen of a contact: rows (x, y).

    A contact needs diffusion all round, so where a wire ends in one, the strip goes on for some pixels beyond the
    metal. A wire that ends flush with the strip has only crossed it, unless the window is as wide as the strip:
    then its rim makes the edge of the strip dark on the wire.
    """
    out, soft = [], marks.astype(np.float32)
    for ax, sg, a, b, v in wire_tips(metal, widest=thin):
        T, A, M = (tiles, soft, metal) if ax == 0 else (tiles.T, soft.T, metal.T)
        rows = v - sg * np.arange(-6, wide[1] + 9)           # from 6 px beyond the end back along the wire
        if rows.min() < 2 or rows.max() >= len(T) - 2 or a < 16 or b + 16 > T.shape[1]:
            continue
        if (M[rows[:5], a:b] > 0).mean() > 0.2:              # no end: it widens to a plate there
            continue
        for c in (slice(a - 16, a - 8), slice(b + 9, b + 17)):
            beside, free = T[rows][:, c], (M[rows][:, c] == 0)
            first = beside[8:16][free[8:16]]
            first = first[first > 0]
            if not len(first):
                continue
            t = int(np.bincount(first).argmax())
            on = np.flatnonzero((beside == t).mean(1) > 0.5)
            # The last row of the region counts, also if the metal of a neighbour hides what follows
            start, n = int(on[0]) - 6 if len(on) else -9, int(on[-1]) - 6 if len(on) else 0
            if start < -beyond or not wide[0] - 4 <= n <= wide[1] - 4:
                continue
            p = np.quantile(np.max([A[rows[6:] + d][:, a + 4:max(b - 4, a + 7)] for d in (-1, 0, 1)], axis=0), 0.25, axis=1)
            if p[7:n].max(initial=0.0) < line and p[n:n + 8].max(initial=0.0) < edge:
                out.append(((a + b) // 2, v) if ax == 0 else (v, (a + b) // 2))
                break
    return out


def _peaks(p, least, *, apart=5):
    """Places of the highest values of ``p``, strongest first, none next to a stronger one."""
    out = []
    for i in np.argsort(-p, kind="stable"):
        if p[i] < least:
            break
        if p[i] == p[max(i - apart, 0):i + apart + 1].max() and all(abs(i - k) > apart for k in out):
            out.append(int(i))
    return out


def tip_contacts(metal, marks, *, strength=7, thin=17, near=(8, 14), far=23):
    """Contacts at the end of a wire: rows x, y, radius, strength.

    The wire's end hides one side of the rim, so no ring closes there. The other side is an arc
    across the wire a little way back. The outline of a diffusion goes on beside the metal, the arc
    does not. Wires up to ``thin`` pixels are no gates, so the arc may lie closer to their end.
    """
    out, nears = [], near
    for ax, sg, a, b, v in wire_tips(metal):
        near = nears[b - a > thin]
        M, A = (metal, marks) if ax == 0 else (metal.T, marks.T)
        rows = v - sg * np.arange(near - 1, far + 2)
        if rows.min() < 13 or rows.max() >= len(A) - 13:
            continue
        mid = slice(a + 4, max(b - 4, a + 7))
        p = np.quantile(np.max([A[rows + d][:, mid] for d in range(-2, 3)], axis=0), 0.25, axis=1)
        u = (a + b) // 2
        for i in _peaks(p, strength):              # the strongest may be the edge of the strip; then the next one
            if not near <= near - 1 + i <= far:
                continue
            r, on = rows[i], 0.0
            for c0, c1 in ((a - 11, a - 3), (b + 3, b + 11)):
                if c0 < 0 or c1 > A.shape[1] or (M[r - 10:r + 11, c0:c1] > 0).mean() > 0.3:
                    continue
                w = A[r - 10:r + 11, c0:c1].astype(np.float32)
                on = max(on, float(np.quantile(w[6:15].max(0) - np.maximum(np.median(w[:6], 0), np.median(w[-6:], 0)), 0.3)))
            if on < max(0.35 * p[i], 2.5):
                w = int(v + r) // 2
                out.append((u, w, (near - 1 + i) // 2, float(p[i])) if ax == 0 else (w, u, (near - 1 + i) // 2, float(p[i])))
                break
    return np.array(out, float).reshape(-1, 4)


def seen_contacts(metal, marks, ridge=None, *, radius=8, strength=12):
    """Contacts beyond doubt in a photo that shows the metal, see ``Seen``.

    Small closed rings with a side that stops at the metal's edge, and arcs at wire ends. By eye
    95 % of the rings are contacts; long windows and faint rings are missing (docs/BENCHMARKS.md).
    At the corner of a wire no side stops at an edge. There the first photo, ``ridge``, has to show the
    ring as well; outlines that cross can still look like that, but not where all around is diffusion.
    """
    metal = (metal > 0).astype(np.uint8)
    c, rim = closed_rings(metal, marks)
    c = c[(c[:, 2] <= radius) & (c[:, 3] >= strength)]
    ok = (rim_sides(metal, marks, c)[:, 1] >= 1) & ~run_on(metal, marks, c) if len(c) else np.zeros(0, bool)
    c, both = c[ok], confirmed(c[~ok], ring_contacts(metal, ridge), near=6) if ridge is not None else c[:0]
    t = tip_contacts(metal, marks)
    if len(t) and len(c):
        t = t[np.abs(t[:, None, :2] - c[None, :, :2]).max(2).min(1) > 14]
    c = np.vstack([c, np.round(t).astype(c.dtype)]) if len(t) else c
    long = [(x, y, radius, v) for x0, y0, x1, y1, v in slots(metal, marks).tolist() for x, y in _within(x0, y0, x1, y1, radius + 2)]
    if long:
        long = np.array(long, c.dtype).reshape(-1, 4)
        c = np.vstack([c, long[~_close(long, c, 14)]])
    return Seen(c, rim, marks, metal, both)


def _close(a, b, most):
    """Which rows of ``a`` have a row of ``b`` at the same place?"""
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    return cKDTree(b[:, :2]).query(a[:, :2], p=np.inf)[0] <= most


def _within(x0, y0, x1, y1, inset):
    """Two places in a slot, a little way from its ends, or its middle if it is short."""
    long = max(x1 - x0, y1 - y0)
    if long < 3 * inset:
        return [((x0 + x1) // 2, (y0 + y1) // 2)]
    dx, dy = (inset, 0) if x1 > x0 else (0, inset)
    return [(x0 + dx, y0 + dy), (x1 - dx, y1 - dy)]


def beside(contacts, metal, tiles, *, along=7, most=24, gap=11, places=False):
    """For every contact the regions right beside the metal, left and right of the wire and past its end.

    The diffusion below a contact is wider than the metal, so one of them must show it. Not
    diagonally: there the next strip may be closer. ``places``: rows (x, y, region) of all contacts instead.
    """
    h, w = tiles.shape
    out = []
    for x, y, r, _ in contacts:
        hit = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = 0
            while k < most and 0 <= y + k * dy < h and 0 <= x + k * dx < w and metal[y + k * dy, x + k * dx]:
                k += 1
            if k >= most or k > r + along:
                continue                                     # along the wire
            for q in range(k, k + gap):
                u, v = x + q * dx, y + q * dy
                if not (0 <= u < w and 0 <= v < h) or metal[v, u]:
                    break
                if tiles[v, u]:
                    hit.append((int(u), int(v), int(tiles[v, u])))
                    break
        out.append(hit)
    return [q for hit in out for q in hit] if places else [sorted({t for _, _, t in hit}) for hit in out]


def run_on(metal, marks, rings, *, far=14, share=0.5):
    """Is a side of the ring part of a line that goes on straight below the metal?

    The rim of a contact bends. The edge of a well that runs along a wire makes, with the edge of
    the wire, two lines that look closed over a short piece. So do the sides of a long window.
    """
    dt = cv2.distanceTransform(metal, cv2.DIST_L2, 3)
    out = np.zeros(len(rings), bool)
    for A, D, u, v in ((marks, dt, rings[:, 0], rings[:, 1]), (marks.T, dt.T, rings[:, 1], rings[:, 0])):
        h, w = A.shape
        for i, (x, y, r) in enumerate(zip(u.tolist(), v.tolist(), rings[:, 2].tolist())):
            for c in (x - r, x + r):
                if not 7 <= c < w - 7:
                    continue
                here = A[max(y - r + 1, 0):y + r, c - 3:c + 4].max(1).min()
                for d in (-1, 1):
                    k = y + d * np.arange(r + 5, r + 5 + far)
                    if k.min() < 0 or k.max() >= h or (D[k, c] < 3).any():
                        continue
                    beside_ = np.median(np.minimum(A[k, c - 7], A[k, c + 7]))
                    on = np.quantile(A[k][:, c - 3:c + 4].max(1), 0.1)
                    out[i] |= on - beside_ > share * max(float(here), 2.0)
    return out


def arcs_at(marks, metal, box, axis, *, margin=4, gap=9):
    """Strength of the weaker of two lines across the wire inside the diffusion it crosses, or None if too small to tell.

    ``axis`` is that of the diffusion. Its own outlines lie at the ends of ``box``; ``margin`` leaves them out.
    """
    x0, y0, x1, y1 = box if axis == 0 else (box[1], box[0], box[3], box[2])
    A, M = (marks, metal) if axis == 0 else (marks.T, metal.T)
    u0, u1 = x0 + margin, x1 - margin
    if u1 - u0 <= gap + 1:
        return None
    r = np.flatnonzero((M[y0:y1, u0:u1] > 0).mean(1) > 0.95)
    if len(r) < 8:
        return None
    v0, v1 = y0 + r[0] + 4, y0 + r[-1] - 3
    if v1 - v0 < 4:
        v0, v1 = v0 - 1, v1 + 1
    a = max(u0 - 2, 0)
    q = cv2.dilate(np.ascontiguousarray(A[v0:v1, a:u1 + 2]), np.ones((1, 5), np.uint8))        # arcs bend
    p = np.quantile(q, 0.25, axis=0)[u0 - a:][:u1 - u0]
    left, right = np.maximum.accumulate(p), np.maximum.accumulate(p[::-1])[::-1]
    return float(np.minimum(left[:-gap], right[gap:]).max())


def edge_lines(soft, metal, box, axis, *, reach=9, both=False):
    """Strength of the weaker of the two lines at the edges of the strip where a wire crosses it, or None; ``both``: of each.

    ``soft`` are the marks of the photo of the metal, smoothed a little. ``axis`` is that of the strip.
    """
    x0, y0, x1, y1 = box if axis == 0 else (box[1], box[0], box[3], box[2])
    A, M = (soft, metal) if axis == 0 else (soft.T, metal.T)
    r = np.flatnonzero((M[y0:y1, x0:x1] > 0).mean(1) > 0.9)
    if len(r) < 8 or x1 - x0 < 2 * reach or x0 < reach + 3:
        return None
    v0, v1 = y0 + r[0] + 4, y0 + r[-1] - 3
    if v1 - v0 < 4:
        v0, v1 = v0 - 1, v1 + 1
    p = np.median(A[v0:v1, x0 - reach - 3:x1 + reach + 3], axis=0)
    v = float(p[:2 * reach].max()), float(p[-2 * reach:].max())
    return v if both else min(v)


def filled_crossings(marks, metal, crossings, *, widest=24, narrow=24, thin=14, least=15.0, times=1.7, clear=2.2, others=4, off=8, alone=26.0):
    """Contacts as long as the strip is wide: {index: how much their rim stands out}, 0 where that needs no comparison.

    Their rim lies on the outline of the strip, so no line of its own shows. But a rim is much
    stronger than an outline below metal, which the other wires across the same strip show.
    ``crossings`` are rows (box, axis, strip); strip is the same number for all of one strip.
    On strips below ``narrow`` the two edges are close together, so there the rim has to stand out ``clear``ly.
    At ``alone`` it is darker than any plain crossing of this chip (24 at most), also if few wires cross the strip.
    """
    soft, strips = cv2.GaussianBlur(marks.astype(np.float32), (0, 0), 1), {}
    for i, (b, ax, strip) in enumerate(crossings):
        across, along = (b[2] - b[0], b[3] - b[1]) if ax == 0 else (b[3] - b[1], b[2] - b[0])
        if across >= thin and along <= 2 * widest and (v := edge_lines(soft, metal, b, ax, reach=min(9, across // 2))) is not None:
            strips.setdefault((strip, ax), []).append((i, v, (b[0] + b[2]) / 2 if ax == 0 else (b[1] + b[3]) / 2, across))
    out = {}
    for rows in strips.values():
        for i, v, c, n in rows:
            rest = [w for j, w, d, _ in rows if j != i and abs(c - d) <= off]
            if v >= least and len(rest) >= others and v >= (times if n >= narrow else clear) * max(np.median(rest), 5.0):
                out[i] = float(v / max(np.median(rest), 5.0))
            elif v >= alone:
                out[i] = 0.0
    return out


def rims_at_edges(marks, metal, runs, stats, is_diffusion, *, wire=(8, 24), least=16, reach=60):
    """Contact rims on wires that have diffusion on one side only: rows (strength, box, region).

    A strip that ends right behind a wire leaves nothing to be seen on the far side.
    """
    on = is_diffusion[runs.a] != is_diffusion[runs.b]
    out = []
    for i in np.flatnonzero(on & (runs.metal >= wire[0]) & (runs.metal <= wire[1]) & (runs.length >= least) & (runs.e - runs.s <= reach)):
        t, ax = int(runs.a[i] if is_diffusion[runs.a[i]] else runs.b[i]), int(runs.axis[i])
        lo, n = stats[t, ax], stats[t, 2 + ax]               # along the wire: x where it runs from left to right
        p0, p1, s, e = max(int(runs.p0[i]), int(lo)), min(int(runs.p1[i]) + 1, int(lo + n)), int(runs.s[i]), int(runs.e[i]) + 1
        box = (p0, s, p1, e) if ax == 0 else (s, p0, e, p1)
        v = ring_on_wire(marks, metal, box, ax)
        if v > 0:
            out.append((v, box, t))
    return out


def ring_on_wire(marks, metal, box, axis, *, widest=24, apart=(8, 20)):
    """Strength of a contact's rim where a thin wire crosses the strip in ``box``, 0 if there is none.

    The rim shows as two lines across the wire with a calm place between them. An outline below
    the metal goes on beside the wire, the rim does not. By eye every place above 8 is a contact;
    plain crossings stay below 5 (docs/BENCHMARKS.md).
    """
    x0, y0, x1, y1 = box if axis == 0 else (box[1], box[0], box[3], box[2])
    M, A = (metal, marks) if axis == 0 else (metal.T, marks.T)
    e = 21                                                   # room to compare a line with what is left and right of it
    a, b, top = max(x0 - 2, e), min(x1 + 2, M.shape[1] - e), max(y0 - 4, 0)
    if b - a < 18:
        return 0.0
    m = M[top:y1 + 4, a:b] > 0
    n = m.sum(0)
    if n.min() < 7 or n.max() > widest:
        return 0.0
    lo = top + m.argmax(0)
    B = cv2.dilate(np.ascontiguousarray(A[top:y1 + 4, a - 2:b + 2]), np.ones((1, 3), np.uint8))[:, 2:-2]
    p = np.array([np.quantile(B[u - top + 3:u - top + k - 2, i], 0.3) for i, (u, k) in enumerate(zip(lo, n))])
    k = np.arange(a - e, b + e)
    edge = np.clip(k - a, 0, b - a - 1)
    on = np.zeros(b - a)
    for start in (lo[edge] - 12, (lo + n)[edge] + 5):         # beside the metal, on either side
        r = np.clip(start[None, :] + np.arange(7)[:, None], 0, len(A) - 1)
        w = np.median(A[r, k[None, :]], axis=0).astype(np.float32)
        calm = np.median(np.lib.stride_tricks.sliding_window_view(w, 21), axis=1)[e - 10:][:b - a]
        on = np.maximum(on, cv2.dilate(w[None], np.ones((1, 5), np.uint8))[0][e:e + b - a] - calm)
    q = np.where(on >= np.maximum(0.35 * p, 2.5), 0, p)
    best = 0.0
    for d in range(apart[0], min(apart[1] + 1, b - a)):
        for i in np.flatnonzero(np.minimum(q[:-d], q[d:]) > best):
            v = min(q[i], q[i + d])
            if v > best and np.median(p[i + 3:i + d - 2]) < 0.6 * v:
                best = float(v)
    return best


def plain_wire(marks, metal, box, axis, *, ext=12, line=18):
    """Does a thin wire go straight on through ``box`` with nothing drawn across its middle?

    Outlines below the metal leave faint lines there, the rim of a contact a strong one.
    """
    x0, y0, x1, y1 = box if axis == 0 else (box[1], box[0], box[3], box[2])
    M, A = (metal, marks) if axis == 0 else (metal.T, marks.T)
    a, b, top = max(x0 - ext, 0), min(x1 + ext, M.shape[1]), max(y0 - 4, 0)
    m, q = M[top:y1 + 4, a:b] > 0, A[top:y1 + 4, a:b]
    if m.shape[1] < 8:
        return False
    n = m.sum(0)
    mid = (m * np.arange(len(m))[:, None]).sum(0) / np.maximum(n, 1)
    if n.min() < 7 or n.max() > 30 or np.ptp(n) > 9 or np.abs(np.diff(mid)).max() > 2.5:
        return False                                         # an end, a corner or a wide piece
    c, k = np.clip(np.round(mid).astype(int), 1, len(m) - 2), np.arange(b - a)
    return int(np.minimum(np.minimum(q[c - 1, k], q[c, k]), q[c + 1, k]).max()) < line


def rim_sides(metal, marks, rings, *, beyond=(2, 13), wide=12):
    """For every ring, the sides of its rim that lie in the metal: rows (sides, sides that stop there, weakest side).

    The rim of a contact stops at the metal's edge. The outline of a diffusion or a well goes on
    beside the metal: a line there, in every row, darker than the surface left and right of it.
    """
    dt = cv2.distanceTransform(metal, cv2.DIST_L2, 3)
    M2, A2, D2 = (metal, metal.T), (marks, marks.T), (dt, dt.T)
    out = np.zeros((len(rings), 3))
    for i, (x, y, r, _) in enumerate(rings):
        n, stops, low = 0, 0, 255.0
        for ax in (0, 1):
            M, A, D = M2[ax], A2[ax], D2[ax]
            v, u = (y, x) if ax == 0 else (x, y)
            for sg in (-1, 1):
                b = u + sg * (r + 7)
                if not (wide < b < M.shape[1] - wide) or not M[v, b] or D[v, b] < 3:
                    continue                                 # the metal ends here: its edge is the rim
                c, ends = u + sg * r, []
                for d in (-1, 1):
                    e = v
                    while 0 < e < M.shape[0] - 1 and M[e, c] and abs(e - v) < 40:
                        e += d
                    ends.append(e)
                q = A[ends[0] + 4:ends[1] - 3, c - 4:c + 5]
                here = float(np.quantile(q.max(1), 0.25)) if len(q) else 0.0
                on = 0.0
                for e, d in zip(ends, (-1, 1)):
                    k = e + d * np.arange(*beyond)
                    k = k[(k >= 0) & (k < M.shape[0])]
                    k = k[M[k, c] == 0]
                    if len(k) < 5:
                        continue
                    w = A[k][:, c - wide:c + wide + 1].astype(np.float32)
                    side = np.maximum(np.median(w[:, :wide - 4], 1), np.median(w[:, wide + 5:], 1))
                    on = max(on, float(np.quantile(w[:, wide - 4:wide + 5].max(1) - side, 0.3)))
                n += 1
                stops += on < max(0.35 * here, 2.5)
                low = min(low, here)
        out[i] = n, stops, low
    return out

"""Use repeated layout: places whose surroundings look the same should be read the same.

Every site gets a fingerprint of what lies around it (gates and crossings on p+ or n+
strips, by relative position). Sites with nearly equal fingerprints are copies of one
drawn cell, so a noisy measurement can be replaced by the median over all copies.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

GROUPS = ("gate", "cross", "end", "cover")


def fingerprints(sites, lab, *, radius=150, cell=12):
    """Sparse matrices (sharp, blurred), one row per site."""
    c = np.array([((s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2) for s in sites])
    kind = np.array([(0 if s.kind == "gate" else 1) * 2 + (int(lab[s.a]) & 1) for s in sites])
    pairs = cKDTree(c).query_pairs(radius, output_type="ndarray")
    i, j = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    k = int(2 * radius // cell) + 3
    d = (c[j] - c[i] + radius) / cell + 1
    col = lambda gx, gy: (kind[j] * k + gy) * k + gx                          # noqa: E731
    shape = (len(sites), 4 * k * k)
    q = np.round(d).astype(int)
    sharp = sparse.csr_matrix((np.ones(len(i)), (i, col(q[:, 0], q[:, 1]))), shape)
    rows, cols, vals = [], [], []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            g = np.clip(q + (ox, oy), 0, k - 1)
            w = np.clip(1.6 - np.hypot(*(d - g).T), 0, 1)
            rows.append(i), cols.append(col(g[:, 0], g[:, 1])), vals.append(w)
    soft = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape)
    soft.data = np.minimum(soft.data, 1)
    sharp.data[:] = 1
    return sharp, soft


def copies(sites, lab, *, min_sim=0.72, min_around=7, any_kind=False):
    """For every site, indices of the sites in the same position of a repeated cell (itself included)."""
    if len(sites) < 3:
        return [np.array([i]) for i in range(len(sites))]
    sharp, soft = fingerprints(sites, lab)
    n = np.asarray(sharp.sum(1)).ravel()
    s = (sharp @ soft.T).tocoo()
    v = s.data / np.maximum(n[s.row], 1)
    ok = (v > min_sim) & (n[s.row] >= min_around)
    a = sparse.csr_matrix((np.ones(ok.sum(), bool), (s.row[ok], s.col[ok])), (len(sites),) * 2)
    a = a.multiply(a.T).tocsr()                                               # both must agree
    kind = np.array([GROUPS.index(q.kind) if q.kind in GROUPS else 9 for q in sites])
    ax = np.array([q.axis for q in sites])
    cls = np.array([int(lab[q.a]) for q in sites])
    out = []
    for i in range(len(sites)):
        j = np.union1d(a.indices[a.indptr[i]:a.indptr[i + 1]], [i])
        out.append(j[(cls[j] == cls[i]) & (ax[j] == ax[i]) & (any_kind | (kind[j] == kind[i]))])
    return out


def metal_twins(metal, sites, lab, *, window=72, scale=4, shift=16, min_sim=0.9):
    """For every site, the others whose metal looks the same around them: list of index arrays.

    Dirt can move the ends of a site along the metal, so a small shift along it is allowed.
    """
    if len(sites) < 2:
        return [np.zeros(0, int) for _ in sites]
    small = cv2.blur(metal.astype(np.float32), (scale, scale))
    pad = window // 2 + shift + scale
    small = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    box = np.array([s.box for s in sites])
    cx, cy = (box[:, 0] + box[:, 2]) // 2 + pad, (box[:, 1] + box[:, 3]) // 2 + pad
    off = np.arange(-window // 2, window // 2, scale) + scale // 2

    def patches(i, dx, dy):
        p = small[(cy[i, None] + dy + off)[:, :, None], (cx[i, None] + dx + off)[:, None, :]].reshape(len(i), -1)
        p = p - p.mean(1, keepdims=True)
        return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
    group = np.array([s.axis * 8 + int(lab[s.a]) for s in sites])
    out = [np.zeros(0, int) for _ in sites]
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        a, best = patches(i, 0, 0), np.full((len(i), len(i)), -1, np.float32)
        for d in range(-shift, shift + 1, scale):
            best = np.maximum(best, a @ patches(i, *((d, 0) if g < 8 else (0, d))).T)
        np.fill_diagonal(best, -1)
        for k, row in zip(i, best):
            out[k] = i[row > min_sim]
    return out


def pool_median(values, groups, *, min_copies=3):
    """Median over copies where there are enough of them: (pooled values, number of copies)."""
    v = np.asarray(values, float)
    out, n = v.copy(), np.ones(len(v), int)
    for i, g in enumerate(groups):
        if len(g) >= min_copies:
            out[i], n[i] = float(np.median(v[g])), len(g)
    return out, n


def support(points, gates, groups, *, among=None, tol=13, reach=140, min_copies=4):
    """Share of the other cell copies that have an entry of ``points`` at the same place.

    ``points`` is an (n, 3) array x, y, class. Each point is tied to its nearest gates;
    for every copy of such a gate we look where the point should reappear.
    ``among`` is the set of entries to look in, if not ``points`` themselves.
    Returns (share, copies checked); copies == 0 means the place is not repeated.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    among = points if among is None else np.asarray(among, float).reshape(-1, 3)
    share, count = np.ones(len(points)), np.zeros(len(points), int)
    if not len(points) or not gates:
        return share, count
    g = np.array([((s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2) for s in gates])
    gt = cKDTree(g)
    pt = {c: cKDTree(among[among[:, 2] == c, :2]) for c in np.unique(among[:, 2])}
    for i, (x, y, c) in enumerate(points):
        if c not in pt:
            share[i] = 0.0
            continue
        dist, near = gt.query((x, y), k=min(4, len(g)))
        best = None
        for dd, j in zip(np.atleast_1d(dist), np.atleast_1d(near)):
            if dd > reach or len(groups[j]) < min_copies:
                continue
            other = groups[j][groups[j] != j]
            want = g[other] + (x - g[j, 0], y - g[j, 1])
            hit = pt[c].query(want, distance_upper_bound=tol)[0] <= tol
            if best is None or len(other) > best[1]:
                best = float(hit.mean()), len(other)
        if best:
            share[i], count[i] = best
    return share, count


def _bridged(there, metal, lbl, ridge, a, b, loose, *, trace=9.0):
    """Would metals ``a`` and ``b`` be one piece if visibly scratched-off metal were put back?

    ``there`` is the metal of an intact copy. Metal that was removed leaves its outline
    behind as a dark line; where the copy has metal and nothing at all is visible here,
    the two cells were simply drawn differently (as in a ROM) and must not be joined.
    Only a ``loose`` piece without a single contact, which no intact chip has, is believed
    on a short trace.
    """
    k = lambda n: np.ones((n, n), np.uint8)                                                # noqa: E731
    gone = (there & (cv2.dilate(metal, k(15)) == 0)).astype(np.uint8)      # copies are aligned to a few pixels only
    gone = cv2.morphologyEx(gone, cv2.MORPH_OPEN, k(3))
    n, comp, st, _ = cv2.connectedComponentsWithStats(gone, connectivity=4)
    t8 = there.astype(np.uint8)
    rim = (t8 > cv2.erode(t8, k(3))) & (cv2.dilate(metal, k(15)) == 0)
    seen = cv2.dilate(ridge, k(5)) > trace
    min_rim, min_share = (12, 0.87) if loose else (80, 0.95)
    uf = {}

    def find(x):
        while uf.setdefault(x, x) != x:
            x = uf[x]
        return x
    for c in range(1, n):
        if st[c, 4] < 40:
            continue
        r = rim & (comp == c)
        if r.sum() < min_rim or seen[r].mean() < min_share:
            continue
        for v in np.unique(lbl[cv2.dilate((comp == c).astype(np.uint8), k(21)) > 0]):
            if v:
                uf[find(("m", int(v)))] = find(("c", c))
    return find(("m", int(a))) == find(("m", int(b)))


def _scratched(there, metal, ridge, *, trace=9.0, min_share=0.87, min_rim=12):
    """Did the metal ``there`` exist here once? Its whole outline must still be visible."""
    k = lambda n: np.ones((n, n), np.uint8)                                                # noqa: E731
    t8 = there.astype(np.uint8)
    rim = (t8 > cv2.erode(t8, k(3), borderValue=1)) & (cv2.dilate(metal, k(11)) == 0)
    return bool(rim.sum() >= min_rim and (cv2.dilate(ridge, k(5)) > trace)[rim].mean() >= min_share)


def heal(gates, groups, lab, tiles, metal, metal_lbl, held, ridge, *, near=330, tol=9, min_copies=4, min_share=0.8):
    """What do the intact copies of a cell show where this one is damaged?

    Returns (joins, missing): ``joins`` are (metal a, metal b, share, copies, box) pairs that
    are one piece of metal in the other copies; ``missing`` are gates (dict) whose metal is
    gone here although diffusion is present on both sides, as in the copies. ``held`` are
    the metals with at least one contact.
    """
    if not gates:
        return [], []
    box = np.array([s.box for s in gates])
    g = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2]
    m = np.array([s.metal for s in gates])
    cls = np.array([int(lab[s.a]) for s in gates])
    tree = cKDTree(g)
    rep = np.array([len(q) > min_copies for q in groups])
    around = tree.query_ball_point(g, near)
    I, J, K = [], [], []                                     # anchor, neighbour, copy of the anchor
    for i in np.flatnonzero(rep):
        oth = groups[i][groups[i] != i]
        js = np.array([j for j in around[i] if j != i])
        if len(js):
            I.append(np.repeat(i, len(js) * len(oth)))
            J.append(np.repeat(js, len(oth)))
            K.append(np.tile(oth, len(js)))
    if not I:
        return [], []
    I, J, K = map(np.concatenate, (I, J, K))
    want = g[K] + g[J] - g[I]
    dist, hit = tree.query(want, distance_upper_bound=tol)
    ok = np.isfinite(dist)
    ok[ok] &= cls[hit[ok]] == cls[J[ok]]
    n = len(gates)
    key = I.astype(np.int64) * n + J
    uk, inv = np.unique(key, return_inverse=True)
    total = np.bincount(inv)
    found = np.bincount(inv, ok)
    joined = np.zeros(len(I), bool)
    joined[ok] = m[K[ok]] == m[hit[ok]]
    joint = np.bincount(inv, joined)
    joins, missing, seen = [], [], set()
    H, W = metal.shape
    order = np.argsort(inv, kind="stable")
    first = np.r_[0, np.cumsum(np.bincount(inv))]

    def damaged(u, i, j):
        """Is metal that joins the pair in the copies really absent here?"""
        b0 = np.minimum(box[i], box[j])[:2] - 60
        b1 = np.maximum(box[i], box[j])[2:] + 60
        votes = []
        for q in order[first[u]:first[u + 1]][:12]:
            if not joined[q]:
                continue
            d = np.round(g[K[q]] - g[i]).astype(int)
            lo = np.maximum(np.maximum(b0, -d), 0)
            hi = np.minimum(np.minimum(b1, np.array([W, H]) - d), (W, H))
            if (hi - lo < 20).any():
                continue
            win = slice(lo[1], hi[1]), slice(lo[0], hi[0])
            there = metal_lbl[lo[1] + d[1]:hi[1] + d[1], lo[0] + d[0]:hi[0] + d[0]] == m[K[q]]
            votes.append(_bridged(there, metal[win], metal_lbl[win], ridge[win], m[i], m[j], bool(m[i] not in held or m[j] not in held)))
        return bool(votes) and np.mean(votes) > 0.6
    for u in np.flatnonzero((found >= min_copies) & (found >= 0.7 * total) & (joint >= min_share * np.maximum(found, 1))):
        i, j = int(uk[u] // n), int(uk[u] % n)
        if m[i] != m[j]:
            k = tuple(sorted((int(m[i]), int(m[j]))))
            if k not in seen and damaged(u, i, j):
                seen.add(k)
                b = np.array([box[i], box[j]])
                joins.append((*k, float(joint[u] / found[u]), int(found[u]),
                              (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max()))))
    # gates present in most copies but not here
    share = found / total
    gone = np.flatnonzero(~ok & (share[inv] >= min_share) & (found[inv] >= min_copies))
    place = {}
    for q in gone:
        x, y = want[q]
        if tree.query((x, y))[0] < 14:
            continue
        place.setdefault((int(x // 16), int(y // 16)), []).append(q)
    for qs in place.values():
        q = qs[0]
        i, j, k = I[q], J[q], K[q]
        dx, dy = np.round(g[k] - g[i]).astype(int)
        b = box[j] + (dx, dy, dx, dy)
        if b[0] < 12 or b[1] < 12 or b[2] >= W - 12 or b[3] >= H - 12 or metal[b[1]:b[3], b[0]:b[2]].mean() > 0.5:
            continue
        w0, w1 = np.maximum(b[:2] - 14, 0), np.minimum(b[2:] + 14, (W, H))
        win = slice(w0[1], w1[1]), slice(w0[0], w1[0])
        src = metal_lbl[max(w0[1] - dy, 0):w1[1] - dy, max(w0[0] - dx, 0):w1[0] - dx] == m[j]
        if src.shape != metal[win].shape or not _scratched(src, metal[win], ridge[win]):
            continue                                         # nothing was here: the cell is drawn differently
        ax = gates[j].axis
        cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        lo, hi = ((b[1] - 6, b[3] + 6) if ax == 0 else (b[0] - 6, b[2] + 6))
        a, c = (tiles[lo, cx], tiles[hi, cx]) if ax == 0 else (tiles[cy, lo], tiles[cy, hi])
        if not a or not c or a == c or lab[a] != cls[j] or lab[c] != cls[j]:
            continue
        # the gate net: a neighbour on the same metal in the copies, found again beside this one
        votes = {}
        for p in np.flatnonzero((I == j) & (joint[inv] >= min_share * found[inv]) & (found[inv] >= min_copies))[:400]:
            pos = g[J[p]] + (dx, dy)
            r, h = tree.query(pos)
            if r <= tol and m[J[p]] == m[j]:
                votes[int(m[h])] = votes.get(int(m[h]), 0) + 1
        if votes:
            missing.append(dict(metal=max(votes, key=votes.get), a=int(a), b=int(c), box=tuple(int(v) for v in b), axis=ax,
                                share=float(share[inv[q]]), copies=int(found[inv[q]])))
    return joins, missing


def heal_contacts(contacts, gates, groups, lab, tiles, metal, metal_lbl, ridge, *, near=330, reach=140, tol=13, min_copies=4, min_share=0.7):
    """Contacts that most copies have, at places where the wire above has been scratched off.

    ``contacts`` are (metal, tile, x, y). Returns dicts metal, tile, box, share, copies.
    """
    if not contacts or not gates:
        return []
    g = np.array([((s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2) for s in gates])
    m = np.array([s.metal for s in gates])
    xy = np.array([(c[2], c[3]) for c in contacts], float)
    cls = np.array([int(lab[c[1]]) for c in contacts])
    gt, ct = cKDTree(g), cKDTree(xy)
    H, W = metal.shape
    votes = {}
    for i, (mc, tc, x, y) in enumerate(contacts):
        dist, js = gt.query((x, y), k=min(3, len(g)))
        js = [int(j) for dd, j in zip(np.atleast_1d(dist), np.atleast_1d(js)) if dd < reach and len(groups[j]) > min_copies]
        if not js:
            continue
        a = max(js, key=lambda j: len(groups[j]))
        same_metal = [j for j in gt.query_ball_point((x, y), near) if m[j] == mc]
        for k in groups[a]:
            if k == a:
                continue
            p = g[k] + (x, y) - g[a]
            hit = [q for q in ct.query_ball_point(p, tol) if cls[q] == cls[i]]
            if hit:
                continue
            nets = []
            for j in same_metal:
                r, h = gt.query(g[k] + g[j] - g[a])
                if r <= tol:
                    nets.append(int(m[h]))
            v = votes.setdefault((int(k), int(p[0] // 12), int(p[1] // 12)), dict(n=0, of=len(groups[a]) - 1, p=p, cls=cls[i], nets=[], src=(mc, x, y)))
            v["n"] += 1
            v["nets"] += nets
    out, seen = [], set()
    for v in votes.values():
        share = v["n"] / max(v["of"], 1)
        x, y = np.round(v["p"]).astype(int)
        if v["n"] < min_copies or share < min_share or not v["nets"] or not (20 < x < W - 20 and 20 < y < H - 20):
            continue
        if metal[y - 4:y + 5, x - 4:x + 5].any():                              # the wire is there: nothing was lost
            continue
        mc, sx, sy = v["src"]
        sx, sy = int(round(sx)), int(round(sy))
        if not (20 < sx < W - 20 and 20 < sy < H - 20):
            continue
        win = slice(y - 20, y + 21), slice(x - 20, x + 21)
        if not _scratched(metal_lbl[sy - 20:sy + 21, sx - 20:sx + 21] == mc, metal[win], ridge[win]):
            continue
        t = tiles[y - 18:y + 19, x - 12:x + 13]
        t = t[t > 0]
        t = t[lab[t] == v["cls"]]
        if len(t) < 20:
            continue
        t = int(np.bincount(t).argmax())
        mt = max(set(v["nets"]), key=v["nets"].count)
        if (mt, t) not in seen:
            seen.add((mt, t))
            out.append(dict(metal=mt, tile=t, box=(x - 14, y - 12, x + 15, y + 13), share=min(share, 1.0), copies=v["n"]))
    return out

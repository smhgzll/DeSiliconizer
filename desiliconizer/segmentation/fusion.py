"""MAP inference for small-label MRFs by graph-cut fusion moves.

Each move offers every node a choice between its current label and a proposal,
and solves that binary choice globally with one min-cut.  For the metal-gate
problem the decisive proposal is the *dual flip* (toggle well and diffusion
together): colour near metal cannot tell the two apart, the energy is attractive
in that bit, and therefore the cut is exact where message passing gets stuck.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

SCALE = 200


def energy(x, U, ea, eb, T):
    return U[np.arange(len(x)), x].sum() + T[np.arange(len(ea)), x[ea], x[eb]].sum()


def _min_cut(n, c1, c0, ea, eb, w01, w10):
    """Minimise sum c1*z + c0*(1-z) + w01*[zi=0,zj=1] + w10*[zi=1,zj=0]; z=0 is source side."""
    s, t = n, n + 1
    q = lambda v: np.round(np.maximum(v, 0) * SCALE).astype(np.int32)
    idx = np.arange(n)
    r = np.r_[np.full(n, s), idx, ea, eb]
    c = np.r_[idx, np.full(n, t), eb, ea]
    v = np.r_[q(c1), q(c0), q(w01), q(w10)]
    k = v > 0
    g = coo_matrix((v[k], (r[k], c[k])), shape=(n + 2, n + 2), dtype=np.int32).tocsr()
    res = g - maximum_flow(g, s, t).flow
    res.data[res.data < 0] = 0
    res.eliminate_zeros()
    z = np.ones(n + 2, bool)
    z[breadth_first_order(res, s, return_predecessors=False)] = False
    return z[:n]


def fuse(x, y, U, ea, eb, T):
    n, e = len(x), np.arange(len(ea))
    A, B = T[e, x[ea], x[eb]], T[e, x[ea], y[eb]]
    C, D = T[e, y[ea], x[eb]], T[e, y[ea], y[eb]]
    lack = np.maximum(A + D - B - C, 0) / 2          # truncate the few non-attractive terms
    B, C = B + lack, C + lack
    # E = A + (C-A) zi + (D-C) zj + (B+C-A-D) (1-zi) zj
    un = U[np.arange(n), y] - U[np.arange(n), x]
    un = un + np.bincount(ea, C - A, n) + np.bincount(eb, D - C, n)
    z = _min_cut(n, np.maximum(un, 0), np.maximum(-un, 0), ea, eb, B + C - A - D, np.zeros(len(ea)))
    return np.where(z, y, x)


def solve(x, U, ea, eb, T, proposals, rounds=3):
    """Lower the energy of ``x``; a move is kept only if it really helps."""
    best = energy(x, U, ea, eb, T)
    for _ in range(rounds):
        start = best
        for prop in proposals:
            z = fuse(x, prop(x), U, ea, eb, T)
            e = energy(z, U, ea, eb, T)
            if e < best - 1e-6:
                x, best = z, e
        if best > start - 1e-3:
            break
    return x, best


def descend(x, U, ea, eb, T, *, least=1e-6, only=None):
    """Change single nodes, the best one first, until none is cheaper with another label. ``only`` tells which may change.

    ``fuse`` offers one proposal to all nodes at once and cuts repulsive terms short, so a lone
    node may be left with a label that its own neighbours speak against.
    """
    x, n, m = x.copy(), len(x), np.arange(len(ea))
    E = U.copy()
    for k in range(U.shape[1]):
        E[:, k] += np.bincount(ea, T[m, k, x[eb]], n) + np.bincount(eb, T[m, x[ea], k], n)
    ends = np.r_[ea, eb]
    order = np.argsort(ends, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(ends, minlength=n))]
    free = np.ones(n, bool) if only is None else np.asarray(only, bool)
    gain = np.where(free, E[np.arange(n), x] - E.min(1), 0)
    while gain.max(initial=0) > least:
        g = int(gain.argmax())
        old, new = x[g], int(E[g].argmin())
        x[g] = new
        touched = [g]
        for i in order[ptr[g]:ptr[g + 1]]:
            i, first = (i, True) if i < len(ea) else (i - len(ea), False)
            o, t = (eb[i], T[i]) if first else (ea[i], T[i].T)
            if o != g:
                E[o] += t[new] - t[old]
                touched.append(int(o))
        gain[touched] = np.where(free[touched], E[touched, x[touched]] - E[touched].min(1), 0)
    return x


def local_posterior(x, U, ea, eb, T):
    """Conditional label distribution of each node given its neighbours' MAP labels."""
    e = np.arange(len(ea))
    E = U.copy()
    for k in range(U.shape[1]):
        E[:, k] += np.bincount(ea, T[e, k, x[eb]], len(x)) + np.bincount(eb, T[e, x[ea], k], len(x))
    p = np.exp(-(E - E.min(1, keepdims=True)))
    return p / p.sum(1, keepdims=True)


def polish(x, U, ea, eb, T, seeds, moves, *, around=120, passes=3, least=0.05):
    """Improve ``x`` by turning whole blocks that ``fuse`` cannot find.

    ``fuse`` cuts repulsive terms short, so it may miss a block that is cheaper the other way
    round. Here every seed in turn is made to move, its neighbourhood (at least ``around`` nodes)
    follows as it likes, and the outcome is kept only if the true energy drops.
    """
    n, m = len(x), len(ea)
    ends, other = np.r_[ea, eb], np.r_[eb, ea]
    order = np.argsort(ends, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(ends, minlength=n))]
    nb, ed = other[order], np.r_[np.arange(m), np.arange(m)][order]
    x, pos = x.copy(), np.full(n, -1)
    gain, todo = 0.0, list(seeds)
    for _ in range(passes):
        turned = set()
        for s in todo:
            nodes, last = np.array([s]), np.array([s])
            while len(last) and len(nodes) < around:
                new = np.unique(np.concatenate([nb[ptr[i]:ptr[i + 1]] for i in last]))
                last = new[~np.isin(new, nodes)]
                nodes = np.r_[nodes, last]
            pos[nodes] = np.arange(len(nodes))
            e = np.unique(np.concatenate([ed[ptr[i]:ptr[i + 1]] for i in nodes]))
            a, b = pos[ea[e]], pos[eb[e]]
            V = U[nodes].copy()
            k = (a >= 0) & (b < 0)
            np.add.at(V, a[k], T[e[k], :, x[eb[e[k]]]])
            k = (a < 0) & (b >= 0)
            np.add.at(V, b[k], T[e[k], x[ea[e[k]]], :])
            k = (a >= 0) & (b >= 0)
            a, b, t, xl = a[k], b[k], T[e[k]], x[nodes]
            pos[nodes] = -1
            for move in moves:
                yl = move(xl)
                if yl[0] == xl[0]:
                    continue
                F = V.copy()
                F[0, yl[0]] -= 1e4
                z = fuse(xl, yl, F, a, b, t)
                d = energy(z, V, a, b, t) - energy(xl, V, a, b, t)
                if d < -least:
                    turned.update(nodes[z != xl].tolist())
                    xl, gain = z, gain + d
            x[nodes] = xl
        if not turned:
            break
        todo = [s for s in seeds if s in turned or any(int(q) in turned for q in nb[ptr[s]:ptr[s + 1]])]
    return x, gain


def pairs(x, table, U, ea, eb, T, *, least=5.0, rounds=50):
    """Exchange two neighbours together by ``table`` where that gains at least ``least``, the best pair first.

    Two regions that hold each other in the wrong class cannot leave it one at a time, and ``fuse`` cuts the
    repulsive terms short that would tell. Larger groups are left alone: whether a whole block is read one way
    or the other needs other evidence than its colours.
    """
    x, n, m = x.copy(), len(x), np.arange(len(ea))
    if not len(ea):
        return x
    key = np.minimum(ea, eb).astype(np.int64) * n + np.maximum(ea, eb)
    _, one, of = np.unique(key, return_index=True, return_inverse=True)
    for _ in range(rounds):
        y = table[x]
        xa, xb, ya, yb = x[ea], x[eb], y[ea], y[eb]
        now = T[m, xa, xb]
        alone = U[np.arange(n), y] - U[np.arange(n), x] + np.bincount(ea, T[m, ya, xb] - now, n) + np.bincount(eb, T[m, xa, yb] - now, n)
        both = np.bincount(of, T[m, ya, yb] - T[m, ya, xb] - T[m, xa, yb] + now, len(one))
        gain = -(alone[ea[one]] + alone[eb[one]] + both)
        gain[ea[one] == eb[one]] = 0
        k = int(gain.argmax())
        if gain[k] < least:
            break
        k = one[k]
        x[[ea[k], eb[k]]] = y[[ea[k], eb[k]]]
    return x

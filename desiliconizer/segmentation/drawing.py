"""NMOS or PMOS told by the way a chip is drawn, without a look at its colours.

On some photographs p and n silicon have one colour, or the glass on top hides what they have. The drawing still tells
which transistors are of which type, for every static CMOS chip is laid out alike:

* gates side by side in one line are of one type (all 460 pairs on the CD4035A, CD4035BK and CD4046 without much thick oxide
  between them, 109 of 125 with it);
* of two gates one behind the other on one piece of metal, each in an opening of its own, one is NMOS and one is PMOS
  (77 of 78 on the first two; stacks of output drivers are the exception, 31 of 49 on the CD4046);
* holes are slower than electrons, so of such two gates the PMOS one is drawn wider (87, 87 and 94 %);
* what is drawn once is used again, moved, turned or mirrored: gates with the same metal all around them are of one type
  (103 of 103 pairs, 18 of 18 and 15 of 15). Metal that is nothing but parallel bars does not count, output drivers of both
  types look like that.

Each of these is a link between rows of gates, worth the logarithm of its odds, and the types that agree with them best
are searched for. All of it is inference, and it says how sure it is: ``Drawing.worth`` is what the best types explain, so
that readings of the colours can be judged by how much of it they reach.

Colours can help without anybody knowing what they mean: ``with_colours`` learns from the gates that the drawing is sure of
how source and drain of either type look on this photograph, and tells the other gates by that. How often it is right about
rows that it was not shown says how much it counts, so a photograph without such colours is read as before.

Lengths are pixels at the scale of the technology profile. Types are +1 for NMOS, -1 for PMOS.
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from scipy import sparse

from . import channels, fusion, wells

IN_LINE, LOOSE = 1.9, 0.8            # half the log-odds that gates in one line are of one type; the same if no end of theirs lines up
PARTED = 0.9                         # the same if there is thick oxide for the most part between them: a well may end there
FACING, BROKEN = 1.3, 0.7            # that gates in openings of their own are of opposite type; that two pieces in one opening are of one
WIDER, CLEARLY = 1.1, 1.5            # that the wider of two facing gates is PMOS, if it is so many times wider
REPEATED = 1.9                       # that gates with the same metal all around them are of one type
PAIR = 0.2                           # that the only two gates of a wire are of opposite type, wherever they lie
SHARED = 1.5                         # gates of two rows say the same thing together: it counts so many times at most
SHORTEST = 24                        # px; what is shorter is a contact more often than a gate
MAY = 0.3                            # stretches of thin oxide end where it is less clear than this: two gates must not become one
NEAR, SPACED, FAR = 64, 200, 700     # px between neighbours in a line: side by side, in one block, at all
BEHIND = 220                         # px between two gates that face each other
VOTE, SURE = 30.0, 4.0               # nats of a gate for the regions around it, from this sureness on
AROUND = 16                          # px around a gate that it speaks about
LINE, STEP, WITHIN, BELOW = (0.005, 0.1), (0.05, 2.0), (0.1, 3.0), (0.02, 1.0)      # nats per px and at most that hold two regions together: across
#                                      a line on thick oxide, the edge of an opening, a line inside one, and a wire
OUTSIDE = 0.15                       # nats per px along the edge of the die: there is substrate all around
BESIDE, SEEN = 16, 40                # px beside a gate where its source and drain are looked at; clear pixels needed there
ROW = 3.0                            # gates of one row look alike: their colours count as so many gates at most
USEFUL = 0.6                         # share of the gates that the colours have to tell right to be listened to
LINES_UP = 12                        # px between the ends of gates in one line


class Gates(NamedTuple):
    box: np.ndarray                  # (n, 4)
    axis: np.ndarray                 # the one across the metal, as at a ``Site``
    wire: np.ndarray
    turned: np.ndarray               # the boxes with all metal running along y

    @property
    def length(self):
        """The width of the transistor: a gate is as long as its channel is wide."""
        return (self.turned[:, 3] - self.turned[:, 1]).astype(float)


def find_gates(opened, metal, drawn=None, *, wide=14):
    """All pieces of metal over thin oxide that are as wide as gates are; ``drawn``: see ``wells.gate_widths``."""
    _, wire = cv2.connectedComponents((metal > 0).astype(np.uint8), connectivity=4)
    out = []
    for box, axis in channels.open_stretches(opened, metal, may=MAY):
        w, long = channels.width_and_length(box, axis)
        if (drawn[0] < w <= drawn[1] if drawn else w >= wide) and long >= SHORTEST:
            out.append((*map(int, box), axis, int(wire[(box[1] + box[3]) // 2, (box[0] + box[2]) // 2])))
    q = np.array(out, int).reshape(-1, 6)
    return Gates(q[:, :4], q[:, 4], q[:, 5], np.where(q[:, 4:5] == 1, q[:, :4], q[:, [1, 0, 3, 2]]))


def _nearest(on, gap):
    """``on`` with only the nearest one left in every row."""
    q = np.where(on, gap, np.inf)
    return on & (q == q.min(1, initial=np.inf, keepdims=True))


def in_line(g: Gates, *, over=0.6):
    """(gate, next gate in its line, px between them, px by which the better and the worse end are out of line)"""
    x0, low, x1, high = g.turned.T
    shared = np.minimum.outer(high, high) - np.maximum.outer(low, low)
    gap = x0[None] - x1[:, None]
    i, j = np.nonzero(_nearest(np.equal.outer(g.axis, g.axis) & (gap >= 0) & (gap <= FAR) & (shared >= over * np.minimum.outer(high - low, high - low)), gap))
    ends = np.abs(np.stack([low[i] - low[j], high[i] - high[j]]))
    return i, j, gap[i, j], ends.min(0, initial=9999), ends.max(0, initial=0)


def parted(g: Gates, i, j, tiles, thick, *, much=0.4):
    """Whether what is seen of the silicon between gates ``i`` and ``j`` of one line is thick oxide for more than ``much``."""
    v = np.where(tiles > 0, np.where(thick[tiles] > 0.1, 1, 0), -1).astype(np.int8)
    views, out = {1: v, 0: v.T}, np.zeros(len(i), bool)
    for n, (p, q) in enumerate(zip(i, j)):
        a, b = g.turned[p], g.turned[q]
        low, high = max(a[1], b[1]), min(a[3], b[3])
        s = views[g.axis[p]][[(3 * low + high) // 4, (low + high) // 2, (low + 3 * high) // 4], a[2]:b[0]]
        s = s[s >= 0]
        out[n] = len(s) > 0 and s.mean() >= much
    return out


def facing(g: Gates, *, aside=20):
    """(gate, next gate on the same straight metal, px between them)"""
    x0, low, x1, high = g.turned.T
    gap, middle = low[None] - high[:, None], (x0 + x1) / 2
    i, j = np.nonzero(_nearest(np.equal.outer(g.axis, g.axis) & np.equal.outer(g.wire, g.wire) & (gap >= 0) & (gap <= BEHIND)
                               & (np.abs(np.subtract.outer(middle, middle)) <= aside), gap))
    return i, j, gap[i, j]


def _around(g: Gates, metal, half, cell, slip):
    """The metal around every gate, in cells, with all gates running along y; ``slip`` cells more on that side."""
    m = cv2.resize((metal > 0).astype(np.float32), None, fx=1 / cell, fy=1 / cell, interpolation=cv2.INTER_AREA)
    h = int(round(half / cell))
    edge = h + slip + 2
    m = np.pad(m, edge)
    x, y = ((g.turned[:, k] + g.turned[:, k + 2]) / 2 / cell for k in (0, 1))
    x, y = np.round(x).astype(int) + edge, np.round(y).astype(int) + edge
    views = {1: m, 0: m.T}
    return np.stack([views[a][v - h - slip:v + h + slip + 1, u - h:u + h + 1] for a, u, v in zip(g.axis, x, y)])


def repeated(g: Gates, metal, facing=None, *, around=9.0, alike=0.8, plain=0.5, near=0.1, cell=4, slip=5):
    """Pairs of gates (i < j) with the same metal around them, whichever way it is turned or mirrored.

    ``around``: how far to look, in widths of the metal of a gate; ``alike``: the least correlation; ``plain``: the share of a
    pattern that bars along the gate explain, from which on it tells nothing. A gate may be found shorter than it is, so the
    patterns may slip along it. ``facing``: pairs of gates of opposite type. Where the metal around two of those is alike as
    well, or ``near`` it, both patterns say nothing about the type."""
    n = len(g.box)
    if n < 2:
        return np.zeros(0, int), np.zeros(0, int)
    big = _around(g, metal, around * float(np.median(g.turned[:, 2] - g.turned[:, 0])), cell, slip)
    high = big.shape[1] - 2 * slip

    def flat(q):
        q = q.reshape(n, -1)
        q = q - q.mean(1, keepdims=True)
        return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6)
    own = big[:, slip:slip + high]
    level = own - own.mean((1, 2), keepdims=True)
    telling = (level.mean(1) ** 2).mean(1) < plain * np.maximum((level ** 2).mean((1, 2)), 1e-6)
    a, best = flat(own), np.full((n, n), -1.0, np.float32)
    for up in (1, -1):
        for left in (1, -1):
            q = big[:, ::up, ::left]
            for d in range(2 * slip + 1):
                for e in (-1, 0, 1):
                    best = np.maximum(best, a @ flat(np.roll(q[:, d:d + high], e, 2)).T)
    best = np.maximum(best, best.T)
    if facing is not None:
        for p in facing:
            telling[p[best[facing[0], facing[1]] >= alike - near]] = False
    i, j = np.nonzero(np.triu(best >= alike, 1) & telling[:, None] & telling[None])
    return i, j


def oxide_between(g: Gates, i, j, tiles, thick, *, off=(4, 18), least=8):
    """-1 (thin) to 1 (thick) for the silicon beside the gap between gates ``i`` and ``j``; 0 if nothing is seen there.

    Between two openings the oxide is thick; where it is thin on, both are pieces of one gate."""
    v = np.where(tiles > 0, np.where(thick[tiles] > 0.1, 1, np.where(thick[tiles] < -0.1, -1, 0)), 0).astype(np.int8)
    views, out = {1: v, 0: v.T}, np.zeros(len(i))
    for n, (p, q) in enumerate(zip(i, j)):
        a, b = g.turned[p], g.turned[q]
        y0, y1 = a[3], b[1]
        inner = max(2, (y1 - y0) // 2 - 6) if y1 - y0 > 14 else -1       # away from the edges of both openings
        rows = slice(max(y0 + inner, 0), y1 - inner)
        seen = []
        for x0, x1 in ((min(a[0], b[0]) - off[1], min(a[0], b[0]) - off[0]), (max(a[2], b[2]) + off[0], max(a[2], b[2]) + off[1])):
            s = views[g.axis[p]][rows, max(x0, 0):max(x1, 0)]
            s = s[s != 0]
            if len(s) > least:
                seen.append(s.mean())
        out[n] = np.mean(seen) if seen else 0.0
    return out


def edge_of_die(tiles):
    """The regions seen first from each side of the photograph, one for every px: the die may end well inside it."""
    out = []
    for v in (tiles, tiles[::-1], tiles.T, tiles.T[::-1]):
        out.append(v[(v > 0).argmax(0), np.arange(v.shape[1])])
    return np.concatenate(out)


class Drawing(NamedTuple):
    """Gates, the rows they form, and what the rows say about each other."""
    gates: Gates
    row: np.ndarray                  # the row of every gate
    a: np.ndarray                    # links between rows
    b: np.ndarray
    link: np.ndarray                 # above 0: of one type
    own: np.ndarray                  # what a row says for itself, above 0 for NMOS: the narrower one of two, or the colours
    type: np.ndarray                 # the best type of every row
    worth: float

    def agrees(self, inside, *, cell=wells.CELL):
        """How well the wells ``inside`` (a map in cells) go with the drawing, at most ``worth``."""
        if not len(self.row):
            return 0.0
        x, y = (self.gates.box[:, k] + self.gates.box[:, k + 2] for k in (0, 1))
        v = np.where(inside[np.minimum(y // (2 * cell), inside.shape[0] - 1), np.minimum(x // (2 * cell), inside.shape[1] - 1)], 1.0, -1.0)
        n = np.bincount(self.row)
        r = np.bincount(self.row, v) / n
        parted = (n * (1 - r * r)).sum() / 2                 # gates side by side, but some in a well and some not
        return self._explains(r) - IN_LINE * float(parted)

    def _explains(self, r):
        return float((self.link * r[self.a] * r[self.b]).sum() + (self.own * r).sum())

    def sureness(self):
        """What it would cost at least to turn the type of every row round, together with those that it holds best."""
        n = len(self.type)
        if not n:
            return np.zeros(0)
        held = self.link * self.type[self.a] * self.type[self.b]
        on = held > IN_LINE / 2
        _, block = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(on.sum()), (self.a[on], self.b[on])), shape=(n, n)), directed=False)
        cross = block[self.a] != block[self.b]
        out = np.bincount(block, self.own * self.type) + sum(np.bincount(block[k[cross]], held[cross], block.max() + 1) for k in (self.a, self.b))
        return 2 * np.maximum(out, 0)[block]

    def wells(self, runs, tiles, thick):
        """Which regions lie in a well, going out from the gates: a flag for each.

        A well ends at a line on thick oxide. It does not end at the edge of an opening nor inside one, and hardly ever below
        a wire without being seen beside it. The edge of the die is substrate."""
        n = len(thick)
        ok = (runs.a != runs.b) & (runs.a > 0) & (runs.b > 0)
        a, b, metal, long, gap = (v[ok] for v in (runs.a, runs.b, runs.metal, runs.length, runs.e - runs.s))
        low, high = np.minimum(thick[a], thick[b]), np.maximum(thick[a], thick[b])
        each = lambda q: np.minimum(q[0] * long, q[1])       # noqa: E731
        hold = np.where(metal > 0, np.where(gap <= 60, each(BELOW), 0),
                        np.where(gap > 16, 0, np.where(high < -0.1, each(WITHIN), np.where(low < -0.1, each(STEP), each(LINE)))))
        m = sparse.coo_matrix((hold, (np.minimum(a, b), np.maximum(a, b))), shape=(n, n)).tocsr().tocoo()
        says = -OUTSIDE * np.bincount(edge_of_die(tiles), minlength=n)
        weight = VOTE * np.minimum(self.sureness() / SURE, 1) * self.type
        for (x0, y0, x1, y1), r in zip(self.gates.box, self.row):
            t = tiles[max(y0 - AROUND, 0):y1 + AROUND, max(x0 - AROUND, 0):x1 + AROUND]
            t = t[t > 0]
            if len(t):
                u, c = np.unique(t, return_counts=True)
                says[u] += weight[r] * c / len(t)
        says[0] = 0
        out = np.asarray(fusion._min_cut(n, np.maximum(-says, 0), np.maximum(says, 0), m.row, m.col, m.data, m.data), bool)
        out[0] = False
        return out


def _links(g: Gates, tiles, thick, metal):
    n, long = len(g.box), g.length
    i, j, gap, near, _ = in_line(g)
    alike = np.maximum(long[i], long[j]) < 1.6 * np.minimum(long[i], long[j])
    lines_up = near <= LINES_UP
    side = np.where(lines_up, np.where(gap <= SPACED, IN_LINE, 0.5), np.where(gap <= SPACED, LOOSE, 0.15)) * np.where(alike, 1, 0.5)
    apart = parted(g, i, j, tiles, thick)
    side = np.where(apart, np.minimum(side, PARTED), side)
    one = (gap <= NEAR) & lines_up & alike & ~apart
    rows, row = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(one.sum()), (i[one], j[one])), shape=(n, n)), directed=False)
    p, q, gap = facing(g)
    oxide = oxide_between(g, p, q, tiles, thick)
    behind = np.where(oxide < -0.3, BROKEN, np.where(oxide <= 0.3, -0.6 * FACING, np.where(gap < NEAR, -FACING, -0.7 * FACING)))
    wire, at, many = np.unique(g.wire, return_index=True, return_counts=True)
    first = at[many == 2]
    last = np.array([np.flatnonzero(g.wire == w)[-1] for w in wire[many == 2]], int)
    again, too = repeated(g, metal, (p[behind < -0.5], q[behind < -0.5]))
    a, b = row[np.r_[i[~one], p, first, again]], row[np.r_[j[~one], q, last, too]]
    v, other = np.r_[side[~one], behind, np.full(len(first), -PAIR), np.full(len(again), REPEATED)], a != b
    m = sparse.coo_matrix((v[other], (np.minimum(a, b)[other], np.maximum(a, b)[other])), shape=(rows, rows)).tocsr().tocoo()
    wide, seen = np.zeros(rows), {}
    for s, t, w in zip(p, q, behind):
        if w < -0.5:
            seen.setdefault((row[s], row[t]), []).append(np.log(long[s] / long[t]))
    for (s, t), d in seen.items():
        w = WIDER * np.clip(np.median(d) / np.log(CLEARLY), -1, 1) * min(1.0, 0.6 + 0.2 * len(d)) / 2
        wide[s] -= w
        wide[t] += w
    return row, rows, m.row, m.col, np.clip(m.data, -SHARED * FACING, SHARED * IN_LINE), wide


def _grouped(n, a, b, v, rng, tries=40):
    """+1 or -1 for ``n`` nodes so that links ``v`` hold, group by group, whichever way round each group is."""
    m = sparse.coo_matrix((np.r_[v, v], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    many, group = sparse.csgraph.connected_components(abs(m), directed=False)
    out = np.ones(n)
    order = np.argsort(group, kind="stable")
    for own in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if len(own) < 2:
            continue
        w, best = m[own][:, own].toarray(), -np.inf
        for t in range(tries):
            if t < 8:                                        # from one node along the strongest links
                x = np.zeros(len(own))
                x[rng.integers(len(own))] = 1
                while (x == 0).any():
                    pull = np.abs(w) * (x != 0)[None] * (x == 0)[:, None]
                    i, j = np.unravel_index(int(pull.argmax()), pull.shape)
                    x[i] = x[j] * np.sign(w[i, j])
            else:
                x = rng.choice([-1.0, 1.0], len(own))
            while True:
                gain = x * (w @ x)
                i = int(gain.argmin())
                if gain[i] >= -1e-9:
                    break
                x[i] = -x[i]
            if (e := x @ w @ x) > best:
                best, out[own] = e, x
    return out


def _settled(y, a, b, v, wide):
    """The best types near ``y``: whole groups of rows are turned round at once where that explains more, by minimum cuts."""
    explains = lambda y: float((v * y[a] * y[b]).sum() + (wide * y).sum())       # noqa: E731
    now = explains(y)
    for _ in range(20):
        hold = np.maximum(v * y[a] * y[b], 0) * 2
        turn = np.asarray(fusion._min_cut(len(y), np.maximum(wide * y, 0) * 2, np.maximum(-wide * y, 0) * 2, a, b, hold, hold), bool)
        new = np.where(turn, -y, y)
        if (e := explains(new)) <= now + 1e-9:
            break
        y, now = new, e
    return y, now


def _best_types(n, a, b, v, own, *, starts=24, seed=1):
    """(type of every row, what that explains) for links ``v`` and for what the rows say for themselves."""
    rng, best = np.random.default_rng(seed), None
    for t in range(starts):
        if t < 6:                                            # from groups held by strong links only, then with the weights shaken
            on = np.abs(v) >= (1.2, 0.7, 0.3)[t % 3]
            y = _grouped(n, a[on], b[on], v[on] * (1 if t < 3 else rng.uniform(0.5, 1.5, on.sum())), rng)
        else:
            y = rng.choice([-1.0, 1.0], n)
        found = _settled(y, a, b, v, own)
        if best is None or found[1] > best[1] + 1e-9:
            best = found
    return best


def read_drawing(opened, metal, tiles, thick, *, drawn=None) -> Drawing:
    """The types of all gates that go best with how they are drawn."""
    g = find_gates(opened, metal, drawn)
    if not len(g.box):
        none = np.zeros(0, int)
        return Drawing(g, none, none, none, np.zeros(0), np.zeros(0), np.zeros(0), 0.0)
    row, n, a, b, v, wide = _links(g, tiles, thick, metal)
    return Drawing(g, row, a, b, v, wide, *_best_types(n, a, b, v, wide))


def colours_beside(g: Gates, lab, metal, tiles):
    """The median colour of source and drain of every gate; NaN where too little of them is seen."""
    lab, free = np.asarray(lab, np.float32), (tiles > 0) & (metal == 0)
    views = {1: (lab, free), 0: (lab.transpose(1, 0, 2), free.T)}
    out = np.full((len(g.box), 3), np.nan)
    for i, ((x0, y0, x1, y1), axis) in enumerate(zip(g.turned, g.axis)):
        colour, see = views[axis]
        off = (y1 - y0) // 6                                 # the ends of a gate reach over the body
        sides = [(slice(y0 + off, y1 - off), slice(*x)) for x in ((max(x0 - BESIDE, 0), max(x0 - 1, 0)), (x1 + 1, x1 + BESIDE))]
        px = np.concatenate([colour[q][see[q]] for q in sides])
        if len(px) > SEEN:
            out[i] = np.median(px, 0)
    return out


def _odds(x, y, weight, ask, *, ridge=3.0, rounds=12):
    """Log-odds of ``ask`` for y = 1 by a logistic regression on ``x``, with both sides of ``y`` weighing the same."""
    weight = weight / np.where(y, weight[y].sum(), weight[~y].sum()) * weight.sum() / 2
    x, ask = (np.c_[np.ones(len(q)), q] for q in (x, ask))
    w, hold = np.zeros(x.shape[1]), ridge * np.diag(np.r_[1e-3, np.ones(x.shape[1] - 1)])
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        w += np.linalg.solve((x * (weight * np.maximum(p * (1 - p), 1e-4))[:, None]).T @ x + hold, x.T @ (weight * (y - p)) - hold @ w)
    return ask @ w


def _told_by_colours(d: Drawing, colours, *, folds=8, seed=0):
    """(log-odds of every gate for NMOS, share told right) from the gates of the other rows, as sure as they are."""
    ok, y = np.isfinite(colours).all(1), d.type[d.row]
    weight = np.where(ok, np.minimum(d.sureness() / SURE, 1)[d.row], 0)
    fold = (np.random.default_rng(seed).permutation(len(d.type)) % folds)[d.row]
    says = np.zeros(len(y))
    for k in range(folds):
        learn, ask = (weight > 0) & (fold != k), ok & (fold == k)
        if len(set(y[learn])) < 2 or not ask.any():
            continue
        middle, spread = colours[learn].mean(0), colours[learn].std(0) + 1e-6

        def terms(q):
            z = (q - middle) / spread
            return np.c_[z, z ** 2, z[:, :1] * z[:, 1:2]]
        says[ask] = _odds(terms(colours[learn]), y[learn] > 0, weight[learn], terms(colours[ask]))
    right = [np.average((says * t > 0)[y == t], weights=weight[y == t]) if weight[y == t].sum() > 0 else 0.0 for t in (-1, 1)]
    return says, float(np.mean(right))


def with_colours(d: Drawing, colours, *, turns=3) -> Drawing:
    """``d`` with the colours of source and drain as further evidence. They are learned from ``d`` itself, in ``turns``."""
    n, width = len(d.type), d.own
    for _ in range(turns if n else 0):
        says, right = _told_by_colours(d, colours)
        if right <= USEFUL:
            break
        worth = np.log(right / (1.001 - right)) / 2
        own = width + worth * np.clip(np.bincount(d.row, np.clip(says / 2, -1, 1), n), -ROW, ROW)
        y, found = _best_types(n, d.a, d.b, d.link, own)
        d = d._replace(own=own, type=y, worth=found)
    return d

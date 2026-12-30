"""p or n silicon: a small model that every photograph trains on itself, without a person and without other chips.

What a line between two regions means differs from photograph to photograph. On thick oxide a dark one between clearly
different surfaces parts silicon of opposite type; one between two surfaces of nearly one colour may be a mere scratch or
the edge of a guard band, and on one die it parts one type, on the next one two. So this is not given but learned from the
photograph, in turns: the types of the regions follow from the lines, the strips that go on
below metal and the colours; and what lines of each look say follows from the types (logistic regression).

Where that ends depends on where it starts. Therefore it starts many times, under both ``OPINIONS`` of what a line means,
and the reading that explains most is taken. It is measured beyond chance: one type for the whole die would agree with
every strip and every colour, and explains nothing. The open field around the circuit is substrate, which gives the direction.

All types that come out are inferred, with a strength from 0 to 1.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

THICK, THIN, STEP = 0, 1, 2                                   # both sides of a line on thick oxide, on thin oxide, one on each
# log-odds that both sides of a line are of one type: constant, for its darkness (-1 to 1), for the difference in colour beside it
OPINIONS = (np.array([[-0.9, -0.9, 0.0], [-0.2, -0.2, 0.0], [0.3, 0.0, 0.0]]),       # nearly every line parts opposite types
            np.array([[0.6, -1.1, -1.8], [0.4, -0.4, -0.2], [0.7, 0.3, 0.0]]))       # only one between different colours does
FIRST = (8, 32), (16, 48), (24, 64)                           # groups of colours to start from, on thin and on thick oxide
SAME_AT_STEPS = 0.1                                           # nats for a step in the oxide with one type on both sides: 70, 70 and 73 % of them on three dies
GROUPINGS = (96, 1), (128, 3), (96, 2)                        # (groups of colours, seed) of the readings that are averaged


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def _entropy(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


class LineModel:
    """Regions, what lies between them, and the weights ``w`` that say what a line means."""

    def __init__(self, colour, area, thick, lines, strips, use, parts, look, groups, seed, kmeans, wider):
        self.use, self.strips, self.parts, self.wider, self.kmeans = use, strips, parts, wider, kmeans
        self.n, self.look, self.thick = len(colour), look, thick
        ok = use[lines[0]] & use[lines[1]]
        self.a, self.b, px, dark, apart = (v[ok] for v in lines)
        low, high = np.minimum(thick[self.a], thick[self.b]), np.maximum(thick[self.a], thick[self.b])
        self.oxide = np.where(high - low > 0.6, STEP, np.where(low + high > 0, THICK, THIN))
        self.x = np.c_[np.ones(len(self.a)), 2 * dark - 1, np.clip(apart / 6, 0, 2) - 0.6]
        mean = np.linalg.norm((look[self.a] - look[self.b])[:, :3], axis=1)
        self.x_mean = np.c_[self.x[:, :2], np.clip(mean / 6, 0, 2) - 0.6]                   # by the mean colours of the regions
        self.size = np.minimum(px / 25, 1.5)
        self.at = np.flatnonzero(use)
        self.weight = np.minimum(area[self.at], 400.0)
        self.field = int(np.argmax(np.where(use, area, 0)))   # the largest region of a die is the open field: n substrate
        q = np.c_[look[self.at], 1.5 * thick[self.at]].astype(np.float32)
        _, mid = kmeans(q, groups, seed=seed)
        far = ((q[:, None] - mid[None]) ** 2).sum(-1)
        near = np.argsort(far, 1)[:, :4]
        w = np.exp(-np.take_along_axis(far, near, 1) / 2) + 1e-9
        w /= w.sum(1, keepdims=True)
        self.belongs = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(len(self.at)), near.shape[1]), near.ravel())), shape=(len(self.at), len(mid)))
        self.full = self.belongs.T @ self.weight
        self.w = OPINIONS[0]

    def logit(self, x=None):
        return np.einsum("ij,ij->i", self.x if x is None else x, self.w[self.oxide])

    def _pull(self):
        p, q = np.r_[self.a, self.strips[0], self.parts[0]], np.r_[self.b, self.strips[1], self.parts[1]]
        v = np.r_[self.logit() * self.size, np.full(len(self.strips[0]), 2.5), self.parts[2]]
        return sparse.coo_matrix((np.r_[v, v] / 2, (np.r_[p, q], np.r_[q, p])), shape=(self.n, self.n)).tocsr()

    def learn(self, m, opinion, *, ridge=30.0):
        """What lines mean, given the types ``m``; stays near ``opinion`` where the photograph says little."""
        same, out = (1 + m[self.a] * m[self.b]) / 2, []
        for k in (THICK, THIN, STEP):
            j = self.oxide == k
            x, v, w = self.x[j], self.size[j], opinion[k].copy()
            for _ in range(8):
                p = _sigmoid(x @ w)
                slope = x.T @ (v * (same[j] - p)) - ridge * (w - opinion[k])
                bend = (x * (v * p * (1 - p))[:, None]).T @ x + ridge * np.eye(3)
                w = w + np.linalg.solve(bend, slope)
            out.append(w)
        self.w = np.array(out)

    def start(self, x, opinion, groups, seed, two_sides):
        """Groups of like colour on each oxide, parted into two sides so that the lines ``x`` agree with ``opinion`` as well as possible."""
        self.w, out = opinion, np.zeros(self.n)
        say = self.logit(x) * self.size
        for oxide, side, k in ((THIN, self.thick < -0.3, groups[0]), (THICK, self.thick > 0.3, groups[1])):
            use = np.flatnonzero(self.use & side)
            if len(use) < 2:
                continue
            group, (own, mid) = np.full(self.n, -1), self.kmeans(self.look[use], k, seed=seed)
            group[use] = own
            w, j = np.zeros((len(mid), len(mid))), self.oxide == oxide
            for p, q, v in ((self.a[j], self.b[j], -say[j]), (*self.strips, np.full(len(self.strips[0]), -2.5)), (self.parts[0], self.parts[1], -self.parts[2])):
                ok = (group[p] >= 0) & (group[q] >= 0)
                np.add.at(w, (group[p[ok]], group[q[ok]]), v[ok])
            w += w.T
            np.fill_diagonal(w, 0)
            out[use] = two_sides(w)[own]
        return out

    def settle(self, m, opinion, *, rounds=30, alone=5):
        """Types and the meaning of lines in turn, from the types ``m``; for the first ``alone`` rounds the opinion stands."""
        self.w, m, h = opinion, m.copy(), np.zeros(self.n)
        m[self.field] = 1
        pull = self._pull()
        for r in range(rounds):
            mean = self.belongs.T @ (self.weight * m[self.at]) / (self.full + 50)
            h[self.at] = 2 * np.arctanh(np.clip(self.belongs @ mean, -0.98, 0.98))
            for _ in range(8):
                m = 0.5 * m + 0.5 * np.where(self.use, np.tanh(h + pull @ m), 0)
                m[self.field] = 1
            if r >= alone:
                self.learn(m, opinion)
                pull = self._pull()
        return m

    def explains(self, m):
        """How much the reading ``m`` explains beyond chance, in nats: lines by their look, strips, and colours."""
        self.learn(m, (OPINIONS[0] + OPINIONS[1]) / 2)        # every reading is judged from the same opinion
        n, z, same, out = (1 + m) / 2, self.logit(), (1 + m[self.a] * m[self.b]) / 2, 0.0
        for k in (THICK, THIN, STEP):
            j = self.oxide == k
            v, y = self.size[j], same[j]
            if v.sum() < 20:
                continue
            r = np.average(np.r_[n[self.a[j]], n[self.b[j]]], weights=np.r_[v, v])
            c = np.clip(r * r + (1 - r) * (1 - r), 0.02, 0.98)                       # equal sides if types were dealt out at random
            out += (v * (y * np.log(_sigmoid(z[j]) / c + 1e-9) + (1 - y) * np.log(_sigmoid(-z[j]) / (1 - c) + 1e-9))).sum()
        j = self.oxide == STEP                                # both ways of joining the oxides explain the steps; this tells them apart
        out += SAME_AT_STEPS * (self.size[j] * (2 * same[j] - 1)).sum()
        for p, q, v in ((*self.strips, 2.5), self.parts[:3]):
            if len(p):
                out += (v * (m[p] * m[q] - np.r_[m[p], m[q]].mean() ** 2)).sum() / 2
        for side in (self.thick[self.at] < 0, self.thick[self.at] >= 0):
            w = self.weight * side
            if w.sum() > 0:
                full = self.belongs.T @ w
                out += (w.sum() * _entropy((w * n[self.at]).sum() / w.sum()) - (full * _entropy(self.belongs.T @ (w * n[self.at]) / (full + 1e-9))).sum()) / 100
        return out - 60 * self.wider(m, self.parts)

    def readings(self, two_sides, seeds, *, short=12, keep=10):
        """[(what it explains, types)] of the most promising starts, both ways round and with the oxides joined either way.

        Every start is followed for ``short`` rounds, and the ``keep`` best of each direction to the end. Groups of colours
        agree better with the mean colours of the regions, single lines with the colours beside them; so both are tried.
        """
        tried = []
        for opinion, by in ((OPINIONS[0], self.x), (OPINIONS[1], self.x), (OPINIONS[1], self.x_mean)):
            for groups in FIRST:
                for seed in seeds:
                    x = 0.8 * self.start(by, opinion, groups, seed, two_sides)
                    for thin in (1, -1):
                        for way in (1, -1):
                            m = self.settle(way * np.where(self.thick < 0, thin * x, x), opinion, rounds=short)
                            tried.append((self.explains(m), m, opinion))
        tried.sort(key=lambda r: -r[0])
        first, out = tried[0][1], []
        for side in (1, -1):
            for _, m, opinion in [r for r in tried if side * (self.weight * (r[1] * first)[self.at]).sum() > 0][:keep]:
                m = self.settle(m, opinion, alone=0)
                out.append((self.explains(m), m))
        return out


def together(readings, weight):
    """One reading from those of several groupings: the best one of each, all in the direction for which most speaks in sum.

    A reading and its opposite explain nearly the same, but for the open field. So the direction is not left to each
    grouping: two that disagree would cancel out. ``weight``: of every region.
    """
    first = max(readings[0], key=lambda r: r[0])[1]
    sides = []
    for side in (1, -1):
        found = [max((r for r in q if side * (weight * r[1] * first).sum() > 0), key=lambda r: r[0], default=None) for q in readings]
        if all(found):
            sides.append((sum(r[0] for r in found), side, np.mean([r[1] for r in found], axis=0)))
    return max(sides)[2]


def alternatives(readings, weight, *, most=4, alike=0.85):
    """The readings of several groupings that really differ, each the mean of what the groupings make of it; most explaining first.

    A reading and its opposite count as one. ``weight``: of every region."""
    def like(p, q):
        return (weight * p * q).sum() / max(np.sqrt((weight * p * p).sum() * (weight * q * q).sum()), 1e-9)
    out = []
    for _, m in sorted((r for q in readings for r in q), key=lambda r: -r[0]):
        if len(out) == most:
            break
        if any(abs(like(m, q)) > alike for q in out):
            continue
        near = [m]
        for q in readings:
            _, r = max(((e, r) for e, r in q if abs(like(m, r)) > alike), key=lambda r: r[0], default=(0, None))
            if r is not None:
                near.append(np.sign(like(m, r)) * r)
        out.append(np.mean(near, 0))
    return out

"""Thin and thick oxide, told by the outlines between surfaces.

A metal gate process opens the thick oxide only where something happens: at a gate and at a contact. The step at the edge of
an opening is steep and shows as a black line. The edge of a diffusion or of a well below one and the same oxide is a much
fainter line, although the colours differ on its two sides. So the lines tell which of the marked colours belong to thin oxide.
Nobody has to say it, and the rest follows: wide metal over thin oxide is a gate, a narrow wire over it is a contact, and
metal over thick oxide does nothing but cross.
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from scipy import sparse

from .wells import gate_widths, run_length

BLACK = 44.0             # lightness; the edge of an opening is darker, other outlines are lighter


class Shadow(NamedTuple):
    """How dark it is beside metal where the edge of an opening runs there, and how that is measured.

    Metal throws a shadow of its own. In some photographs its darkest point is lighter than the edge of an opening; in others it is
    as dark but narrower, so that only the way from the metal to the region as a whole (``mean``) tells one from the other."""
    level: float = BLACK
    mean: bool = False


SOFT = 12.0              # levels over which the vote of an outline fades in
COLOUR = 2.0             # weight of a region's own colour against the lines around it
ROUNDS = 12              # of reading the regions by their colours and the colours by their regions
WIDEST, SHORTEST = 32, 4    # px; an outline that says something about the oxide is at most so wide and at least so long
FEW = 300                # px of a colour with outlines around them that count as much as the colours like it
ALIKE = 0.15             # distance of two colours (Bhattacharyya) at which one tells little about the other


def _alike(samples):
    """How much two samples look the same, 0 to 1, by colour alone."""
    mu = np.array([s[1][:3] for s in samples])
    cov = np.array([s[2][:3, :3] for s in samples])
    mean = (cov[:, None] + cov[None]) / 2
    u = mu[:, None] - mu[None]
    det = np.linalg.slogdet(cov)[1]
    d = np.einsum("ijk,ijkl,ijl->ij", u, np.linalg.inv(mean), u) / 8 + 0.5 * (np.linalg.slogdet(mean)[1] - (det[:, None] + det[None]) / 2)
    k = np.exp(-d / ALIKE)
    np.fill_diagonal(k, 0)
    return k


def black_level(dark, px, *, darkest=57, share=0.045, valley=0.6):
    """The lightness that parts the black lines of this photograph from its faint ones, or None if it shows no black lines.

    ``dark``: lightness of every line, ``px``: its length. Where both kinds show there are two peaks with a valley between.
    """
    h = np.convolve(np.histogram(dark, np.arange(0, 131, 5), weights=px)[0], [0.25, 0.5, 0.25], "same")
    h /= max(h.sum(), 1e-9)
    if h[:round(darkest / 5)].sum() < share:                 # the optics did not make the edges of openings dark
        return None
    best = None
    for i in range(3, 16):
        low, high = h[:i].max(), h[i + 1:].max()
        if h[i] < valley * min(low, high) and low > 0.02 and (best is None or h[i] / min(low, high) < best[0]):
            best = h[i] / min(low, high), 5.0 * i + 2.5
    return best[1] if best else BLACK


def outline_darkness(light, runs, at):
    """Lightness of the darkest line between the two regions of every run in ``at``."""
    soft = cv2.GaussianBlur(light, (3, 3), 0)
    out = np.empty(len(at), np.float32)
    for j, i in enumerate(at):
        s, e, a, b = int(runs.s[i]), int(runs.e[i]) + 1, int(runs.p0[i]), int(runs.p1[i]) + 1
        out[j] = np.median((soft[s:e, a:b] if runs.axis[i] == 0 else soft[a:b, s:e].T).min(0))
    return out


def beside_darkness(light, metal, runs, at, *, mean=False):
    """The same for runs over metal: the darkest line on either side of the metal, two columns; or with ``mean`` how dark the
    way from the metal to the region is as a whole. The shadow of the metal is as dark as the edge of an opening, but narrower."""
    soft = light if mean else cv2.GaussianBlur(light, (3, 3), 0)
    out = np.full((len(at), 2), 255, np.float32)
    for j, i in enumerate(at):
        s, e, a, b = int(runs.s[i]), int(runs.e[i]) + 1, int(runs.p0[i]), int(runs.p1[i]) + 1
        v, m = (soft[s:e, a:b], metal[s:e, a:b] > 0) if runs.axis[i] == 0 else (soft[a:b, s:e].T, metal[a:b, s:e].T > 0)
        k = m.any(0)
        if k.any():
            v, m = v[:, k].astype(np.float32), m[:, k]
            before, behind = np.cumsum(m, 0) == 0, np.cumsum(m[::-1], 0)[::-1] == 0
            if mean:
                out[j] = [np.median(np.where(q, v, 0).sum(0) / np.maximum(q.sum(0), 1)) for q in (before, behind)]
            else:
                out[j] = [np.median(np.where(q, v, 255).min(0)) for q in (before, behind)]
    return out


def _colours_and_lines(tiles, stats, runs, which, known, samples, largest=20, widest=16, least=8):
    """What ``thickness`` and ``learned_level`` start from: the colours of every region and the lines between regions of clear colour."""
    n, k = len(stats), len(samples)
    on = known & (tiles > 0)
    count = np.bincount(tiles[on].astype(np.int64) * k + which[on], minlength=n * k).reshape(n, k).astype(float)
    of = count / np.maximum(count.sum(1, keepdims=True), 1)
    sure = count.sum(1) > 0.6 * np.maximum(stats[:, 4], 1)
    at = np.flatnonzero((runs.a != runs.b) & (runs.metal == 0) & (runs.e - runs.s <= widest) & (runs.length >= least))
    a, b = runs.a[at], runs.b[at]
    like = _alike(samples)
    like /= np.maximum(like.sum(1, keepdims=True), 0.3)
    big = 1 + np.argsort(-stats[1:, 4])[:largest]
    return n, count, of, at, a, b, sure[a] & sure[b], like, _field_samples(of[big])


def learned_level(light, tiles, stats, runs, which, known, samples, usual, *, levels=np.arange(30, 91, 2.5), least=0.1, better=1.25, thin=0.05,
                  near=0.9):
    """The level that parts black lines from faint ones, learned from this photograph; ``usual`` if that is not clearly worse.

    Every level sorts the colours into those of thin and those of thick oxide, as ``thickness`` does. If the level is right the
    lines agree: black between a thin and a thick colour, faint between two of a kind. How far one tells the other (their mutual
    information, in nats) is measured for every level and the most telling one is taken, or the middle of those around it that
    tell ``near`` as much. A photograph where no level tells much, or where next to nothing would be thin oxide, keeps ``usual``.
    """
    _, count, of, at, a, b, both, like, field = _colours_and_lines(tiles, stats, runs, which, known, samples)
    if not both.any() or field.all():
        return usual
    dark, px, a, b = outline_darkness(light, runs, at[both]), np.minimum(runs.length[at[both]], 60).astype(float), a[both], b[both]
    area = count.sum(0) / max(count.sum(), 1)

    def told(level):
        w = of[a].T @ (of[b] * (np.clip((dark - level) / SOFT, -1, 0.35) * px)[:, None])
        w = w + w.T
        x = _settle(np.where(field, 1.0, 0.0), lambda x: w @ x / 30 + like @ x, field)
        side = (of @ x)[a] * (of @ x)[b]
        clear = np.abs(side) > 0.1
        t = np.histogram2d(side[clear] < 0, dark[clear] < level, bins=[[-0.5, 0.5, 1.5]] * 2, weights=px[clear])[0] + 1e-9
        t /= t.sum()
        return float((t * np.log(t / (t.sum(1, keepdims=True) * t.sum(0, keepdims=True)))).sum()), float(area[x < -0.2].sum())
    found = [(*told(level), float(level)) for level in levels]
    clear, share, level = max(found)
    if clear < least or share < thin or clear <= better * told(usual)[0]:
        return usual
    first = last = [v for *_, v in found].index(level)
    while first and found[first - 1][0] >= near * clear:
        first -= 1
    while last + 1 < len(found) and found[last + 1][0] >= near * clear:
        last += 1
    return (found[first][2] + found[last][2]) / 2


def over_metal(runs, widest=WIDEST, least=SHORTEST):
    """The runs that lead over metal from one region to another."""
    return np.flatnonzero((runs.a != runs.b) & (runs.metal > 0) & (runs.e - runs.s <= runs.metal + 2 * widest) & (runs.length >= least))


def lies_in(runs, at, where, half=0.5):
    """Which of the runs ``at`` over metal cross it at ``where`` for the most part."""
    out = np.zeros(len(at), bool)
    for j, i in enumerate(at):
        u, v = slice(int(runs.s[i]), int(runs.e[i]) + 1), slice(int(runs.p0[i]), int(runs.p1[i]) + 1)
        box = where[u, v] if runs.axis[i] == 0 else where[v, u]
        out[j] = box.sum() > half * runs.metal[i] * runs.length[i]
    return out


def drawn_as_gates(metal, drawn, *, long=5.0, full=0.5):
    """The pixels of metal that is as wide as a gate over a stretch at least ``long`` times that wide: nothing else is drawn like that.

    ``drawn``: the least and the greatest width of a gate (wells.gate_widths). Wires are narrower; supply rails and pads are wider.
    """
    whole = cv2.morphologyEx(metal, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    width = np.minimum(run_length(whole, 1), run_length(whole, 0))
    n, piece, st, _ = cv2.connectedComponentsWithStats(((width >= drawn[0]) & (width < drawn[1]) & (metal > 0)).astype(np.uint8), connectivity=4)
    size, across = np.maximum(st[:, 2], st[:, 3]), np.minimum(st[:, 2], st[:, 3])
    good = (size >= long * drawn[0]) & (across <= 1.6 * drawn[1]) & (st[:, 4] >= full * size * drawn[0])
    good[0] = False
    return good[piece]


def thickness(light, metal, tiles, stats, runs, which, known, samples, *, black=BLACK, by_metal=BLACK, beside=None, gates=None, largest=20,
              widest=WIDEST, least=SHORTEST):
    """(per sample, per region): -1 (thin oxide) to +1 (thick). ``which`` sample every pixel looks like, where that is ``known``.

    Two regions with a black line in between have oxide of different thickness, with a faint one the same. The largest
    regions of a die are open field. Colours that no line speaks about go with those that they look like. In the end every
    region is read together with its neighbours, so that a scrap of no clear colour follows from the lines around it.
    ``by_metal``: how dark a black line is beside metal; None if that is not known yet, then only bare silicon is asked.
    ``beside``: ``beside_darkness`` of all runs ``over_metal``, if it is known already or measured in another way.
    ``gates``: pixels of metal that lies over thin oxide for another reason (``drawn_as_gates``). What faces it without a black
    line in between is thin as well.
    """
    n, count, of, at, a, b, both, like, field = _colours_and_lines(tiles, stats, runs, which, known, samples, largest, widest, least)
    vote = np.clip((outline_darkness(light, runs, at) - black) / SOFT, -1, 0.35) * np.minimum(runs.length[at], 60)
    w = of[a[both]].T @ (of[b[both]] * vote[both, None])
    w = w + w.T
    x = _settle(np.where(field, 1.0, 0.0), lambda x: w @ x / 30 + like @ x, field)
    # Beside metal as well: one black line on the way over it leads into an opening, two lead in and out again.
    over = over_metal(runs, widest, least) if by_metal is not None else np.empty(0, int)
    if beside is None or by_metal is None:
        beside = beside_darkness(light, metal, runs, over)
    side = np.clip((beside - (by_metal or 0)) / SOFT, -1, 1)
    a, b = np.r_[a, runs.a[over]], np.r_[b, runs.b[over]]
    vote = np.r_[vote, np.clip(side[:, 0] * side[:, 1], -1, 0.35) * np.minimum(runs.length[over], 60)]
    pull = sparse.coo_matrix((np.r_[vote, vote] / 30, (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    told = np.zeros(n)
    if gates is not None and len(over):
        at = over[lies_in(runs, over, gates)]
        px = np.minimum(runs.length[at], 60) / 30
        there = side[np.isin(over, at)]
        told = -np.bincount(runs.a[at], there[:, 0] * px, n) - np.bincount(runs.b[at], there[:, 1] * px, n)
    trust = COLOUR * np.minimum(count.sum(1) / 100, 1) * (count.sum(1) / np.maximum(stats[:, 4], 1))
    y = np.tanh(trust * (of @ x))
    for _ in range(ROUNDS):
        y = _settle(y, lambda y: trust * (of @ x) + pull @ y + told)
        # What the lines around all regions of one colour say about it, without that colour having a say. If they
        # disagree, the colour means little; if there are few, it goes with those that it looks like.
        around = np.tanh(pull @ y + told)
        heard = of * np.minimum(count.sum(1), 200)[:, None] * (np.abs(around) > 0.3)[:, None]
        x = np.where(field, 1.0, (heard.T @ around + FEW * (like @ x)) / (heard.sum(0) + FEW))
    return x, y


def _field_samples(of, *, levels=(0.5, 0.35, 0.25, 0.15)):
    """Which samples show open field: those that make up much of one of the largest regions. ``of``: share of every sample in these.

    With many samples several share one surface, and none of them makes up half of a region any more. So the level is
    lowered until the samples found cover most of every second region."""
    for level in levels:
        field = of.max(0, initial=0) > level
        if (of[:, field].sum(1) > 0.5).mean() >= 0.5:
            break
    return field


def _settle(x, field_of, fixed=None):
    """The mean field solution next to ``x``."""
    for _ in range(500):
        new = np.tanh(field_of(x))
        if fixed is not None:
            new[fixed] = x[fixed]
        done = np.abs(new - x).max() < 1e-4
        x = 0.5 * x + 0.5 * new
        if done:
            break
    return x


def _along(light, y, x, to, steps, mean):
    """The darkest point on the straight way from every (y, x) to its goal in ``to``, or the mean of the way."""
    soft = light if mean else cv2.GaussianBlur(light, (3, 3), 0)
    out = np.zeros(len(y), np.float32) if mean else np.full(len(y), 255, np.float32)
    for t in np.linspace(0, 1, steps):
        v = soft[np.rint(y + t * (to[:, 0] - y)).astype(int), np.rint(x + t * (to[:, 1] - x)).astype(int)].astype(np.float32)
        out = out + v / steps if mean else np.minimum(out, v)
    return out


def around_metal(light, thick, tiles, metal, *, black=BLACK, mean=False, edge=2, reach=14, along=3.0, unlike=0.2, least=0.02):
    """-1 (thin) to +1 (thick) for every pixel of metal, by the regions that face it on both sides; 0 where none does.

    ``thick`` is the reading of every region. If a black line lies between metal and region, up to ``reach`` px away, the
    metal is on the other side of a step. An opening goes around its contact or gate: if one side is thick (over ``unlike``)
    that side counts, and the other belongs to a neighbour. The second result is the reading of the thinner side.
    ``mean``: ``black`` is about the way to the region as a whole, not about its darkest point.
    """
    away, near = cv2.distanceTransformWithLabels((tiles == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    y, x = np.nonzero(tiles)
    at = np.zeros((near.max() + 1, 2), np.int32)
    at[near[y, x]] = np.c_[y, x]
    face = (cv2.dilate(metal, np.ones((2 * edge + 1, 2 * edge + 1), np.uint8)) & (1 - metal)) > 0
    y, x = np.nonzero(face & (away <= reach))
    to = at[near[y, x]]
    dark = _along(light, y, x, to, 9, mean)
    v, w = np.zeros(metal.shape, np.float32), np.zeros(metal.shape, np.float32)
    w[y, x] = 1
    v[y, x] = thick[tiles[to[:, 0], to[:, 1]]] * np.clip((dark - black) / SOFT, -1, 1)
    d = cv2.GaussianBlur(w, (0, 0), along)
    m = np.where(face & (d > least), cv2.GaussianBlur(v, (0, 0), along) / np.maximum(d, 1e-6), np.nan)
    (l, r, wide), (o, u, high) = _both_sides(m, metal), (z.T for z in _both_sides(m.T, metal.T))
    one, two = np.where(wide <= high, l, o), np.where(wide <= high, r, u)
    one, two = np.where(np.isnan(one), two, one), np.where(np.isnan(two), one, two)
    most = np.maximum(one, two)
    out = np.where(most > unlike, most, (one + two) / 2)
    return tuple(np.where(metal > 0, np.nan_to_num(v), 0).astype(np.float32) for v in (out, np.minimum(one, two)))


def between_openings(opened, thinner, metal, *, limit=-0.2, least=(12, 6), past=(4, 14), instead=0.3):
    """``opened`` without the places where a wire runs between the openings of two neighbours.

    The opening of a contact ends on both sides of the wire at the same place. Where only one side ends, at either end,
    each side has an opening of its own.
    """
    whole = cv2.morphologyEx(metal, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    across, up = run_length(whole, 1), run_length(whole, 0)
    width = np.minimum(across, up)
    n, piece, st, _ = cv2.connectedComponentsWithStats(((opened < limit) & (metal > 0)).astype(np.uint8), connectivity=4)
    found = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if max(w, h) >= least[0] and area >= least[0] * least[1]:
            box = slice(y, y + h), slice(x, x + w)
            found.append((i, x, y, w, h, float(np.median(width[box][piece[box] == i])), bool(np.median(across[box]) > np.median(up[box]))))
    drawn = gate_widths([q[5] for q in found])
    out = opened.copy()
    for i, x, y, w, h, wide, flat in found:
        if drawn is not None and wide >= drawn[0]:
            continue
        sides = []
        for a, b in ((-past[1], -past[0]), (past[0], past[1])):
            u = (x if a < 0 else x + w, x if a < 0 else x + w, 0, 0) if flat else (0, 0, y if a < 0 else y + h, y if a < 0 else y + h)
            k = (slice(y, y + h), slice(max(u[0] + a, 0), max(u[1] + b, 0))) if flat else (slice(max(u[2] + a, 0), max(u[3] + b, 0)), slice(x, x + w))
            on = metal[k] > 0
            sides.append(on.mean() > 0.4 and thinner[k][on].mean() < limit and opened[k][on].mean() > -limit)
        if all(sides):
            box = slice(y, y + h), slice(x, x + w)
            out[box][piece[box] == i] = instead
    return out


def _both_sides(v, metal):
    """``v`` at the last pixel before and the first behind the metal in the row of every pixel, and the width of the metal there."""
    h, w = metal.shape
    x = np.broadcast_to(np.arange(w), (h, w))
    first = np.maximum.accumulate(np.where(metal == 0, x, 0), 1)
    last = np.minimum.accumulate(np.where(metal == 0, x, w - 1)[:, ::-1], 1)[:, ::-1]
    y = np.arange(h)[:, None]
    return v[y, first], v[y, last], last - first


def bridged(opened, metal, *, limit=-0.2, half=0.6):
    """Metal over thin oxide, with the straight stretches in between where only one side shows it (or neither clearly).

    Source or drain may lie below thick oxide on one side of the gate.
    """
    thin, may = (opened < limit) & (metal > 0), (opened < half) & (metal > 0)
    return thin | between(thin, may) | between(thin.T, may.T).T


def thin_beside(light, thick, tiles, metal, over, *, unclear=0.5, reach=8, black=BLACK, mean=False, share=0.6, least=8, sure=-0.6):
    """``thick`` with the regions of unclear oxide that lie beside metal over thin oxide (``over``), without a black line between."""
    over = cv2.dilate(over.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0                  # up to the very edge of the metal
    away, near = cv2.distanceTransformWithLabels(1 - metal, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    my, mx = np.nonzero(metal)
    at = np.zeros((near.max() + 1, 2), np.int32)
    at[near[my, mx]] = np.c_[my, mx]
    inner = cv2.erode((tiles > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    y, x = np.nonzero((tiles > 0) & (inner == 0) & (away <= reach) & (np.abs(thick)[tiles] < unclear))
    to = at[near[y, x]]
    r, n = tiles[y, x], len(thick)
    yes = over[to[:, 0], to[:, 1]] & (_along(light, y, x, to, 7, mean) > black)
    k, m = np.bincount(r, yes, n), np.bincount(r, minlength=n)
    return np.where((k >= least) & (k >= share * m), np.minimum(thick, sure), thick)


def between(on, may):
    """Where a row of ``may`` runs on without a break from one pixel that is ``on`` to another."""
    w = np.arange(on.shape[1])
    before = np.maximum.accumulate(np.where(on, w, -1), 1) > np.maximum.accumulate(np.where(may, -1, w), 1)
    after = np.maximum.accumulate(np.where(on, w[::-1], -1)[:, ::-1], 1)[:, ::-1] > np.maximum.accumulate(np.where(may, -1, w[::-1])[:, ::-1], 1)[:, ::-1]
    return before & after & may


def gate_votes(metal, opened, q, free, *, limit=-0.2, half=0.6, long=24, off=(3, 13), least=25, sure=0.25, tip=14, band=6):
    """[(x, y, is it inside a well?, sign of the colour there)] at the gates: they tell the type of the body around them.

    A gate is longer than its channel is wide. In its opening the bare body shows around both ends of the metal, and source
    and drain, of the other type, beside its middle. How far the opening reaches beyond the channel differs from gate to
    gate, so the body's colour is looked for in a band that moves along the metal near each end. Both ends have to show it.
    """
    whole = cv2.morphologyEx(metal, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    across, up = run_length(whole, 1), run_length(whole, 0)
    width = np.minimum(across, up)
    thin = ((opened < limit) & (metal > 0)).astype(np.uint8)

    def pieces_of(thin):
        n, piece, st, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=4)
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in st[i])
            if max(w, h) >= long and area >= long * 8:
                box = slice(y, y + h), slice(x, x + w)
                yield x, y, w, h, float(np.median(width[box][piece[box] == i]))
    widths = [p[4] for p in pieces_of(thin)]
    if not widths:
        return []
    # A contact as long as its strip says the same about the body as a gate does; gates of a known width are surer, though.
    drawn = gate_widths(widths) or (0.6 * np.median(widths), 2.5 * np.median(widths))
    line = int(drawn[0]) | 1                                 # steps in the oxide part the reading: shorter than a gate is wide
    joined = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, np.ones((line, line), np.uint8)) & (metal > 0)
    may = (opened < half) & (metal > 0)                      # source or drain may lie below thick oxide on one side of the gate
    pieces = list(pieces_of(joined | between(thin > 0, may) | between(thin.T > 0, may.T).T))

    def colour(k):
        k = slice(max(k[2], 0), max(k[3], 0)), slice(max(k[0], 0), max(k[1], 0))
        on = free[k] > 0
        return float(q[k][on].mean()) if on.sum() >= least and metal[k].mean() <= 0.1 else 0.0

    out = []
    for x, y, w, h, wide in pieces:
        if not drawn[0] <= wide <= drawn[1]:
            continue
        flat = w > h                                         # the metal runs along x
        length, wide = max(w, h), min(w, h)
        third = length // 3
        near, far = (-off[1], -off[0]), (wide + off[0], wide + off[1])
        at = lambda u, v: (x + u[0], x + u[1], y + v[0], y + v[1]) if flat else (x + v[0], x + v[1], y + u[0], y + u[1])     # noqa: E731
        middle = lambda k: ((k[0] + k[1]) // 2, (k[2] + k[3]) // 2)      # noqa: E731
        sides = [(colour(k), k) for k in (at((third, length - third), v) for v in (near, far))]
        sides = [(v, k) for v, k in sides if abs(v) > sure]
        kind = {np.sign(v) for v, _ in sides}
        if len(kind) != 1:
            continue
        kind = kind.pop()
        ends = []
        for v in (near, far):
            for start in (-off[1], length - tip):
                bands = [at((u, u + band), v) for u in range(start, start + tip + off[1] - band + 1, 2)]
                ends.append((start > 0, *max(((-kind * colour(k), k) for k in bands), key=lambda e: e[0])))
        ends = [(last, -kind * v, k) for last, v, k in ends if v > sure]
        if len({last for last, _, _ in ends}) == 2:
            out += [(*middle(k), bool(kind > 0), int(np.sign(v))) for v, k in sides + [e[1:] for e in ends]]
    return out


def rims(light, metal, tiles, thin, *, bright=75, edge=4, reach=15, close=8, area=(40, 900), long=10, black=50, ringed=0.6):
    """Regions for the bare rims around contacts that are too narrow to have become one: label image, 0 elsewhere.

    A contact at the end of a wire shows no more of its strip than a rim between the metal and the black line around the
    opening. ``thin`` (per pixel) tells where the surface has a colour of thin oxide. A rim starts beside the metal and has
    the black line along its outer side. A region that lies inside a rim is a piece of it, any other keeps its place.
    """
    smooth = cv2.GaussianBlur(light, (3, 3), 0)
    off = cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 5)
    on = (off >= edge) & (off <= reach) & (smooth >= bright)
    n, part, st, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=4)
    inside = np.bincount(tiles[on], minlength=tiles.max() + 1) >= 0.8 * np.bincount(tiles.ravel(), minlength=tiles.max() + 1)
    sums = [np.bincount(part.ravel(), weights=v.ravel().astype(np.float64), minlength=n) for v in (thin, (tiles > 0) & ~inside[tiles])]
    first = np.full(n, np.inf)
    np.minimum.at(first, part[on], off[on])
    good = (st[:, 4] >= area[0]) & (st[:, 4] <= area[1]) & (np.maximum(st[:, 2], st[:, 3]) >= long) & (first <= close) \
        & (sums[0] > 0.5 * st[:, 4]) & (sums[1] == 0)
    good[0] = False
    out, count, pad = np.zeros(tiles.shape, np.int32), 0, 8
    for i in np.flatnonzero(good):
        x, y, w, h = (int(v) for v in st[i, :4])
        q = slice(max(y - pad, 0), y + h + pad), slice(max(x - pad, 0), x + w + pad)
        p = part[q] == i
        beyond = (cv2.dilate(p.astype(np.uint8), np.ones((2 * pad - 3, 2 * pad - 3), np.uint8)) > 0) & ~p & (off[q] > np.median(off[q][p]) + 1)
        dark = cv2.morphologyEx(smooth[q], cv2.MORPH_ERODE, np.ones((5, 5), np.uint8)) <= black
        if beyond.sum() < 1.2 * max(w, h) or dark[beyond].mean() < ringed:
            continue
        count += 1
        out[q][p] = count
    return out


def with_rims(tiles, stats, links, rim):
    """The regions with ``rim`` added; a region that lies inside a rim is taken into it. Same three arrays as ``make_tiles``."""
    n = len(stats)
    out = np.where(rim > 0, rim + n - 1, tiles)
    eaten = np.setdiff1d(np.unique(tiles[rim > 0]), [0])
    out[np.isin(tiles, eaten) & (rim == 0)] = 0
    old = np.unique(np.r_[0, out[out > 0]])
    to = np.zeros(old[-1] + 1, np.int32)
    to[old] = np.arange(len(old))
    links = np.r_[links, -1 - n - np.arange(rim.max())][old]
    out = to[out]
    st = np.zeros((len(old), 5), stats.dtype)
    st[0] = stats[0]
    known = old < n
    st[known] = stats[old[known]]
    ys, xs = np.nonzero(rim)
    v, m = rim[ys, xs], int(rim.max()) + 1
    lo, hi = np.full((2, m), np.iinfo(np.int64).max), np.full((2, m), -1)
    for k, u in enumerate((xs, ys)):
        np.minimum.at(lo[k], v, u)
        np.maximum.at(hi[k], v, u)
    i = np.flatnonzero(~known)
    k = old[i] - n + 1
    st[i] = np.stack([lo[0, k], lo[1, k], hi[0, k] - lo[0, k] + 1, hi[1, k] - lo[1, k] + 1, np.bincount(v, minlength=m)[k]], 1)
    return out, st, links


def without_faint_lines(tiles, stats, links, ridge, runs, thick, colour, *, none=8.0, widest=8, sure=0.3, sign=0.3, share=0.05, few=20,
                        across=0.6, least=8):
    """The regions with those joined that no line parts, or only a faint one.

    A step in the oxide shows as a black line, a junction as a grey one. Where there is no line it is one surface, whatever
    its colours are (``none``: strength up to which there is no line): beside metal they drift, as if p became n there. With the same colour and the same oxide on both sides a
    faint line is no more than a small step. How faint is taken from the photograph: p and n below one oxide have a line
    between them too, and nearly all of those are stronger.
    ``runs``: what lies side by side, narrow strips as well; ``colour``: p or n per region, the sign tells which.
    Returns the three arrays of ``make_tiles`` and the number of joins; joined regions keep one number, the line is filled.
    """
    a, b = runs.a, runs.b
    at = np.flatnonzero((a != b) & (runs.metal == 0) & (runs.e - runs.s <= widest))
    if not len(at):
        return tiles, stats, links, 0
    line = np.empty(len(at), np.float32)
    for j, i in enumerate(at):
        u, v = slice(int(runs.s[i]), int(runs.e[i]) + 1), slice(int(runs.p0[i]), int(runs.p1[i]) + 1)
        line[j] = np.median((ridge[u, v] if runs.axis[i] == 0 else ridge[v, u].T).max(0))
    n = len(stats)
    lo, hi = np.minimum(a[at], b[at]).astype(np.int64), np.maximum(a[at], b[at])
    _, first, pair = np.unique(lo * n + hi, return_index=True, return_inverse=True)
    along = np.bincount(pair, runs.length[at])
    line = np.bincount(pair, runs.length[at] * line) / along
    side = np.where(runs.axis[at] == 1, 3, 2)
    size = np.minimum(stats[a[at], side], stats[b[at], side])[first]
    lo, hi = lo[first], hi[first]
    told = np.minimum(np.abs(colour[lo]), np.abs(colour[hi])) > sign
    other = colour[lo] * colour[hi] < 0
    join = (line < none) & (along >= least)
    for q in (np.maximum(thick[lo], thick[hi]) < -sure, np.minimum(thick[lo], thick[hi]) > sure):
        if (q & other & told & (line >= none)).sum() >= few:
            level = np.quantile(line[q & other & told & (line >= none)], share)
            join |= q & ~other & told & (line < level) & (along >= across * size)
    join = join[pair]
    out = tiles.copy()
    for i in at[join]:
        u, v = slice(int(runs.s[i]), int(runs.e[i]) + 1), slice(int(runs.p0[i]), int(runs.p1[i]) + 1)
        gap = out[u, v] if runs.axis[i] == 0 else out[v, u]
        gap[gap == 0] = a[i]
    _, g = sparse.csgraph.connected_components(sparse.csr_matrix((np.ones(join.sum()), (a[at[join]], b[at[join]])), (n, n)), directed=False)
    first = np.full(g.max() + 1, n)
    np.minimum.at(first, g, np.arange(n))
    keep = np.unique(first)
    to = np.searchsorted(keep, first[g]).astype(np.int32)
    st = stats[keep].copy()
    lo, hi, area = np.full((len(keep), 2), np.iinfo(np.int32).max), np.zeros((len(keep), 2), int), np.zeros(len(keep), int)
    np.minimum.at(lo, to, stats[:, :2])
    np.maximum.at(hi, to, stats[:, :2] + stats[:, 2:4])
    np.add.at(area, to, stats[:, 4])
    st[1:, :2], st[1:, 2:4], st[1:, 4] = lo[1:], (hi - lo)[1:], area[1:]
    return to[out], st, links[keep], int(join.sum())


def open_beside(opened, light, metal, rim, *, reach=10, share=0.6, widest=40, sure=-0.6, limit=-0.25, black=BLACK, wire=26, edge=9):
    """``opened`` with the metal beside every rim marked: the opening whose rim it is goes on below that metal.

    The other side of the metal may lie flush with the opening: then the black line follows the metal there. Or the wire
    comes in from that side, and there is more metal than a wire is wide. A wire that passes by has neither. Of two metals
    beside one rim, it belongs to the one that is known to lie over thin oxide, else to the nearer one.
    """
    out = opened.copy()
    soft = cv2.GaussianBlur(light, (3, 3), 0)
    n, part, st, _ = cv2.connectedComponentsWithStats((rim > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        flat = w >= h
        M, R, W, S, T = (metal, part, out, soft, opened) if flat else (metal.T, part.T, out.T, soft.T, opened.T)
        u0, u1, v0, v1 = (x, x + w, y, y + h) if flat else (y, y + h, x, x + w)
        found = []
        for step in (-1, 1):
            gap, across, far, thin = [], [], [], []
            for u in range(u0, u1):
                on = np.flatnonzero(R[v0:v1, u] == i)
                if not len(on):
                    continue
                v = v0 + int(on[0] if step < 0 else on[-1])
                k = next((k for k in range(1, reach + 1) if 0 <= v + step * k < len(M) and M[v + step * k, u]), None)
                if k is None:
                    gap.append(np.inf)
                    continue
                a = b = v + step * k
                while 0 <= b < len(M) and M[b, u] and abs(b - a) <= widest:
                    b += step
                gap.append(k)
                thin.append(T[max(a - 5, 0):a + 1, u].min() < limit if step < 0 else T[a:a + 6, u].min() < limit)
                across.append((u, min(a, b + 1), max(a + 1, b)))
                far.append(int(S[max(b - edge + 1, 0):b + 1, u].min() if step < 0 else S[b:b + edge, u].min()) if 0 <= b < len(M) else 255)
            if gap and np.isfinite(gap).mean() >= share:
                found.append((np.mean(thin) <= 0.5, np.median(gap), across, far))
        if found:
            _, _, across, far = min(found, key=lambda q: q[:2])
            wide = np.median([b - a for _, a, b in across])
            if wide <= widest and (wide > wire or np.median(far) <= black):
                for u, a, b in across:
                    W[a:b, u] = np.minimum(W[a:b, u], sure)
    return out

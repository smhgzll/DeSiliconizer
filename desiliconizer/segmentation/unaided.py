"""Colour samples without a person: which surfaces a die shows, and which of them are p and which are n silicon.

A person marks samples because colours differ from die to die. What does not differ is how the surfaces lie to each other:

* metal is brighter than all silicon, with a step in lightness in between;
* in metal gate CMOS an outline parts silicon of opposite type nearly always: p+ lies in the n substrate, n+ in a p well,
  and a well in the substrate. Only a step in the oxide looks like an outline as well;
* a strip that goes on straight below a wire is of one type.

So the regions are put into groups of like colour, and the groups are parted into two sides with as much outline between
the sides as possible (a maximum cut). Which side is n follows from the open field around the circuit, which is substrate.
The result is a list of samples like the one a person gives; it can be looked at and corrected in the same way.
"""
from __future__ import annotations

import cv2
import numpy as np

from .line_model import GROUPINGS, LineModel, alternatives, together

FAR = 16                              # px from the metal; from here on it no longer matters
SCALE = np.float32([1 / 8, 1 / 4, 1 / 4, 1 / 5])      # what counts as one step of lightness, a, b and distance
GROUPS = 64                           # surfaces to tell apart before p and n are known
SAMPLES = 120                         # and afterwards; with 64 the CD4035A lost a tenth of its regions
LONGEST = 60.0                        # px; one long outline says no more than this
NONE = np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)


def _kmeans(x, k, tries=3, seed=1):
    """(group of every row, middle of every group)"""
    if len(x) < 2:                                           # OpenCV takes a single row for a column of numbers
        return np.zeros(len(x), int), np.asarray(x, np.float32)
    cv2.setRNGSeed(seed)
    k = min(k, len(x))
    _, at, mid = cv2.kmeans(x.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-3), tries, cv2.KMEANS_PP_CENTERS)
    return at[:, 0], mid


def flat_places(lab, half, groups, calm=45):
    """(colour of every group, share, box): flat places of ``2 * half + 1`` px in groups of like colour, each with its most typical one."""
    n = 2 * half + 1
    soft = cv2.GaussianBlur(lab, (3, 3), 0).astype(np.float32)
    mean = cv2.blur(soft, (n, n))
    rough = np.sqrt(np.maximum(cv2.blur(soft * soft, (n, n)) - mean * mean, 0)).sum(-1)[half::n, half::n]
    mean = mean[half::n, half::n]
    wide = mean.shape[1]
    mean, rough = mean.reshape(-1, 3), rough.ravel()
    flat = np.flatnonzero(rough <= np.percentile(rough, calm))
    x = mean[flat] * np.float32([1, 2, 2])
    at, mid = _kmeans(x, groups)
    boxes = []
    for g in range(len(mid)):
        q = np.flatnonzero(at == g)
        y, x0 = divmod(int(flat[q[np.argmin(((x[q] - mid[g]) ** 2).sum(1))]]), wide) if len(q) else (0, 0)
        boxes.append((x0 * n, y * n, x0 * n + n, y * n + n))
    return mid / np.float32([1, 2, 2]), np.bincount(at, minlength=len(mid)) / len(at), boxes


def bare_silicon(lab, *, share=(0.08, 0.45), black=30, tinted=25, small=(2, 48, 0.0005)):
    """Boxes on bare silicon, one per colour: flat places darker than the largest step of lightness on the die.

    ``share``: how much of the flat places is metal, at least and at most. Aluminium is grey or yellowish, never green, blue
    or purple: a bright place that is (``tinted`` levels) belongs to thin oxide, which shows between wires in strips too
    narrow for the large places. ``small``: half width of the places looked at for that, number of groups, least share.
    """
    mid, part, boxes = flat_places(lab, 4, 24)
    order = np.argsort(-mid[:, 0])
    light, up = mid[order, 0], np.cumsum(part[order])
    step = np.where((up[:-1] >= share[0]) & (up[:-1] <= share[1]), light[:-1] - light[1:], 0)
    if not step.any():
        raise ValueError("no step in lightness between metal and silicon: mark samples of the silicon by hand")
    last = int(np.argmax(step))
    out = [boxes[g] for g in order[last + 1:] if mid[g, 0] > black]
    fine, much, places = flat_places(lab, *small[:2])
    a, b = fine[:, 1] - 128, fine[:, 2] - 128
    hue = (a < -tinted) | (b < -tinted) | ((a > tinted) & (b < tinted))
    return out + [places[g] for g in np.flatnonzero(hue & (fine[:, 0] >= light[last + 1]) & (much > small[2]))]


def colour_gain(lab, metal, *, spread=65.0, most=6.0, black=40, near=1.3):
    """How much the colours of the silicon have to be stretched to spread over ``spread`` levels of a and b, like on the CD4035A.

    1 for a photograph that differs from it by less than ``near`` times: it is better left as it is."""
    bare = cv2.erode((metal == 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    v = cv2.GaussianBlur(lab, (5, 5), 0)[bare][::7].astype(np.float32)
    v = v[v[:, 0] > black, 1:]
    if len(v) < 100:
        return 1.0
    low, high = np.percentile(v, (5, 95), axis=0)
    gain = float(np.clip(spread / max((high - low).mean(), 1.0), 1 / most, most))
    return gain if not 1 / near < gain < near else 1.0


def stretched(bgr, lab, metal, gain):
    """``lab`` with the colours of the silicon ``gain`` times as far from their middle. Metal keeps its own.

    They are taken from the picture anew and as an average over 5 px, for eight bits are too coarse to be stretched far.
    """
    free = (metal == 0).astype(np.float32)
    fine = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 1:]
    fine = cv2.GaussianBlur(fine * free[..., None], (5, 5), 0) / np.maximum(cv2.GaussianBlur(free, (5, 5), 0), 1e-3)[..., None]
    mid = np.median(fine[free > 0][::7], 0)
    out = lab.copy()
    out[..., 1:] = np.where(free[..., None] > 0, np.clip(128 + mid + gain * (fine - mid), 0, 255), lab[..., 1:]).astype(np.uint8)
    return out


def region_colours(lab, dist, clean, tiles, n, *, least=12):
    """(median L, a, b and distance of every region, pixels used). Regions with fewer than ``least`` clean pixels get zeros."""
    soft = cv2.GaussianBlur(lab, (3, 3), 0).astype(np.float32)
    on = clean & (tiles > 0)
    t = tiles[on]
    order = np.argsort(t, kind="stable")
    v = np.c_[soft[on], np.minimum(dist[on], FAR)][order]
    at = np.searchsorted(t[order], np.arange(n + 1))
    out = np.zeros((n, 4), np.float32)
    for i in np.flatnonzero(np.diff(at) >= least):
        out[i] = np.median(v[at[i]:at[i + 1]], 0)
    return out, np.diff(at)


def two_sides(w, tries=60):
    """+1 or -1 for every group, with as much weight ``w`` between the two sides as can be found."""
    rng = np.random.default_rng(1)
    best, out = np.inf, np.ones(len(w))
    for _ in range(tries):
        s = rng.choice([-1.0, 1.0], len(w))
        while True:
            gain = s * (w @ s)
            i = int(np.argmax(gain))
            if gain[i] <= 1e-9:
                break
            s[i] = -s[i]
        e = s @ w @ s
        if e < best:
            best, out = e, s.copy()
    return out


def _box(mask, x, y, most=20):
    """The largest box around (x, y) that holds nothing but ``mask``, grown one row or column at a time."""
    h, w = mask.shape
    b = [x, y, x + 1, y + 1]
    alive = [True] * 4
    while any(alive):
        for i in range(4):
            if not alive[i]:
                continue
            q = list(b)
            q[i] += -1 if i < 2 else 1
            new = {0: (slice(b[1], b[3]), slice(q[0], b[0])), 1: (slice(q[1], b[1]), slice(b[0], b[2])),
                   2: (slice(b[1], b[3]), slice(b[2], q[2])), 3: (slice(b[3], q[3]), slice(b[0], b[2]))}[i]
            if min(q) < 0 or q[2] > w or q[3] > h or max(q[2] - q[0], q[3] - q[1]) > most or not mask[new].all():
                alive[i] = False
            else:
                b = q
    return tuple(b)


def outlines(runs, dark, colour, lab, tiles, *, full=40, least=6, widest=12):
    """(regions, regions, px, strength from 0 to 1, difference in colour) of every line between two regions."""
    at = np.flatnonzero((runs.a != runs.b) & (runs.metal == 0) & (runs.e - runs.s <= widest) & (runs.length >= least))
    a, b = runs.a[at], runs.b[at]
    drop = np.minimum(colour[a, 0], colour[b, 0]) - dark(at)
    apart = np.linalg.norm((beside(runs, at, lab, tiles, colour, -1) - beside(runs, at, lab, tiles, colour, 1)) * SCALE[:3], axis=1)
    return a, b, np.minimum(runs.length[at], LONGEST), np.clip(drop / full, 0, 1), apart


def beside(runs, at, lab, tiles, colour, side, *, off=(2, 3, 4, 5), along=7):
    """The colour next to lines, on the side of the regions ``runs.a`` (``side`` -1) or ``runs.b`` (1).

    A large region has not one colour: the open field of the CD4035A is purple at the rim and blue inside, and its mean is
    like neither. What lies right beside a line tells whether both sides look alike there.
    """
    own = (runs.a if side < 0 else runs.b)[at]
    first = runs.s[at] - 1 if side < 0 else runs.e[at] + 1
    where = runs.p0[at][:, None] + np.round(np.linspace(0.1, 0.9, along) * (runs.p1[at] - runs.p0[at])[:, None]).astype(int)
    total, count = np.zeros((len(at), 3)), np.zeros(len(at))
    for d in off:
        across = np.broadcast_to((first + side * d)[:, None], where.shape)
        y, x = np.where(runs.axis[at][:, None] == 0, across, where), np.where(runs.axis[at][:, None] == 0, where, across)
        y, x = np.clip(y, 0, tiles.shape[0] - 1), np.clip(x, 0, tiles.shape[1] - 1)
        ok = tiles[y, x] == own[:, None]
        total += (lab[y, x] * ok[..., None]).sum(1)
        count += ok.sum(1)
    return np.where(count[:, None] >= 4, total / np.maximum(count, 1)[:, None], colour[own, :3])


def in_three_parts(runs, colour, count, *, least=6, widest=12, like=0.5, few=8, even=0.6):
    """(end, middle, other end, the lines between them as numbers of runs) of strips whose ends have one colour and whose middle has another."""
    at = np.flatnonzero((runs.a != runs.b) & (runs.metal == 0) & (runs.a > 0) & (runs.b > 0) & (runs.e - runs.s <= widest) & (runs.length >= least))
    at = at[np.argsort(runs.length[at], kind="stable")]                              # the longest line of a side comes last and stays
    before, behind = ({(int(t), int(x)): int(i) for t, x, i in zip(q[at], runs.axis[at], at)} for q in (runs.b, runs.a))
    out = []
    for (b, axis), i in before.items():
        j = behind.get((b, axis))
        if j is None:
            continue
        a, c = int(runs.a[i]), int(runs.b[j])
        if min(count[a], count[b], count[c]) < few or min(runs.length[i], runs.length[j]) < even * max(runs.length[i], runs.length[j]):
            continue
        q = colour[[a, b, c], :3]
        if np.linalg.norm(q[0] - q[2]) < like * min(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[1])):
            out.append((a, b, c, i, j))
    return np.array(out, int).reshape(-1, 5)


def three_parts(runs, colour, count, thick, stats):
    """(ends, middles, log-odds that they are of one type, length of the middle), for strips on thin oxide, every middle twice.

    Source and drain are drawn across the opening of a gate, and the body shows at both ends of it: such ends and their
    middle are of opposite type (106 of 108 on the CD4035A). On thick oxide a strip in three parts says less than the
    colours do (73 of 90 there, and wrong more often than not on the CD4035BK), so it is left out.
    """
    q = in_three_parts(runs, colour, count)
    q = q[thick[q[:, :3]].max(1, initial=-1) < 0]
    long = np.where(runs.axis[q[:, 3]] == 0, stats[q[:, 1], 3], stats[q[:, 1], 2])
    return q[:, [0, 2]].T.ravel(), np.tile(q[:, 1], 2), np.full(2 * len(q), -3.0), np.tile(long, 2)


def wider_side(x, parts, *, least=6, ratio=1.3, shortest=18):
    """Which side of ``x`` has the wider transistors: log of the ratio of their widths over that of ``ratio``, from -2 to 2; 0 if not known.

    The middle of a strip in three parts is as long as the channel beside it is wide. Holes move more slowly than electrons,
    so PMOS transistors are drawn wider: 88 px against 26 on the CD4035A; about equal on the UM66T, which then says nothing.
    What is shorter than a wire is wide (``shortest`` px) is no transistor: contacts to the body and other scraps, all of
    them on one side on the CD4046, where they turned every reading round.
    """
    on = parts[3] >= shortest
    side, long = x[parts[1][on]], parts[3][on]
    a, b = long[side > 0.2], long[side < -0.2]
    if min(len(a), len(b)) < 2 * least:                      # every strip is listed twice
        return 0.0
    return float(np.clip(np.log(np.median(a) / np.median(b)) / np.log(ratio), -2, 2))


def n_or_p_silicon(colour, area, thick, lines, strips, use, parts=NONE, *, groupings=GROUPINGS, seeds=(1, 2)):
    """-1 (p) to +1 (n) for every region in ``use`` (flags), 0 for the others: see ``line_model``.

    ``thick``: -1 (thin oxide) to +1. ``parts``: see ``three_parts``. The mean over several ``groupings`` of the colours;
    where these disagree little is known, and the mean says so.
    """
    _, readings, weight = _models(colour, area, thick, lines, strips, use, parts, groupings, seeds)
    return together(readings, weight)


def _models(colour, area, thick, lines, strips, use, parts, groupings, seeds):
    look = colour * SCALE
    models = [LineModel(colour, area, thick, lines, strips, use, parts, look, k, s, _kmeans, wider_side) for k, s in groupings]
    return models, [m.readings(two_sides, seeds) for m in models], np.where(use, np.minimum(area, 400.0), 0)


def likely_readings(colour, area, thick, lines, strips, use, parts=NONE, *, groupings=GROUPINGS, seeds=(1, 2), most=10):
    """[(what it explains in nats, types)] of the ``most`` readings that explain most, for a decision by other evidence.

    As ``n_or_p_silicon``, but with every reading that differs, and each of them with n and p exchanged on thin oxide, on
    thick oxide, on both and on neither.
    """
    models, readings, weight = _models(colour, area, thick, lines, strips, use, parts, groupings, seeds)
    out = [m * np.where(thick < 0, a, b) for m in alternatives(readings, weight) for a in (1, -1) for b in (1, -1)]
    return sorted(((float(np.mean([v.explains(m) for v in models])), m) for m in out), key=lambda r: -r[0])[:most]


class Surfaces:
    """The regions of a die with their colours, put into groups of like ones."""

    def __init__(self, lab, dist, metal, ridge, tiles, stats, *, line_thr=14, least=30):
        self.tiles, self.stats = tiles, stats
        self.clean = (metal == 0) & (ridge <= line_thr) & (tiles > 0)
        self.colour, self.count = region_colours(lab, dist, self.clean, tiles, len(stats))
        self.use = (self.count >= 12) & (stats[:, 4] >= least)
        self.use[0] = False
        self.room = cv2.distanceTransform(self.clean.astype(np.uint8), cv2.DIST_C, 3)

    def sample(self, t, least=25):
        """A box inside region ``t``, or None if there is no room for one."""
        a, b, w, h = (int(v) for v in self.stats[t, :4])
        s = slice(b, b + h), slice(a, a + w)
        own = (self.tiles[s] == t) & self.clean[s]
        y, x = np.unravel_index(int(np.argmax(np.where(own, self.room[s], 0))), own.shape)
        q = _box(own, int(x), int(y))
        return (q[0] + a, q[1] + b, q[2] + a, q[3] + b) if (q[2] - q[0]) * (q[3] - q[1]) >= least else None

    def samples(self, kind=None, thick=None, groups=GROUPS, sure=0.5):
        """[(x0, y0, x1, y1, "N", "P" or "?")], from the most typical region of every group. ``kind``: -1 (p) to +1 (n) of every region.

        Without ``kind`` samples only tell surfaces apart.
        """
        out = []
        for side in (1,) if kind is None else (1, -1):
            at = np.flatnonzero(self.use if kind is None else self.use & (kind * side > sure))
            if not len(at):
                continue
            look = self.colour[at] * SCALE
            if thick is not None:
                look = np.c_[look, 1.5 * thick[at]]
            share = groups if kind is None else max(4, round(groups * len(at) / max((self.use & (np.abs(kind) > sure)).sum(), 1)))
            group, mid = _kmeans(look, share)
            for g in range(len(mid)):
                q = at[group == g]
                far = np.linalg.norm(look[group == g] - mid[g], axis=1) - 0.15 * np.log(np.maximum(self.count[q], 1))
                box = next((s for s in map(self.sample, q[np.argsort(far)[:8]]) if s), None)
                if box:
                    out.append((*box, "?" if kind is None else "N" if side > 0 else "P"))
        return out

"""Joint diffusion / well segmentation for single-metal, metal-gate CMOS optics.

Colour alone cannot label this process: thin-film interference makes p+ in the
substrate look like p-well field, and n+ look like substrate field.  What is
reliable is (1) colour *given distance to metal*, and (2) that crossing a dark
outline toggles exactly one of {diffusion, well}.  Both go into a small Markov
random field over tiles, solved with graph cuts (see fusion.py).  Each tile also
gets its conditional posterior, so doubtful regions stay visible downstream.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import sparse
import scipy.sparse.csgraph  # noqa: F401

from ..imaging.features import Features
from . import fusion
from .classes import CLASSES, DIFF, ND, NF, PD, PF, WELL      # noqa: F401 (used by others from here)
from .contacts import Seen, beside, confirmed, edge_windows, long_windows, not_outlines, off_bars, ring_contacts, seen_contacts as find_contacts
from .colours import EITHER, colour_samples, told_by_samples
from .copies import tile_copies
from .outlines import outline_evidence
from .slits import SLIT_CAP, between_edges, n_or_p, tile_colours
from .supply import body_evidence, find_supplies
from .tiles import Runs, cut_islands, find_runs, make_tiles, outline_level, outline_mask, slits_between_metal, with_boxes
from . import channels, drawing, oxide, unaided, wells

KNOTS = np.array([4, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 30, 36, 45, 60, 90], float)
EDGES = np.r_[0, (KNOTS[1:] + KNOTS[:-1]) / 2]
NK = len(KNOTS)
WELL_BLIND_PX = 15        # closer to metal than this, colour says nothing about the well
FAR_PX = 33               # beyond this colour is stable across the whole die and well-specific
BAND_SD = 4.0
OPEN_FROM_PX = 33
OPEN_FREE = 0.08          # up to this share of open area is normal inside diffusion (measured: 2-3 %, scratched: 6 %)
OPEN_PX = 40.0            # px of open area (>= 36 px from metal) per nat against diffusion
BAND_W = 0.05             # weight in between, where colour changes within a few pixels
CH_W = np.array([0.3, 1.0, 0.5])     # L varies with illumination, so trust it least


class Problem:
    """What the labelling was found from. It answers what another reading of a region would cost."""

    def __init__(self, grp, x, U, ea, eb, T, stats):
        self.grp, self.x, self.U, self.ea, self.eb, self.T = grp, x, U, ea, eb, T
        order = np.argsort(grp, kind="stable")
        at = np.searchsorted(grp[order], np.arange(len(x) + 1))
        self.members = [order[i:j] for i, j in zip(at, at[1:])]
        first = np.array([m[0] if len(m) else 0 for m in self.members])
        self.centre = stats[first, :2] + stats[first, 2:4] / 2

    def other(self, g, table, *, reach=600):
        """The cheapest labelling with regions ``g`` exchanged by ``table``: (regions that change, extra cost)."""
        g = np.atleast_1d(g)
        near = (np.abs(self.centre - self.centre[g[0]]) < reach).all(1)
        near[self.grp[0]] = False
        near[g] = True
        k = np.flatnonzero(near)
        at = np.full(len(near), -1)
        at[k] = np.arange(len(k))
        U, a, b, x = self.U[k].copy(), at[self.ea], at[self.eb], self.x[k]
        i, j = (a >= 0) & (b < 0), (a < 0) & (b >= 0)
        np.add.at(U, a[i], self.T[i, :, self.x[self.eb[i]]])
        np.add.at(U, b[j], self.T[j, self.x[self.ea[j]], :])
        m = (a >= 0) & (b >= 0)
        a, b, T, force = a[m], b[m], self.T[m], U.copy()
        force[at[g], x[at[g]]] += 1e5
        y = fusion.fuse(x, table[x], force, a, b, T)
        return k[y != x], fusion.energy(y, U, a, b, T) - fusion.energy(x, U, a, b, T)

    def given(self, tiles, classes, sure=80.0):
        """The same problem with classes of some tiles known."""
        q = Problem.__new__(Problem)
        q.__dict__.update(self.__dict__, x=self.x.copy(), U=self.U.copy())
        g = self.grp[tiles]
        q.U[g] += sure
        q.U[g, classes] -= sure
        q.x[g] = classes
        return q

    def settle(self, seg, tiles, classes, *, rounds=2):
        """The segmentation with classes of some tiles given, and everything around them labelled anew."""
        q = self.given(tiles, classes)
        for _ in range(rounds):
            for table in ([ND, PD, PF, NF], [PD, ND, NF, PF], [PF, NF, ND, PD]):         # for NF, PF, PD, ND
                q.x = fusion.fuse(q.x, np.array(table)[q.x], q.U, q.ea, q.eb, q.T)
        q.x = fusion.descend(q.x, q.U, q.ea, q.eb, q.T)
        return replace(seg, post=fusion.local_posterior(q.x, q.U, q.ea, q.eb, q.T)[q.grp], problem=q)


@dataclass
class Segmentation:
    tiles: np.ndarray        # int32 label image
    stats: np.ndarray        # CC stats per tile (x, y, w, h, area)
    runs: Runs
    post: np.ndarray         # tiles x 4 posterior
    mu: np.ndarray
    sd: np.ndarray
    rings: np.ndarray        # x, y, strength, axis of ring contacts (n+ only in this process)
    doubt: np.ndarray        # tiles in blocks whose polarity (p/n and diffusion/field) is nearly undecided
    windows: np.ndarray      # x0, y0, x1, y1, axis of long contact windows below broad metal
    contacts: Seen | None = None     # contacts plain to see, if a second photo shows the metal
    problem: Problem | None = None
    edges: np.ndarray | None = None  # x0, y0, x1, y1, side of contact windows open to the edge of the metal
    two_colours: bool = False        # only p and n differ in colour on this die (see wells.py)
    skin: tuple | None = None        # known, tint, dark, shade: the metal's own surface (wells.surface), if it shows what lies below
    opened: np.ndarray | None = None # -1 to +1 on metal: over thin oxide, over thick oxide (oxide.py)
    thick: np.ndarray | None = None          # oxide over every region, -1 (thin) to +1 (thick)
    samples: list | None = None              # colour samples (x0, y0, x1, y1, class) that were used, found or given
    shown: bool = False                      # the user gave the samples, those of thin oxide as well
    by_drawing: bool = False                 # p and n have one colour: how the gates are drawn told the types (segmentation/drawing.py)

    @property
    def label(self):
        return self.post.argmax(1)

    def with_classes(self, tiles, classes, *, for_good=False):
        """A copy in which some tiles have given classes and nothing else changes.

        ``for_good`` keeps them so when a later step labels the surroundings anew.
        """
        post = self.post.copy()
        post[tiles] = 0.01
        post[tiles, classes] = 0.97
        problem = self.problem.given(np.asarray(tiles), np.asarray(classes), sure=1e4) if for_good and self.problem else self.problem
        return replace(self, post=post, problem=problem)

    def relaxed(self, *, least=5.0):
        """(copy, tiles) in which regions follow their neighbours after those were given other classes.

        A lone region is read by its colour and by what lies around it. Once a later step has corrected the
        surroundings, the old class may speak against them. Only a clear gain counts, and given classes stay.
        """
        P = self.problem
        if P is None:
            return self, []
        x = fusion.descend(P.x, P.U, P.ea, P.eb, P.T, least=least)
        x = fusion.pairs(x, np.array([ND, PD, PF, NF]), P.U, P.ea, P.eb, P.T, least=least)      # strip and field of one colour
        if (x != P.x).any():                                 # what touches a corrected region follows for any gain
            on = (x != P.x)[P.ea] | (x != P.x)[P.eb]
            near = np.zeros(len(x), bool)
            near[np.r_[P.ea[on], P.eb[on]]] = True
            x = fusion.descend(x, P.U, P.ea, P.eb, P.T, only=near)
        n = len(P.grp)
        t = np.flatnonzero((x != P.x)[P.grp] & (self.label[:n] == P.x[P.grp]))
        if not len(t):
            return self, []
        q = Problem.__new__(Problem)
        q.__dict__.update(P.__dict__, x=x)
        post = self.post.copy()
        post[t] = fusion.local_posterior(x, P.U, P.ea, P.eb, P.T)[P.grp[t]]
        return replace(self, post=post, problem=q), [int(i) for i in t]

    @property
    def conf(self):
        """Posterior given the neighbours. ``doubt`` is common to a whole block, so it does not
        weigh one link of the block against another; see ``doubtful_devices``."""
        return self.post.max(1)

    def is_diff(self):
        return DIFF[self.label].astype(bool)


def _chan(lab):
    return lab.astype(np.float32) - np.array([0, 128, 128], np.float32)


def _dist_bin(d):
    lut = np.digitize(np.arange(256), EDGES) - 1
    return lut[np.minimum(d, 255).astype(np.uint8)]


def _tie_near(mu, sd):
    """Remove well evidence near metal: NF~ND and PF~PD share one colour there."""
    near = KNOTS < WELL_BLIND_PX
    for i, j in ((NF, ND), (PF, PD)):
        mu[i, near] = mu[j, near] = 0.5 * (mu[i, near] + mu[j, near])
        sd[i, near] = sd[j, near] = np.maximum(sd[i, near], sd[j, near])
    return mu, sd


def fit_colour_model(f: Features, seeds, lab=None, near=None, lent=False):
    """Per-class Lab mean/std versus distance to metal, from labelled rectangles.

    ``lent``: a class without samples looks like the other one of its type, instead of being an error."""
    lab, near = (f.lab, f.colour_dist) if lab is None else (lab, near)
    acc = {c: [] for c in range(4)}
    for x0, y0, x1, y1, c in seeds:
        s = (slice(y0, y1), slice(x0, x1))
        ok = (f.metal[s] == 0) & (f.ridge[s] < 8) & (near[s] > 0)
        acc[CLASSES.index(c)].append(np.c_[_chan(lab[s][ok]), _dist_bin(near[s][ok])])
    mu, sd = np.zeros((4, NK, 3)), np.full((4, NK, 3), 6.0)
    if lent:
        acc = {c: v if sum(map(len, v)) >= 40 else acc[{NF: ND, ND: NF, PF: PD, PD: PF}[c]] for c, v in acc.items()}
    for c, v in acc.items():
        if not v:
            raise ValueError(f"no calibration seeds for class {CLASSES[c]}")
        v = np.vstack(v)
        have = []
        for i in range(NK):
            q = v[v[:, 3] == i, :3]
            if len(q) >= 40:
                mu[c, i], sd[c, i] = np.median(q, 0), np.maximum(q.std(0), 2.5)
                have.append(i)
        if not have:                                         # small samples, spread over all distances
            i = int(np.bincount(v[:, 3].astype(int), minlength=NK).argmax())
            mu[c, i], sd[c, i], have = np.median(v[:, :3], 0), np.maximum(v[:, :3].std(0), 2.5), [i]
        for i in range(NK):
            if i not in have:
                j = min(have, key=lambda h: abs(h - i))
                mu[c, i], sd[c, i] = mu[c, j], sd[c, j] * 1.5
    # Substrate colour drifts by several units across a die (illumination, film
    # thickness); the transition band is unstable for every class.
    sd[:, (KNOTS >= WELL_BLIND_PX) & (KNOTS < FAR_PX)] = np.maximum(sd[:, (KNOTS >= WELL_BLIND_PX) & (KNOTS < FAR_PX)], BAND_SD)
    sd[[NF, PD, ND]] = np.where((KNOTS >= FAR_PX)[None, :, None], np.maximum(sd[[NF, PD, ND]], 4.0), sd[[NF, PD, ND]])
    return _tie_near(mu, sd)


def tile_stats(f: Features, tiles, ntile, workers=None, lab=None, near=None):
    """Mean Lab and pixel count per (tile, distance bin): all later steps need only this."""
    lab, near = (f.lab, f.colour_dist) if lab is None else (lab, near)
    workers = workers or os.cpu_count() or 4
    ed = np.linspace(0, tiles.shape[0], workers * 2 + 1).astype(int)

    def job(i):
        sl = slice(ed[i], ed[i + 1])
        t = tiles[sl]
        ok = (t > 0) & (near[sl] > 3.5)
        key = t[ok] * NK + _dist_bin(near[sl][ok])
        px = lab[sl][ok]
        n = ntile * NK
        return [np.bincount(key, minlength=n)] + [np.bincount(key, px[:, k], n) for k in range(3)]

    with ThreadPoolExecutor(workers) as ex:
        acc = None
        for r in ex.map(job, range(len(ed) - 1)):
            acc = r if acc is None else [x + y for x, y in zip(acc, r)]
    cnt = acc[0].reshape(ntile, NK)
    mean = np.stack(acc[1:], 1).reshape(ntile, NK, 3) / np.maximum(cnt, 1)[..., None]
    return cnt, mean - np.array([0, 128, 128])


def tile_unary(cnt, mean, mu, sd, near_cap=12.0, far_cap=80.0):
    """Log-likelihood per tile and class.

    Neighbouring pixels are correlated, so evidence is capped.  Far-from-metal
    pixels get their own, larger cap: they are the only colour evidence for the well.
    """
    z2 = ((mean[:, None] - mu[None]) / sd[None]) ** 2                      # T x 4 x K x 3
    ll = -(CH_W * (np.minimum(0.5 * z2, 5.0) + np.log(sd)[None])).sum(-1)  # T x 4 x K
    out = 0.0
    near, far = KNOTS < WELL_BLIND_PX, KNOTS >= FAR_PX
    for sel, cap in ((near, near_cap), (~near & ~far, near_cap * BAND_W), (far, far_cap)):
        c = cnt * sel
        tot = np.maximum(c.sum(1, keepdims=True), 1)
        out = out + (ll * (c / tot)[:, None]).sum(-1) * np.minimum(c.sum(1) / 30.0, cap)[:, None]
    return out


def temper(u, worth, cap):
    """Shrink what colours say about p or n inside a colour (n field / n+, p field / p+).

    Those differences are faint and shift slowly across the die, so many pixels agree on
    the wrong answer. ``worth`` turns the raw log-odds into measured ones (docs/BENCHMARKS.md).
    """
    if worth >= 1:
        return u
    u = u.copy()
    for a, b in ((NF, ND), (PF, PD)):
        top, d = np.maximum(u[:, a], u[:, b]), np.clip(worth * (u[:, a] - u[:, b]), -cap, cap)
        u[:, a], u[:, b] = top + np.minimum(d, 0), top - np.maximum(d, 0)
    return u


def use_slits(colour, seen, grp, px, *, share=0.5):
    """Let the comparison between neighbours in one gap replace what the colour model of the die says about n or p.

    ``seen`` holds log-odds for n-type per tile. A group follows them if they cover ``share`` of it.
    Where both agree, the stronger evidence stands. What the colours say about field or diffusion of one type
    stays as it is.
    """
    if not seen:
        return colour
    t, z = np.array(list(seen)), np.array(list(seen.values()))
    ng = len(colour)
    z = np.clip(np.bincount(grp[t], z, ng), -SLIT_CAP, SLIT_CAP)
    k = np.bincount(grp[t], px[t], ng) >= share * np.maximum(np.bincount(grp, px, ng), 1)
    old = colour[:, [NF, ND]].max(1) - colour[:, [PF, PD]].max(1)
    k &= (z * old < 0) | (np.abs(z) > np.abs(old))
    move = np.where(k, z - old, 0) / 2
    colour = colour.copy()
    colour[:, [NF, ND]] += move[:, None]
    colour[:, [PF, PD]] -= move[:, None]
    return colour


def _thickest(col, u, v, *, most=60, near=10):
    """Length of the longest piece of metal in a column of pixels that comes close to u..v."""
    lo = max(u - most, 0)
    e = np.flatnonzero(np.diff(np.r_[0, (col[lo:v + most] > 0).astype(np.int8), 0]))
    s, t = e[::2] + lo, e[1::2] + lo
    on = (s < v + near) & (t > u - near)
    return int((t - s)[on].max()) if on.any() else 0


def bare_between(f: Features, mu, sd, box, axis, diff, reach, *, min_odds=5.0):
    """What does bare surface between two diffusions of class ``diff`` look like?

    Returns -1 for field, which makes the metal here a gate, 1 for diffusion, 0 if nothing
    is to be seen. ``box`` is the place where metal lies between them, ``reach`` the range
    along the metal that both diffusions share, so also what lies beside the metal's end.

    Only with a second photo for the metal: on a scratched die the bare surface may be the
    channel of a gate that lost its metal, and that looks like diffusion.
    """
    if f.cdist is None:
        return 0
    near = f.cdist
    field = NF if diff == PD else PF

    def odds(u, v, rim, metal, least):
        q = (slice(box[1] + rim, box[3] - rim), slice(u, v)) if axis == 0 else (slice(u, v), slice(box[0] + rim, box[2] - rim))
        ok = (near[q] >= 4) & ((f.metal[q] > 0) if metal else (f.metal[q] == 0) & (f.ridge[q] < 14))
        if ok.sum() < least:
            return 0.0
        px, k = _chan(f.lab[q][ok]).astype(float), _dist_bin(near[q][ok])
        cnt = np.bincount(k, minlength=NK).astype(float)
        mean = np.stack([np.bincount(k, px[:, c], NK) / np.maximum(cnt, 1) for c in range(3)], -1)
        w = tile_unary(cnt[None], mean[None], mu, sd)[0]
        return float(w[field] - w[diff])

    size = box[3] - box[1] if axis == 0 else box[2] - box[0]
    beside = odds(*reach, int(0.32 * size), False, 40)       # the middle only: both diffusions reach in from the rims
    if beside > min_odds:
        return -1
    if -beside > min_odds:
        # A finger of either diffusion between the turns of a folded gate is no way round it.
        M, (u, v) = (f.metal, (box[1], box[3])) if axis == 0 else (f.metal.T, (box[0], box[2]))
        return int(sum(_thickest(M[:, c], u, v) < GATE_PX for c in range(*reach)) >= WAY_PX)
    # The first die may be bare where the second has metal (another ROM content, or damage).
    # Only field counts there, for the same reason.
    p = (box[0], box[2]) if axis == 0 else (box[1], box[3])
    return -1 if odds(*p, 5, True, 100) > min_odds else 0


GATE_PX = 18               # metal shorter than this along the current is no gate
WAY_PX = 4                 # a way round the metal's end is at least this wide
COLOUR_CAPS = 12.0, 80.0   # evidence caps of the colours, near metal and far from it
SECOND_CAPS = 6.0, 12.0    # evidence caps of the second photo's colours, near metal and far from it
BODY_BONUS = 12.0          # log-odds of the well type beside a window of a supply line
SEEN_BONUS = 4.0           # log-odds of diffusion beside a contact that is plain to see
CONTACT_BONUS = 4.0        # log-odds of diffusion below a visible contact: some 60 to 1 on the UM66T
WELL_LINE = -1.0           # log-odds of a well outline against a diffusion outline


def _pair_tables():
    same = np.eye(4, dtype=bool)
    dw = WELL[:, None] != WELL[None]
    dd = DIFF[:, None] != DIFF[None]
    line = np.where(same, -2.5, np.where(dd & ~dw, 0.0, np.where(dw & ~dd, WELL_LINE, -4.5)))
    line[PD, ND] = line[ND, PD] = -6.0            # p+ and n+ never share one outline
    aligned = np.where(same, 0.0, np.where(dw, -7.0, -4.0))
    weak = np.where(dw, -3.0, 0.0)
    # Corner factor, rows = convex (inside) tile, columns = outside tile.
    corner = np.zeros((4, 4))
    corner[(DIFF[:, None] == 0) & (DIFF[None] == 1)] = -5.0
    corner[(WELL[:, None] == 0) & (WELL[None] == 1)] -= 1.0
    # A class boundary cannot hide exactly beneath a thin wire for a long way.
    hidden = np.where(same, 0.0, -1.0)
    copy = np.where(same, 0.0, -3.0)
    return np.stack([line, aligned, weak, corner, hidden, copy])


LINE, ALIGNED, WEAK, CORNER, HIDDEN, COPY = range(6)
COPY_W = 0.7                # results are flat for 0..0.7 and WELL_LINE -1.5..-0.5 (docs/BENCHMARKS.md)
THIN_WIRE_PX = 24
CUT_PX = 3
FAINT = 85                  # lightness; the lines around diffusions and wells are darker (oxide.py)
REGION = 0.7                # the most that a region has to say about its pixels on a die without samples, see region_share
CLEAR_KIND = 0.5            # how clearly a region has to be p or n to be read as a whole
CLEAR_OXIDE, CLEAR_COLOUR = 0.5, 0.2      # how well the oxide of a region, or of a sample, has to be known to read colours by it
KNOWN_COLOUR = 2.5          # standard deviations from the nearest colour sample
LINK_PX = 2                 # narrowest passage that counts; on test dies regions joined by one were always of one class
WIRE_PX = 8                 # thinnest wire
STRIP_PX = 24, 90           # width of the strips that pass below bundles of wires
SLIT_PX = 9                 # a passage beside a strip can have the strip's width, but is lower than any strip
SLIT_BONUS = 12.0           # log-odds that the pieces of a strip seen in slits are of one class
NO_LINE = 3.0                # strength in the clean photo; 74 % of the gaps in one region stay below, and 5 % of the outlines
NO_LINE_COST = 2.7           # log of that ratio
APART_PX = 28               # n+ and p+ keep a well boundary with its margins between them: no true pair on the UM66T was closer
TOUCH_PX = 15                # with no more than an outline between them a few pixels are enough to tell
APART_COST = 8.0            # against reading two regions that close as n+ and p+
CLEAR_LINE = 6.0, 22.0       # strength of an outline that the clean photo shows beyond doubt; 95 % are fainter than the second, edges of metal are not
CLEAR_COST = np.array([[3, 1, 0, 5], [1, 3, 6, 0], [0, 6, 8, 8], [5, 0, 8, 8]], float)      # see by_outlines
#   for NF, PF, PD, ND on both sides of it: how much rarer a pair is than field beside diffusion of the other type (natural log
#   of the counts on the UM66T, at most 8). Diffusion of one type on both sides was 99 of 8,345, nearly all misread.
DOUBT = 0.8                 # nats per tile below which a block could as well have the opposite polarity


def find_corners(runs: Runs, is_line, tol=16):
    """Outline corners as (inside, outside) tile pairs, from line runs in both axes."""
    k = np.flatnonzero(is_line)
    lo, hi = np.minimum(runs.a[k], runs.b[k]), np.maximum(runs.a[k], runs.b[k])
    groups: dict = {}
    for i, key in zip(k, zip(lo.tolist(), hi.tolist())):
        groups.setdefault(key, ([], []))[runs.axis[i]].append(i)
    A, B, p0, p1, S, E = (x.tolist() for x in (runs.a, runs.b, runs.p0, runs.p1, runs.s, runs.e))
    out = []
    near = lambda x, y: abs(x - y) < tol
    for vs, hs in groups.values():
        for h in hs:
            a, b = A[h], B[h]
            for v in vs:
                if A[v] == a:         # a is above b
                    if near(p1[h], S[v]) and near(p1[v], S[h]):
                        out.append((a, b))
                    if near(p0[h], E[v]) and near(p0[v], E[h]):
                        out.append((b, a))
                else:                 # b is above a
                    if near(p0[h], E[v]) and near(p1[v], S[h]):
                        out.append((a, b))
                    if near(p1[h], S[v]) and near(p0[v], E[h]):
                        out.append((b, a))
    return np.array(out, np.int64).reshape(-1, 2)


def merge_edges(ea, eb, et, ew, n, cap=1.6, hidden_cap=10.0):
    """Collapse parallel edges of one type between the same tiles."""
    flip = (ea > eb) & (et != CORNER)
    ea, eb = np.where(flip, eb, ea), np.where(flip, ea, eb)
    key = (et.astype(np.int64) * n + ea) * n + eb
    uk, inv = np.unique(key, return_inverse=True)
    w = np.minimum(np.bincount(inv, ew), np.where(uk // (n * n) == HIDDEN, hidden_cap, cap))
    return (uk // n) % n, uk % n, uk // (n * n), w


def colour_gap(a, b, cnt, mean):
    """Colour distance of tile pairs, compared at equal distance from metal; and pixels used."""
    w = np.minimum(cnt[a], cnt[b]) * ((KNOTS >= 6) & (KNOTS < WELL_BLIND_PX))
    tot = w.sum(1)
    d = ((mean[a] - mean[b])[..., 1:] * w[..., None]).sum(1) / np.maximum(tot, 1)[:, None]
    return np.hypot(d[:, 0], d[:, 1]), tot


CLASH = 8.0                 # Lab a/b units; below it pairs share a class in > 90 % of cases, above in 40 %
SLIT_CLASH = 15.0           # the same for slits between wires, where the shade of the metal shifts colours by up to 14
WIDE_PX = 25                # metal at least this wide along the current may cover a channel


def _span(runs: Runs, st):
    """Extent of both tiles of each run across the strip they may form: a0, a1, b0, b1."""
    v = runs.axis == 1
    return tuple(np.where(v, st[t, 1], st[t, 0]) + k * np.where(v, st[t, 3], st[t, 2]) for t in (runs.a, runs.b) for k in (0, 1))


def in_slits(runs: Runs, st, over, links, label=None, *, slack=3, hole=14, cover=0.6):
    """Runs across a wire on whose two sides one strip shows, though in slits lower than SLIT_PX.

    Below a bundle of wires a strip shows in slits only, but both its sides still go on in line.
    With ``label``, a slit that a speck cut in pieces counts as well if all of them got the same class.
    A low piece that is open to a region beside the strip (``links``) belongs to that region instead.
    """
    a0, a1, b0, b1 = _span(runs, st)
    ok = np.zeros(len(over), bool)
    _, whole = np.unique(links, return_inverse=True)
    lo2, hi2 = np.full((whole.max() + 1, 2), 1 << 30), np.zeros((whole.max() + 1, 2), int)
    np.minimum.at(lo2, whole[1:], st[1:, :2])
    np.maximum.at(hi2, whole[1:], st[1:, :2] + st[1:, 2:4])
    for t, u, t0, t1, u0, u1 in ((runs.a, runs.b, a0, a1, b0, b1), (runs.b, runs.a, b0, b1, a0, a1)):
        k = np.flatnonzero(over & (runs.metal >= WIRE_PX) & (t1 - t0 >= STRIP_PX[0]) & (t1 - t0 <= STRIP_PX[1])
                           & (u0 >= t0 - slack) & (u1 <= t1 + slack) & (runs.length > 0.8 * (u1 - u0)))
        for q in (t, u):
            shut = (lo2[whole[q[k]], runs.axis[k]] >= t0[k] - slack) & (hi2[whole[q[k]], runs.axis[k]] <= t1[k] + slack)
            k = k[shut | (st[q[k], 2:4].min(1) >= SLIT_PX)]
        k = k[np.lexsort((u0[k], runs.axis[k], t[k]))]
        cut = np.flatnonzero((np.diff(t[k]) != 0) | (np.diff(runs.axis[k]) != 0)) + 1
        for g in np.split(k, cut):
            if not len(g) or len(g) > 1 and (label is None or len(set(label[u[g]])) > 1 or (u0[g][1:] - u1[g][:-1] > hole).any()):
                continue
            lo, hi, i = u0[g[0]], u1[g].max(), g[0]
            ok[g] = lo <= t0[i] + slack and hi >= t1[i] - slack and hi - lo >= STRIP_PX[0] and (u1[g] - u0[g]).sum() >= cover * (t1[i] - t0[i])
    return ok


def no_line(runs: Runs, st, metal, ridge, marks, *, gap=9, least=8, reach=16, long=12, old=12.0, new=2.0):
    """Runs between two pieces of one channel between the same two wires, with no line between them in either photo.

    Specks cut regions as outlines do, but an outline stands out in both photos.
    """
    ml = cv2.connectedComponents((metal > 0).astype(np.uint8), connectivity=4)[1]
    ok = (runs.metal == 0) & (runs.a != runs.b) & (runs.e - runs.s <= gap) & (runs.length >= least)

    def side(line):                                   # the first metal met on a way out of the channel
        q = line[line > 0]
        return int(q[0]) if len(q) else 0

    for i in np.flatnonzero(ok):
        v = runs.axis[i] == 0
        s, e, p0, p1 = int(runs.s[i]), int(runs.e[i]), int(runs.p0[i]), int(runs.p1[i]) + 1
        size = 3 if v else 2
        ok[i] = min(st[runs.a[i], size], st[runs.b[i], size]) >= long
        if not ok[i]:
            continue
        M, R, N = (ml, ridge, marks) if v else (ml.T, ridge.T, marks.T)
        sides = {(side(M[y, max(p0 - reach, 0):p0][::-1]), side(M[y, p1:p1 + reach])) for y in (max(s - 3, 0), min(e + 3, len(M) - 1))}
        ok[i] = len(sides) == 1 and all(next(iter(sides)))
        for image, most in ((R, old), (N, new)):
            q = image[max(s - 3, 0):e + 4, p0:p1].astype(float)
            ok[i] &= len(q) > 6 and np.median(q[3:-3].max(0) - np.maximum(q[:2].mean(0), q[-2:].mean(0))) < most
    return ok


def channel_line(runs: Runs, metal, marks, *, gap=26, least=5, reach=16):
    """Strength of the faintest way across the gap of a run, in the photo of clean metal.

    Only for runs between the same two wires on both ends, else infinite. An outline from wall to
    wall leaves no way round it, while the shade of the walls leaves the middle free.
    """
    ml = cv2.connectedComponents((metal > 0).astype(np.uint8), connectivity=4)[1]
    out = np.full(len(runs.a), np.inf)

    def side(line):
        q = np.flatnonzero(line)
        return (int(line[q[0]]), int(q[0])) if len(q) else (0, reach)

    for i in np.flatnonzero((runs.metal == 0) & (runs.a != runs.b) & (runs.e - runs.s <= gap) & (runs.length >= least)):
        M, N = (ml, marks) if runs.axis[i] == 0 else (ml.T, marks.T)
        s, e, p0, p1 = int(runs.s[i]), int(runs.e[i]), int(runs.p0[i]), int(runs.p1[i]) + 1
        rows = slice(max(s - 2, 0), e + 3)
        walls = [(side(M[y, max(p0 - reach, 0):p0][::-1]), side(M[y, p1:p1 + reach])) for y in (rows.start, min(rows.stop, len(M)) - 1)]
        if walls[0][0][0] != walls[1][0][0] or walls[0][1][0] != walls[1][1][0] or not walls[0][0][0] or not walls[0][1][0]:
            continue
        q = N[rows, max(p0 - 2, 0):p1 + 2].astype(float)
        out[i] = cv2.blur(q, (3, 1)).min(1).max()
    return out


def clear_line(runs: Runs, metal, marks, *, gap=14, least=6, rim=4):
    """How clearly the clean photo shows an outline between both regions of each run, all along; 0 where metal lies between them.

    The faintest fifth counts, so a line that shows on a part only is none. Within ``rim`` px of a wire the
    line may be the edge of the metal itself, so only what is farther away tells.
    """
    out = np.zeros(len(runs.a), np.float32)
    far = cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 3) > rim
    for i in np.flatnonzero((runs.metal == 0) & (runs.a != runs.b) & (runs.e - runs.s <= gap) & (runs.length >= least)):
        s, e, p, q = int(runs.s[i]), int(runs.e[i]) + 1, int(runs.p0[i]), int(runs.p1[i]) + 1
        w, on = (marks[s:e, p:q], far[s:e, p:q]) if runs.axis[i] == 0 else (marks[p:q, s:e].T, far[p:q, s:e].T)
        if w.size:
            w, on = w.max(0), on[w.argmax(0), np.arange(w.shape[1])]
            if on.sum() >= least:
                out[i] = np.percentile(w[on], 20)
    return out


def by_outlines(x, U, ea, eb, T, grp, runs: Runs, line, st, *, thin=7):
    """(classes, unary costs) with regions corrected that have diffusion of their own type across a clear outline.

    Only such regions change, one at a time and only if all evidence together gets better. In the search for the best
    classes this evidence would turn whole blocks: a line inside diffusion costs nothing once all of it is read as field.
    What the outlines say is kept in the costs of the regions that changed, given their neighbours. A sliver thinner
    than ``thin`` px stays: beside a contact it may be the rim of its window, with p+ or n+ on both sides.
    """
    k = np.flatnonzero((grp[runs.a] != grp[runs.b]) & (line >= CLEAR_LINE[0]) & (line < CLEAR_LINE[1]))
    if not len(k):
        return x, U
    one = np.unique(np.sort(np.c_[grp[runs.a[k]], grp[runs.b[k]]], 1), axis=0)
    a, b = one.T
    same = (x[a] == x[b]) & DIFF[x[a]].astype(bool)
    may = np.zeros(len(x), bool)
    may[np.r_[a[same], b[same]]] = True
    wide = np.zeros(len(x), bool)
    wide[grp[1:][st[1:len(grp), 2:4].min(1) >= thin]] = True
    may &= wide
    y = fusion.descend(x, U, np.r_[ea, a], np.r_[eb, b], np.concatenate([T, np.tile(CLEAR_COST, (len(a), 1, 1))]), only=may)
    U = U.copy()
    for u, v in ((a, b), (b, a)):
        m = (y != x)[u]
        np.add.at(U, u[m], CLEAR_COST[y[v[m]]])
    return y, U


def askable(runs: Runs, *, narrow=10, widest=44):
    """Runs with no metal in them, long enough to ask for a way through."""
    gap = runs.e - runs.s
    return (runs.metal == 0) & (runs.a != runs.b) & np.where(gap <= narrow, runs.length >= 4, (gap <= widest) & (runs.length >= 8))


def open_way(runs: Runs, chosen, tiles, metal, ridge, marks, *, pad=6, side=1, narrow=10, clean=(4.0, 3.0), old=9.0):
    """Which of the chosen runs lie between regions with a way from one to the other that crosses no line.

    An outline leaves no way through, however faint it is in places. Specks and shades do. There has
    to be a way in both photos, not the same one as they do not fit to the pixel. ``clean``: strongest
    mark on the way in the photo of clean metal, for gaps up to ``narrow`` px and for wider ones.
    """
    out = np.zeros(len(runs.a), bool)
    for i in np.flatnonzero(chosen):
        s, e = int(runs.s[i]), int(runs.e[i])
        along = slice(max(s - pad, 0), e + pad + 1)
        across = slice(max(int(runs.p0[i]) - side, 0), int(runs.p1[i]) + side + 1)
        q = (along, across) if runs.axis[i] == 0 else (across, along)
        t = tiles[q]
        a, b = t == runs.a[i], t == runs.b[i]
        free = (t == 0) & (metal[q] == 0)

        def way(image, most):
            lbl = cv2.connectedComponents(((free & (image[q] <= most)) | a | b).astype(np.uint8), connectivity=4)[1]
            return len(np.intersect1d(lbl[a], lbl[b])) > 0
        out[i] = way(marks, clean[e - s > narrow]) and way(ridge, old)
    return out


def unparted(seg, metal, ridge, marks, *, gap=10, least=6, share=0.75, most=4.0, against=2.0):
    """[(region, class, other region)]: strip and field of one type side by side with no line between them, made one.

    Between two materials there is an outline. For other pairs it may be too faint, but p+ in the p-well and n+ in the
    substrate are rare, and where neither photo shows a line one of both was misread. It is the one that costs less to
    change, up to ``most``, if the other would cost ``against`` times as much.
    """
    r, lab, st, P = seg.runs, seg.label, seg.stats, seg.problem
    like = np.zeros(4, int)
    like[[NF, PF, PD, ND]] = ND, PD, PF, NF
    ok = (r.metal == 0) & (r.a != r.b) & (r.e - r.s <= gap) & (r.length >= least) & (like[lab[r.a]] == lab[r.b])
    ok &= r.length >= share * np.minimum(st[r.a, 2 + r.axis], st[r.b, 2 + r.axis])
    out, seen = [], set()
    for i in np.flatnonzero(open_way(r, ok, seg.tiles, metal, ridge, marks)):
        a, b = sorted((int(r.a[i]), int(r.b[i])))
        if (a, b) in seen or max(a, b) >= len(P.grp):          # regions made later have no costs
            continue
        seen.add((a, b))
        g = [int(P.grp[t]) for t in (a, b)]
        if P.grp[0] in g or g[0] == g[1]:
            continue
        cost = [P.other([k], like)[1] if P.x[k] == lab[t] else np.inf for k, t in zip(g, (a, b))]
        k = int(cost[1] < cost[0])
        if cost[k] <= most and cost[1 - k] >= against * cost[k]:
            t, o = (b, a) if k else (a, b)
            out.append((t, int(lab[o]), o))
    return out


def outlined(runs: Runs, chosen, metal, ridge, marks, *, old=9.0, new=5.0, clear=12):
    """Which of the ``chosen`` gaps have a line along them in both photos, however thin the gap is?

    The limits are those of ``faint_line``, which makes such gaps. Closer to metal than ``clear``
    the line may be the edge of the metal, which is not quite at the same place in both dies.
    """
    out, far = np.zeros(len(runs.a), bool), cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 3)
    for i in np.flatnonzero(chosen):
        s, e, p0, p1 = int(runs.s[i]), int(runs.e[i]), int(runs.p0[i]), int(runs.p1[i]) + 1
        out[i] = np.median((far if runs.axis[i] == 0 else far.T)[(s + e) // 2, p0:p1]) >= clear
        for image, least in ((ridge, old), (marks, new)):
            q = (image if runs.axis[i] == 0 else image.T)[max(s - 6, 0):e + 7, p0:p1].astype(float)
            out[i] &= len(q) > 10 and np.median(q[3:-3].max(0) - np.maximum(q[:3].mean(0), q[-3:].mean(0))) >= least
    return out


def half_hidden(runs: Runs, st, over, label, *, slack=3):
    """Pairs of regions (a, b): a slit with one side of its strip hidden by dirt, and the strip on both sides of it.

    The strip shows across both wires beside the slit, with one class and one side in line all through.
    """
    a0, a1, b0, b1 = _span(runs, st)
    k = np.flatnonzero(over & (runs.metal >= WIRE_PX))
    near = {}
    for i in k:
        for t, u, t0, t1, u0, u1, side in ((runs.a[i], runs.b[i], a0[i], a1[i], b0[i], b1[i], 1), (runs.b[i], runs.a[i], b0[i], b1[i], a0[i], a1[i], -1)):
            if label[u] in (PD, ND) and STRIP_PX[0] <= u1 - u0 <= STRIP_PX[1] and u0 - slack <= t0 and t1 <= u1 + slack:
                near.setdefault((int(t), int(runs.axis[i])), {}).setdefault(side, []).append((int(u), int(u0 - t0), int(u1 - t1)))
    out = []
    for (t, _), q in near.items():
        for u, lo, hi in q.get(1, ()):
            for v, lo2, hi2 in q.get(-1, ()):
                if label[u] == label[v] and (max(abs(lo), abs(lo2)) <= slack or max(abs(hi), abs(hi2)) <= slack):
                    out += [(t, u), (t, v)]
    return np.array(sorted(set(out)), int).reshape(-1, 2)


def strip_groups(runs: Runs, st, over, links, cnt, mean, tol=5):
    """Union tiles that line up exactly across a metal line: one strip, one label. So are the
    parts of one region that only a narrow passage joins (``links``).

    Two strips can line up by accident, above all in damaged places. One wrong union
    would tie everything behind it together, so clearly different colours veto it.
    """
    a0, a1, b0, b1 = _span(runs, st)
    ok = (over & (np.abs(a0 - b0) <= tol) & (np.abs(a1 - b1) <= tol)
          & (runs.length > 0.8 * np.minimum(a1 - a0, b1 - b0)) & (runs.length >= 8) & (runs.length < 400))
    if runs.most is not None:                                    # else they meet at an outline beside the metal
        ok &= runs.most
    k = np.flatnonzero(ok & (st[runs.a, 2:4].min(1) >= 16) & (st[runs.b, 2:4].min(1) >= 16))
    gap, px = colour_gap(runs.a[k], runs.b[k], cnt, mean)
    ok[k[(gap > CLASH) & (px > 60)]] = False
    ok &= np.minimum(st[runs.a, 2:4].min(1), st[runs.b, 2:4].min(1)) >= SLIT_PX
    slit = in_slits(runs, st, over, links)
    k = np.flatnonzero(slit & (runs.metal >= WIDE_PX))           # metal as wide as a gate may be where one strip ends
    gap, px = colour_gap(runs.a[k], runs.b[k], cnt, mean)
    slit[k[(gap > SLIT_CLASH) & (px > 60)]] = False
    ok |= slit
    n = len(st)
    o = np.lexsort((-st[:, 4], links))                           # largest tile of each region first
    head = o[np.r_[True, np.diff(links[o]) != 0]]
    first = np.zeros(n, np.int64)
    first[o] = np.repeat(head, np.diff(np.r_[np.searchsorted(links[o], links[head]), n]))
    t = np.flatnonzero((first != np.arange(n)) & (links >= 0))
    gap, px = colour_gap(t, first[t], cnt, mean)
    t = t[(gap <= CLASH) | (px <= 60)]
    ea, eb = np.r_[runs.a[ok], t], np.r_[runs.b[ok], first[t]]
    g = sparse.coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(n, n))
    return sparse.csgraph.connected_components(g, directed=False)


def ring_evidence(rings, tiles, grp, ng, *, bonus=5.0, cap=15.0, reach=(12, 15, 18)):
    """Reward n+ for the tiles right beside each ring contact, across the line."""
    h, w = tiles.shape
    hit = set()
    for i, (x, y, _, ax) in enumerate(rings):
        for sgn in (-1, 1):
            for r in reach:
                xx, yy = (x, y + sgn * r) if ax == 0 else (x + sgn * r, y)
                if 0 <= xx < w and 0 <= yy < h and tiles[yy, xx]:
                    hit.add((i, int(grp[tiles[yy, xx]])))
                    break
    e = np.bincount([g for _, g in hit], minlength=ng) * bonus
    return np.minimum(e, cap)


def active_area(f: Features, margin=60):
    """Bounding box of the die's metal, used to ignore dirt outside the die."""
    ys, xs = np.flatnonzero(f.metal.sum(1) > 200), np.flatnonzero(f.metal.sum(0) > 200)
    h, w = f.shape
    if not len(xs) or not len(ys):                  # small or sparse image: use all of it
        return (0, 0, w, h)
    return (max(0, xs[0] - margin), max(0, ys[0] - margin), min(w, xs[-1] + margin), min(h, ys[-1] + margin))


def tile_at(tiles, x, y, reach=8):
    """Tile at a point, or the nearest one within ``reach`` px (0 if there is none)."""
    x, y = int(x), int(y)
    if not (0 <= y < tiles.shape[0] and 0 <= x < tiles.shape[1]):
        return 0
    y0, x0 = max(y - reach, 0), max(x - reach, 0)
    w = tiles[y0:y + reach + 1, x0:x + reach + 1]
    ys, xs = np.nonzero(w)
    if not len(ys):
        return 0
    k = np.argmin((ys + y0 - y) ** 2 + (xs + x0 - x) ** 2)
    return int(w[ys[k], xs[k]])


def _alike(t, pairs, st, tol=5):
    """A tile and its copies of the same shape in equal cells: one hint serves them all."""
    n = len(st)
    same = (np.abs(st[pairs[:, 0], 2:4] - st[pairs[:, 1], 2:4]) <= tol).all(1)
    g = sparse.coo_matrix((np.ones(same.sum()), pairs[same].T), shape=(n, n))
    return sparse.csgraph.breadth_first_order(g, t, directed=False, return_predecessors=False)


def segment(f: Features, seeds, *, line_thr=14, em_iters=0, roi=None, overrides=None, supply_windows=False,
            second_colours=False, seen_contacts=False, polarity_worth=1.0, polarity_cap=80.0, open_px=OPEN_PX, open_cap=60.0,
            corner_gap=12, outline_kinds=False, hidden_well=1.0, well_line=-WELL_LINE,
            polish_px=0, slits=False, colours="auto") -> Segmentation:
    """Class of every region between metal and outlines.

    ``colours``: "four" if p+, n+, substrate and well differ in colour, "two" if only p and n do (see wells.py),
    "learned" if one class has several colours, each marked by a sample (see colours.py), "auto" to tell the first two apart.
    """
    if colours in ("two", "learned") or colours == "auto" and wells.two_coloured(f.lab, seeds):
        return _segment_two(f, seeds, line_thr=line_thr, roi=roi, overrides=overrides, learned=colours == "learned")
    x0, y0, x1, y1 = roi or active_area(f)
    ridge = np.full(f.shape, 255, np.uint8)
    ridge[y0:y1, x0:x1] = f.ridge[y0:y1, x0:x1]
    tiles, st, links = make_tiles(f.metal, ridge, line_thr=line_thr, dist=f.dist, link_px=LINK_PX, marks=f.marks, light=f.lab[..., 0])
    contacts = find_contacts(f.metal, f.marks, f.ridge) if seen_contacts and f.marks is not None else None
    if contacts is not None:
        spots = beside(off_bars(contacts.rows, f.metal), f.metal, tiles, places=True)
        tiles, st, links = cut_islands(tiles, st, links, spots, ridge, f.marks)
    n = len(st)
    runs = find_runs(tiles, f.metal)
    mu, sd = fit_colour_model(f, seeds)
    cnt, mean = tile_stats(f, tiles, n)

    ln = runs.length
    pair = runs.a != runs.b
    gap = runs.e - runs.s
    cut = pair & (runs.metal == 0) & ((gap <= CUT_PX) | (links[runs.a] == links[runs.b]))      # no outline between them
    is_line = pair & ~cut & (runs.metal == 0) & (gap <= 12) & (ln >= 6)
    v = runs.axis == 1
    ea_, eb_ = np.where(v, st[runs.a, 3], st[runs.a, 2]), np.where(v, st[runs.b, 3], st[runs.b, 2])
    ratio = ln / np.maximum(np.maximum(ea_, eb_), 1)
    over = pair & (runs.metal > 3) & (ln >= 8)
    is_al = over & (ratio > 0.75)
    sel = is_line | over | cut
    et = np.select([is_line, is_al | cut], [LINE, ALIGNED], WEAK)[sel]
    ew = np.clip(ln[sel] / 25.0, 0.5, 1.0)
    cor = find_corners(runs, pair & ~cut & (runs.metal == 0) & (gap <= corner_gap) & (ln >= 6))
    ng, grp = strip_groups(runs, st, over, links, cnt, mean)
    hid = np.flatnonzero(over & (runs.metal <= THIN_WIRE_PX) & (ln >= 60))
    cp, sim = tile_copies(f.metal, st)
    ea = np.r_[runs.a[sel], cor[:, 0], runs.a[hid], cp[:, 0]]
    eb = np.r_[runs.b[sel], cor[:, 1], runs.b[hid], cp[:, 1]]
    et = np.r_[et, np.full(len(cor), CORNER), np.full(len(hid), HIDDEN), np.full(len(cp), COPY)]
    ew = np.r_[ew, np.full(len(cor), 0.8), (ln[hid] - 40) / 30.0, np.full(len(cp), COPY_W)]
    ea, eb, et, ew = merge_edges(ea, eb, et, ew, n)               # one edge per tile pair, then per group pair
    k = grp[ea] != grp[eb]
    ea, eb, et, ew = merge_edges(grp[ea[k]], grp[eb[k]], et[k], ew[k], ng)
    G = sparse.csr_matrix((np.ones(n), (grp, np.arange(n))), shape=(ng, n))
    gcnt = G @ cnt
    # A little "open area" in a strip only means that metal beside it was scratched off.
    open_ = KNOTS >= FAR_PX
    share = gcnt[:, open_].sum(1) / np.maximum(gcnt.sum(1), 1)
    trust = np.clip(share / OPEN_FREE - 1, 0, 1)
    gmean = np.stack([(G @ (mean[..., c] * cnt)) / np.maximum(gcnt, 1) for c in range(3)], -1)
    # Diffusion is drawn in compact pieces; very long or very large tiles are field.
    big = np.maximum(st[:, 2:4].max(1) / 500.0 - 1, 0) + np.maximum(st[:, 4] / 30000.0 - 1, 0)
    prior = np.zeros((ng, 4))
    prior[:, [PD, ND]] = -np.minimum(np.maximum.reduceat(big[np.argsort(grp, kind="stable")],
                                     np.r_[0, np.cumsum(np.bincount(grp, minlength=ng))[:-1]]) * 4, 8)[:, None]
    # Diffusion carries current to nearby metal, so wide open areas are field.
    far = tiles[y0:y1, x0:x1][f.dist[y0:y1, x0:x1] >= OPEN_FROM_PX]
    size = np.bincount(grp, st[:, 4], ng) - np.where(np.arange(ng) == grp[0], st[0, 4], 0)
    much = np.maximum(np.bincount(grp[far], minlength=ng) - OPEN_FREE * size, 0)     # a share, or long strips would add up
    prior[:, [PD, ND]] -= np.minimum(much / open_px, open_cap)[:, None]
    rings, cuts = ring_contacts(f.metal, f.ridge), None
    if f.marks is not None:
        cuts = off_bars(not_outlines(ring_contacts(f.metal, f.marks), f.metal, np.maximum(f.ridge, f.marks)), f.metal)
    # Scratched metal is full of rings. With a clean photo of the same metal, only those count that it shows too.
    told = rings if contacts is None else confirmed(rings, cuts, contacts.rows)
    ring = ring_evidence(told, tiles, grp, ng)
    prior[:, [NF, PF, PD]] -= ring[:, None]
    if cuts is not None:
        # The photo of the metal may show contacts to both types. Metal is let through to
        # diffusion only, and this holds where colours cannot tell it from field.
        prior[:, [NF, PF]] -= ring_evidence(cuts, tiles, grp, ng, bonus=CONTACT_BONUS, cap=3 * CONTACT_BONUS)[:, None]
    if contacts is not None:
        hit = {(i, int(grp[t])) for i, q in enumerate(beside(off_bars(contacts.rows, f.metal), f.metal, tiles)) for t in q}
        prior[:, [NF, PF]] -= np.minimum(np.bincount([g for _, g in hit], minlength=ng) * SEEN_BONUS, 3 * SEEN_BONUS)[:, None]
    second, colours = 0.0, [(cnt, mean)]
    if second_colours and f.lab2 is not None:
        m2, s2 = fit_colour_model(f, seeds, f.lab2, f.dist2)
        c2, v2 = tile_stats(f, tiles, n, lab=f.lab2, near=f.dist2)
        k2 = G @ c2
        colours.append((c2, v2))
        second = tile_unary(k2, np.stack([(G @ (v2[..., c] * c2)) / np.maximum(k2, 1) for c in range(3)], -1), m2, s2, *SECOND_CAPS)
    windows = long_windows(f.metal, f.ridge if f.marks is None else f.marks) if supply_windows else np.zeros((0, 5), int)
    # Manual classes, given as points (x, y, class).
    fixed = {}
    for x, y, c in overrides or ():
        t = tile_at(tiles, x, y)
        if not t:
            raise ValueError(f"manual class {c} at ({x}, {y}): no region there, only metal or an outline")
        for q in _alike(t, cp, st):
            fixed.setdefault(int(grp[q]), CLASSES.index(c))
        fixed[int(grp[t])] = CLASSES.index(c)
    tables = _pair_tables()
    tables[WEAK] *= hidden_well
    tables[LINE, NF, PF] = tables[LINE, PF, NF] = -well_line
    T = -tables[et] * ew[:, None, None]
    close = (gap <= APART_PX) & (ln >= 16) | (gap <= TOUCH_PX) & (ln >= 7) & (runs.metal == 0)
    k = np.flatnonzero(pair & close & (grp[runs.a] != grp[runs.b]))
    if len(k):
        one = np.unique(np.sort(np.c_[grp[runs.a[k]], grp[runs.b[k]]], 1), axis=0)
        clash = np.zeros((4, 4))
        clash[PD, ND] = clash[ND, PD] = APART_COST
        ea, eb, T = np.r_[ea, one[:, 0]], np.r_[eb, one[:, 1]], np.concatenate([T, np.tile(clash, (len(one), 1, 1))])
    if contacts is not None:                          # pieces of one channel without an outline between them
        k = np.flatnonzero(grp[runs.a] != grp[runs.b])
        k = k[channel_line(runs, f.metal, f.marks)[k] < NO_LINE]
        if len(k):
            one = np.unique(np.sort(np.c_[grp[runs.a[k]], grp[runs.b[k]]], 1), axis=0)
            ea, eb = np.r_[ea, one[:, 0]], np.r_[eb, one[:, 1]]
            T = np.concatenate([T, np.tile(NO_LINE_COST * (1 - np.eye(4)), (len(one), 1, 1))])
    # Flips of whole regions: each toggles one or both bits, and is exact for its bit.
    dual, swap, well = np.array([ND, PD, PF, NF]), np.array([PD, ND, NF, PF]), np.array([PF, NF, ND, PD])
    moves = [lambda x: dual[x], lambda x: swap[x], lambda x: well[x]] + [lambda x, k=k: np.full(len(x), k) for k in range(4)]
    gaps, seen = between_edges(f.metal, tiles, st) if slits else [], {}
    x, body, ml = None, None, cv2.connectedComponents(f.metal, connectivity=4)[1] if len(windows) else None
    it = 0
    while it <= em_iters:
        colour = tile_unary(gcnt * np.where(open_, trust[:, None], 1.0), gmean, mu, sd, *COLOUR_CAPS) + second
        colour = use_slits(colour, seen, grp, st[:, 4])
        U = -(temper(colour, polarity_worth, polarity_cap) + prior)
        for t, c in fixed.items():
            U[t] = 80.0
            U[t, c] = 0.0
        # Best labelling under each well hypothesis, then one cut to choose between them.
        const = lambda k: (lambda x: np.full(len(x), k))
        hyp = []
        for field, diff in ((NF, PD), (PF, ND)):
            h = np.where(U[:, diff] < U[:, field], diff, field)
            hyp.append(fusion.solve(h, U, ea, eb, T, [lambda x: dual[x], lambda x: swap[x], const(field), const(diff)], rounds=3)[0])
        start = [fusion.fuse(hyp[0], hyp[1], U, ea, eb, T)] + ([x] if x is not None else [])
        x = min(start, key=lambda v: fusion.energy(v, U, ea, eb, T))
        x, e = fusion.solve(x, U, ea, eb, T, [lambda _: hyp[0], lambda _: hyp[1]] + moves, rounds=3)
        post = fusion.local_posterior(x, U, ea, eb, T)
        if it < em_iters:
            mu, sd = _refit(gcnt, gmean, post, mu, sd)
        elif body is None and (len(windows) or outline_kinds or gaps):
            k = np.flatnonzero(in_slits(runs, st, over, links, x[grp]) | (no_line(runs, st, f.metal, f.ridge, f.marks) if f.marks is not None else False))
            one = np.c_[runs.a[k], runs.b[k]]
            if f.marks is not None:
                one = np.r_[one, half_hidden(runs, st, over, x[grp])]
            one = grp[one]
            one = one[one[:, 0] != one[:, 1]]
            ea, eb = np.r_[ea, one[:, 0]], np.r_[eb, one[:, 1]]
            T = np.concatenate([T, np.tile(SLIT_BONUS * (1 - np.eye(4)), (len(one), 1, 1))])
            # Most windows name the supply lines; now the lines tell what lies at the others.
            body = body_evidence(find_supplies(windows, tiles, x[grp], ml), windows, tiles, ml) if len(windows) else []
            for t, ground, k in body:
                prior[grp[t], [NF, PD] if ground else [PF, ND]] -= k * BODY_BONUS
            again = bool(body) or len(one) > 0
            if outline_kinds:                                # and most outlines show what the others are
                a, b, table = outline_evidence(runs, x[grp], f.metal, [f.lab] + ([f.lab2] if f.lab2 is not None else []))
                k = grp[a] != grp[b]
                ea, eb, T = np.r_[ea, grp[a[k]]], np.r_[eb, grp[b[k]]], np.concatenate([T, -table[k]])
                again |= bool(k.any())
            if gaps:                                         # regions beside each other tell more than colours of the whole die
                seen = n_or_p(gaps, tile_colours(*colours), x[grp])
                again |= bool(seen)
            it -= again
        it += 1
    if polish_px:
        px = np.bincount(grp, st[:, 4] * (np.arange(n) > 0), ng)
        seeds_ = [int(g) for g in np.argsort(-px) if px[g] > polish_px and g != grp[0]]
        x, _ = fusion.polish(x, U, ea, eb, T, seeds_, moves[:3])
    x = fusion.descend(x, U, ea, eb, T)
    if contacts is not None:
        x, U = by_outlines(x, U, ea, eb, T, grp, runs, clear_line(runs, f.metal, f.marks), st)
    post = fusion.local_posterior(x, U, ea, eb, T)
    # Which blocks would flip as a whole for a small reward? Their evidence is balanced.
    V = U.copy()
    V[np.arange(ng), dual[x]] -= DOUBT * np.sqrt(np.bincount(grp, minlength=ng))
    doubt = fusion.fuse(x, dual[x], V, ea, eb, T) != x
    doubt[grp[0]] = False
    edges = edge_windows(f.metal, f.marks) if contacts is not None else None
    return Segmentation(tiles, st, runs, post[grp], mu, sd, told, doubt[grp], windows, contacts, Problem(grp, x, U, ea, eb, T, st), edges)


LARGE_PX = 5000             # from this area on the colour of a region counts more, by the root of the area
TWO_SURE = 25.0             # nats for a class that colour and well agree on, on a die with two colours


ONE_STRIP = 30.0            # nats against field on one side of a wire and diffusion of that colour on the other, in one straight strip


def strip_pairs(runs, st, *, off=6, wide=(14, 90), metal=(6, 60), least=8):
    """(regions, regions) that lie in line on both sides of a wire or a gate and are equally wide: pieces of one strip."""
    k = np.flatnonzero((runs.a != runs.b) & (runs.a > 0) & (runs.b > 0) & (runs.metal >= metal[0]) & (runs.metal <= metal[1])
                       & (runs.length >= least))
    c = np.where(runs.axis[k] == 1, 1, 0)                    # the coordinate across the strip
    lo = np.stack([st[runs.a[k], c], st[runs.b[k], c]])
    size = np.stack([st[runs.a[k], c + 2], st[runs.b[k], c + 2]])
    ok = (np.abs(lo[0] - lo[1]) <= off) & (np.abs((lo + size)[0] - (lo + size)[1]) <= off) & (size.min(0) >= wide[0]) & (size.max(0) <= wide[1])
    q = np.unique(np.sort(np.c_[runs.a[k], runs.b[k]][ok], axis=1), axis=0)
    return q[:, 0], q[:, 1]


def _over_oxide(f: Features, thick, tiles, rim, shadow, part=(slice(None), slice(None))):
    opened, thinner = oxide.around_metal(f.lab[..., 0][part], thick, tiles[part], f.metal[part], black=shadow.level, mean=shadow.mean)
    opened = oxide.between_openings(opened, thinner, f.metal[part])
    return oxide.open_beside(opened, f.lab[..., 0][part], f.metal[part], rim[part], black=oxide.BLACK if shadow.mean else shadow.level)


def _with_gates(f: Features, thickness, tiles, rim, shadow, part=(slice(None), slice(None))):
    """(thick, opened, gates, widths): the oxide read twice, the second time knowing which metal is drawn as gates only are."""
    thick = thickness(shadow, None)[1]
    opened = _over_oxide(f, thick, tiles, rim, shadow, part)
    drawn = wells.gate_widths(channels.widths_over_thin_oxide(opened, f.metal[part]))
    if drawn is None:
        return thick, opened, None, None
    gates = oxide.drawn_as_gates(f.metal, drawn)
    thick = thickness(shadow, gates)[1]
    opened = _over_oxide(f, thick, tiles, rim, shadow, part)
    return thick, opened, gates, channels.widths_over_thin_oxide(opened, f.metal[part])


SHADOWS = tuple(oxide.Shadow(level, mean) for mean, levels in ((False, (38, 44, 50, 56, 62)), (True, (74, 80, 86, 92, 98))) for level in levels)


def _shadow_of_metal(f: Features, thickness, tiles, rim, *, most=2400, clear=0.2):
    """What the edge of an opening looks like where it runs beside metal; ``oxide.Shadow()`` if nothing makes sense of the photograph.

    Gates and contacts are what lies over thin oxide, drawn with two widths and next to nothing between them. The widest metal of
    that kind is drawn for gates only, so all of it has to lie over thin oxide. Of the ways to read the lines the one is taken with
    which most of it does, while the widths between are still rare (``clear``). The middle of the die, ``most`` px wide, is enough."""
    part = tuple(slice(max(0, (n - most) // 2), (n + most) // 2) for n in f.shape[:2])

    def told(shadow):
        _, opened, gates, widths = _with_gates(f, thickness, tiles, rim, shadow, part)
        best = wells.two_widths(widths) if gates is not None else None
        on = gates[part] & (f.metal[part] > 0) if best else None
        return (best[0] <= clear, float((opened[on] < -0.25).mean())) if best and best[0] <= wells.RARE_WIDTH and on.any() else (False, 0.0)
    with ThreadPoolExecutor(min(5, os.cpu_count() or 1)) as pool:
        found = list(pool.map(told, SHADOWS))
    f.levels = {tuple(k): v for k, v in zip(SHADOWS, found)}
    return SHADOWS[found.index(max(found))] if max(found)[1] else oxide.Shadow()


def _regions_and_oxide(f: Features, ridge, line_thr, seeds, q, which, clear, black=oxide.BLACK, shadow=oxide.Shadow(), by_gates=True, narrow=True):
    """(tiles, stats, links, runs, thick, opened, shade, shadow, first slit): the regions of a die whose surfaces samples tell apart, and the oxide on them.

    ``black``: the edges of openings are darker than this, other outlines lighter; None if the photograph does not show the
    difference. Then ``thick`` is +1 everywhere and ``opened`` is None. ``shadow``: the same beside metal, None to search for it.
    ``by_gates``: metal drawn as only gates are speaks for thin oxide as well (``_with_gates``). ``narrow``: with the slits
    between contacts and gates as the last regions; they are source or drain, and too narrow to tell anything about the others."""
    light = f.lab[..., 0]
    tiles, st, links = make_tiles(f.metal, ridge, line_thr=line_thr, dist=f.dist, link_px=LINK_PX, marks=f.marks, light=light, clear=clear)
    runs = find_runs(tiles, f.metal)
    if black is None:
        return tiles, st, links, runs, np.ones(len(st)), None, np.ones(len(seeds)), None, len(st)
    samples = colour_samples(f.lab, f.dist, f.metal, seeds)

    def lines_beside(mean):
        return oxide.beside_darkness(light, f.metal, runs, oxide.over_metal(runs), mean=mean)

    def thickness(shadow, gates=None, beside=None):
        if shadow is None:
            return oxide.thickness(light, f.metal, tiles, st, runs, which, clear, samples, black=black, by_metal=None)
        return oxide.thickness(light, f.metal, tiles, st, runs, which, clear, samples, black=black, by_metal=shadow.level,
                               beside=beside[shadow.mean] if beside else lines_beside(shadow.mean), gates=gates)
    shade, _ = thickness(shadow)
    rim = oxide.rims(light, f.metal, tiles, shade[which] < 0, black=black + 6)
    if rim.any():
        tiles, st, links = oxide.with_rims(tiles, st, links, rim)
        runs = find_runs(tiles, f.metal)
    _, thick = thickness(shadow)
    n = len(st)
    colour = np.bincount(tiles.ravel(), q.ravel(), n) / np.maximum(1, np.bincount(tiles.ravel(), minlength=n))
    tiles, st, links, joined = oxide.without_faint_lines(tiles, st, links, f.ridge, find_runs(tiles, f.metal, max_gap=10, min_len=3), thick, colour)
    if joined:
        runs = find_runs(tiles, f.metal)
    beside = {mean: lines_beside(mean) for mean in ((False, True) if shadow is None else (shadow.mean,))}
    if shadow is None:
        shadow = _shadow_of_metal(f, lambda *how: thickness(*how, beside), tiles, rim)
    if by_gates:
        thick, opened, *_ = _with_gates(f, lambda *how: thickness(*how, beside), tiles, rim, shadow)
    else:
        thick = thickness(shadow, None, beside)[1]
        opened = _over_oxide(f, thick, tiles, rim, shadow)
    # What lies beside an opened stretch without a step is thin as well.
    thick = oxide.thin_beside(light, thick, tiles, f.metal, oxide.bridged(opened, f.metal), black=shadow.level, mean=shadow.mean)
    opened = _over_oxide(f, thick, tiles, rim, shadow)
    first, there = len(st), channels.open_stretches(opened, f.metal, gap=channels.NEXT_OPENING) if narrow else []
    drawn = wells.gate_widths(channels.widths_over_thin_oxide(opened, f.metal)) if narrow else None
    if drawn:
        line = outline_mask(f.metal, ridge, line_thr=line_thr, marks=f.marks, light=light)
        close = channels.between_gate_and_contact(slits_between_metal((f.metal == 0) & (line == 0) & clear, f.metal, tiles > 0), there, drawn, tiles.shape)
        if close:
            tiles, st, links = with_boxes(tiles, st, links, f.metal, close)
            runs, thick = find_runs(tiles, f.metal), np.r_[thick, np.full(len(close), -1.0)]
    return tiles, st, links, runs, thick, opened, shade, shadow, first


def _facing_rows(f: Features, thick, tiles, black):
    """Boxes that speak for or against a well because of how the channels are drawn there (segmentation/channels.py)."""
    there = np.where(tiles > 0, thick[tiles], 0).astype(np.float32)
    if getattr(f, "bars", None) is None:                     # the same for every reading of the regions
        f.bars = channels.bars_with_lines(f.lab[..., 0], f.metal)
    rows = channels.rows_of(channels.find_channels(f.lab[..., 0], f.metal, there, black, bars=f.bars))
    return [(*box, wells.PAIR * sure) for *box, sure in channels.well_votes(rows)]


MOSTLY_WIRE = 0.6                                            # share of the metal over thin oxide beyond which the lines were misread
KNOWN_PART = 0.5                                             # trust in the class of a region beside a gate when its colour says otherwise


def _sources_and_drains(f: Features, tiles, opened, thick, by_place=False):
    """The regions that are source or drain because of how they lie beside the gates, which are told by their width: ``channels.beside_gates``,
    and with ``by_place`` those between a gate and a contact: ``channels.next_to_contacts``. Where colours tell the surfaces they know
    better: the opening of a gate shows the body as well, where the gate ends.

    A large one below thick oxide is field that reaches a gate somewhere. As diffusion it would be a transistor as wide as the die."""
    drawn = wells.gate_widths(channels.widths_over_thin_oxide(opened, f.metal))
    if not drawn:
        return set()
    field = (thick > CLEAR_OXIDE) & (np.bincount(tiles.ravel(), minlength=len(thick)) >= LARGE_PX)
    there = channels.open_stretches(opened, f.metal, gap=channels.NEXT_OPENING)
    close = channels.next_to_contacts(there, drawn, tiles, thick) if by_place else set()
    return {t for t in channels.beside_gates(there, drawn, tiles) | close if not field[t]}


def _as_diffusion(cls, trust, regions):
    """``cls`` and ``trust`` with these regions as diffusion. Its type is left to the well: a pale photograph shows that better than p and n."""
    at = np.array(sorted(regions), int)
    at = at[~DIFF[cls[at]].astype(bool)]
    cls, trust = cls.copy(), trust.copy()
    cls[at] = np.where(WELL[cls[at]], ND, PD)
    trust[at] = KNOWN_PART
    return cls, trust


PER_NAT = 1 / 50                                             # lines and colours are many and hang together: 50 nats of them count as one
RIM_OF_DIE = 100.0                                           # nats against a reading with all of the die's edge in wells: no chip is like that


def _oxide_near_metal(f: Features, tiles, thick, free, *, reach=24, worth=0.5):
    """What the oxide on a pixel makes of its type: 1 on thin (n lies in a well, p does not) to -``worth`` on thick, the other way round.

    On thick oxide p silicon is a well and n silicon is substrate, but the colours there are less sure. NaN away from metal."""
    v = np.where((free > 0) & (tiles > 0) & (f.dist < reach), -thick[tiles], np.nan)
    return np.where(v < 0, worth * v, v).astype(np.float32)


MAKES_SENSE = 0.6                                            # share of what the drawing explains that a reading of the colours has to reach
MOSTLY_SURE = 0.5                                            # share of the gates that the drawing has to be sure of before it takes the place of the colours
CHANCE = 0.3                                                 # what a reading that has nothing to do with the types reaches of it
OVERRULES = 10.0                                             # how sure the drawing has to be of a gate to have a say in where the wells are


def _likely_types(f: Features, readings, tiles, thick, opened, rows, runs=None):
    """The one of ``readings`` [(what it explains, n or p of every region)] that makes a CMOS circuit.

    Outlines and colours tell which regions are of opposite type, and several readings often explain them about as well. How
    any CMOS circuit is drawn, whatever its colours, decides between them (segmentation/drawing.py), and that there is
    substrate around the circuit. The wells are searched for under every reading. If none of them makes sense, p and n have
    no colours of their own on this photograph, and the drawing alone has to do, as long as it is sure of most gates or the
    colours are no better than chance. Then the second value tells which regions lie in a well; it is None otherwise. The
    third one is 1 or -1 around the gates that the drawing is surest of, in a well or not."""
    free = (cv2.dilate(f.metal, np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    below = _oxide_near_metal(f, tiles, thick, free)
    open_ = (tiles > 0) & (thick[tiles] < 0.5) | (f.metal > 0) & (opened < -0.2)
    drawn = wells.gate_widths(channels.widths_over_thin_oxide(opened, f.metal))
    layout = drawing.read_drawing(opened, f.metal, tiles, thick, drawn=drawn)
    layout = drawing.with_colours(layout, drawing.colours_beside(layout.gates, f.lab, f.metal, tiles))

    def speaks_for(reading):
        explains, kind = reading
        q = np.where(tiles > 0, kind[tiles], 0).astype(np.float32) * free
        inside = wells.find_wells(q, free, below, f.dist, votes=oxide.gate_votes(f.metal, opened, q, free), pairs=rows,
                                  wide=wells.wide_areas(q, open_), alone=1.0)[0]
        agrees = layout.agrees(inside)
        return PER_NAT * explains + agrees - RIM_OF_DIE * wells.rim_in_wells(inside), agrees
    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        score = list(pool.map(speaks_for, readings))
    best = max(range(len(score)), key=lambda i: score[i][0])
    f.layout = layout, [round(a) for _, a in score], best
    sure = layout.sureness()[layout.row] >= drawing.SURE
    if len(sure) and score[best][1] < (MAKES_SENSE if sure.mean() >= MOSTLY_SURE else CHANCE) * layout.worth:
        return *_types_by_drawing(f, layout, tiles, thick, opened, runs if runs is not None else find_runs(tiles, f.metal), drawn), None
    return readings[best][1], None, _where_sure(layout, tiles.shape)


def _where_sure(layout, shape):
    """1 around the gates that the drawing is surest of and has in a well, -1 around those it has outside, 0 elsewhere.

    Colours tell the types better than the drawing on the whole. Where it is as sure as this, though, it was right about
    all gates of known type on which the two did not agree. It speaks for the well only: the regions beside a gate keep
    what their colours say, for some of them are source and drain and some are body."""
    around, near = np.zeros(shape, np.int8), drawing.AROUND
    for i in np.flatnonzero(layout.sureness()[layout.row] >= OVERRULES):
        x0, y0, x1, y1 = layout.gates.box[i]
        around[max(y0 - near, 0):y1 + near, max(x0 - near, 0):x1 + near] = layout.type[layout.row[i]]
    return around


def _types_by_drawing(f: Features, layout, tiles, thick, opened, runs, drawn):
    """(-1 (p) to +1 (n), whether in a well) for every region from the wells that the drawing shows, and from the oxide.

    Thick oxide lies on the well and on the substrate, thin oxide on source and drain. The exceptions are seen beside the
    gates: the ends of a gate reach over the body, and between two gates in series source and drain can lie below thick
    oxide. A gate has one of them on each side, so where none is seen the longest region along that side is taken. Other diffusion below thick oxide is not told from the field in this way."""
    inside = layout.wells(runs, tiles, thick)
    says = np.zeros(len(thick))
    there = channels.open_stretches(opened, f.metal)
    for t, px in channels.said_beside_gates(there, drawn or (14, 60), tiles).items():
        says[t] = px
    if drawn:
        says[list(channels.next_to_contacts(there, drawn, tiles, thick))] = 1
    small = np.bincount(tiles.ravel(), minlength=len(thick)) < LARGE_PX
    diffusion = (thick < 0) & (says >= 0) | (says > 0) & small
    diffusion[0] = False
    bare = np.array(sorted(channels.bare_sides(zip(layout.gates.box, layout.gates.axis), diffusion, tiles)), int)
    diffusion[bare[small[bare]]] = True
    n = np.where(diffusion, inside, ~inside)
    out = np.where(n, 1.0, -1.0)
    out[0] = 0
    return out, inside


def _found_samples(f: Features, ridge, line_thr):
    """(samples, black level, that beside metal, n or p of every pixel, wells, whether by the drawing) without a person (segmentation/unaided.py):
    surfaces first, then their oxide, then p and n. The last is read region by region, so the grain of a photograph does not matter; 0 where not
    known. The wells are 1 inside, -1 outside and 0 where the drawing does not tell; everywhere if it alone tells p from n, else around some gates."""
    light = f.lab[..., 0]
    tiles, st, _ = make_tiles(f.metal, ridge, line_thr=line_thr, dist=f.dist, link_px=LINK_PX, marks=f.marks, light=light)
    boxes = unaided.Surfaces(f.lab, f.dist, f.metal, ridge, tiles, st, line_thr=line_thr).samples()
    q, _, odd, which = told_by_samples(f.lab, f.dist, f.metal, boxes)
    runs = find_runs(tiles, f.metal)
    at = np.flatnonzero((runs.a != runs.b) & (runs.metal == 0) & (runs.e - runs.s <= 16) & (runs.length >= 8))
    black = oxide.black_level(oxide.outline_darkness(light, runs, at), np.minimum(runs.length[at], 60))
    clear = (odd < KNOWN_COLOUR) & (f.ridge <= line_thr)
    levels = [black]
    if black is not None:
        levels.insert(0, oxide.learned_level(light, tiles, st, runs, which, clear, colour_samples(f.lab, f.dist, f.metal, boxes), black))
    for black in dict.fromkeys(levels):
        tiles, st, _, runs, thick, opened, _, shadow, _ = _regions_and_oxide(f, ridge, line_thr, boxes, q, which, clear, black, None, narrow=False)
        if opened is None or (opened[f.metal > 0] < -0.25).mean() < MOSTLY_WIRE:
            break
    seen = unaided.Surfaces(f.lab, f.dist, f.metal, ridge, tiles, st, line_thr=line_thr)
    lines = unaided.outlines(runs, lambda at: oxide.outline_darkness(light, runs, at), seen.colour, f.lab, tiles)
    given = seen.colour, st[:, 4].astype(float), thick, lines, strip_pairs(runs, st), seen.use, unaided.three_parts(runs, seen.colour, seen.count, thick, st)
    if opened is None:
        kind, inside, body = unaided.n_or_p_silicon(*given), None, None
    else:
        kind, inside, body = _likely_types(f, unaided.likely_readings(*given), tiles, thick, opened, _facing_rows(f, thick, tiles, black), runs)
    if inside is not None:
        body = np.where(tiles > 0, np.where(inside[tiles], 1, -1), 0).astype(np.int8)
    kind_of_px = np.where(np.abs(kind) > CLEAR_KIND, kind, 0).astype(np.float32)[tiles]
    return seen.samples(kind, thick, unaided.SAMPLES), black, shadow, kind_of_px, body, inside is not None


def region_share(q, kind, *, clean=0.85, grainy=0.70):
    """What part of the reading of a pixel its region takes, from 0 to ``REGION``.

    Pixels show more detail than regions, as long as the photograph is clean: then nearly all of them read like the region
    that they lie in. The more of them do not, the more of what they show is grain.
    """
    on = (kind != 0) & (q != 0)
    agree = float((np.sign(q[on]) == np.sign(kind[on])).mean()) if on.any() else 1.0
    return REGION * float(np.clip((clean - agree) / (clean - grainy), 0, 1))


def _segment_two(f: Features, seeds, *, line_thr=14, roi=None, overrides=None, learned=False) -> Segmentation:
    """The same for a die on which only p and n differ in colour: the wells are searched for first.

    ``learned``: every sample is a colour of its own (segmentation/colours.py); without samples they are searched for
    (segmentation/unaided.py). ``line_thr`` 0: taken from the photograph."""
    x0, y0, x1, y1 = roi or active_area(f)
    ridge = np.full(f.shape, 255, np.uint8)
    ridge[y0:y1, x0:x1] = f.ridge[y0:y1, x0:x1]
    line_thr = line_thr or outline_level(f.ridge[y0:y1, x0:x1], f.dist[y0:y1, x0:x1])
    black, shadow, kind, body, by_drawing = oxide.BLACK, oxide.Shadow(), None, None, False
    if learned and not seeds:
        seeds, black, shadow, kind, body, by_drawing = _found_samples(f, ridge, line_thr)
    if learned:
        q, on, odd, which = told_by_samples(f.lab, f.dist, f.metal, seeds)
        free = (cv2.dilate(f.metal, np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
        q, on = q * free, np.where(free > 0, on, np.nan)
        dark = f.ridge > line_thr                            # an outline has the colour of neither side
        q[dark], on[dark & (free > 0)] = 0, 0
        if kind is not None:
            share = region_share(q, kind)
            q = np.where((kind != 0) & (q != 0), share * kind + (1 - share) * q, q)
        clear = (odd < KNOWN_COLOUR) & ~dark
    else:
        q, free = wells.p_or_n(f.lab, f.metal, seeds)
    ridge[wells.colour_edges(q, free)] = 255
    if not learned:
        tiles, st, links = make_tiles(f.metal, ridge, line_thr=line_thr, dist=f.dist, link_px=LINK_PX, marks=f.marks, light=f.lab[..., 0])
        runs, opened = find_runs(tiles, f.metal), None
    else:
        tiles, st, links, runs, thick, opened, shade, _, first_slit = _regions_and_oxide(f, ridge, line_thr, seeds, q, which, clear, black, shadow, kind is not None)
        for on_it, like in ((thick < -CLEAR_OXIDE, shade < CLEAR_COLOUR), (thick > CLEAR_OXIDE, shade > -CLEAR_COLOUR)):
            told = told_by_samples(f.lab, f.dist, f.metal, seeds, only=like)[0] if like.any() else q      # one oxide, fewer colours to mistake
            if kind is not None:
                told = np.where(kind != 0, share * kind + (1 - share) * told, told)
            q = np.where(on_it[tiles] & (tiles > 0) & (q != 0), told, q)
    n = len(st)
    known, fixed = [], {}
    for x, y, c in overrides or ():
        t = tile_at(tiles, x, y)
        if not t:
            raise ValueError(f"manual class {c} at ({x}, {y}): no region there, only metal or an outline")
        fixed[t] = CLASSES.index(c)
        a, b, w, h = (int(v) for v in st[t, :4])
        known.append((a, b, a + w, b + h, bool(WELL[fixed[t]])) if max(w, h) < 200 else (x - 4, y - 4, x + 4, y + 4, bool(WELL[fixed[t]])))
    skin = (*wells.surface(f.lab, f.metal), cv2.morphologyEx(f.lab[..., 0], cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    if opened is not None and kind is not None:              # samples that were found tell p from n only; the oxide tells the rest
        on = _oxide_near_metal(f, tiles, thick, free)
    wide = None if opened is None else wells.wide_areas(q, (tiles > 0) & (thick[tiles] < 0.5) | (f.metal > 0) & (opened < -0.2))
    rows = _facing_rows(f, thick, tiles, black) if opened is not None and kind is not None else ()          # given samples tell more
    inside, _ = wells.find_wells(q, free, on if opened is not None else wells.tint_beside(*skin[:3]), f.dist,
                                 votes=oxide.gate_votes(f.metal, opened, q, free) if opened is not None else wells.end_votes(f.metal, q, free), known=known, wide=wide, pairs=rows, drawn=body,
                                 alone=1.0 if opened is not None else wells.ALONE)
    cls, trust = wells.classes_of(tiles, n, q, inside)
    if opened is not None:
        cls, trust = _as_diffusion(cls, trust, _sources_and_drains(f, tiles, opened, thick, by_drawing) | set(range(first_slit, n)))
        layout = getattr(f, "layout", None)
        if layout and kind is not None and not by_drawing:   # a gate with source or drain on one side has the other one on the other side
            g, small = layout[0].gates, st[:, 4] < LARGE_PX
            other = channels.bare_sides(zip(g.box, g.axis), DIFF[cls].astype(bool), tiles, one=True)
            cls, trust = _as_diffusion(cls, trust, {t for t in other if small[t]})
    # A large region has hundreds of neighbours, and the few that are read wrong must not outvote its own colour.
    U = TWO_SURE * (trust * np.sqrt(np.maximum(st[:, 4] / LARGE_PX, 1)))[:, None] * (1 - np.eye(4)[cls])
    for t, c in fixed.items():
        U[t] = 80.0
        U[t, c] = 0.0
    line = (runs.a != runs.b) & (runs.metal == 0) & (runs.e - runs.s <= 12) & (runs.length >= 6)
    weight = np.clip(runs.length[line] / 25.0, 0.5, 1.0)
    if learned:                                              # shades of one surface part regions as well: no real line lies between them
        weight *= np.clip((FAINT - oxide.outline_darkness(f.lab[..., 0], runs, np.flatnonzero(line))) / 20, 0, 1)
    ea, eb, et, ew = merge_edges(runs.a[line], runs.b[line], np.full(line.sum(), LINE), weight, n)
    T = -_pair_tables()[et] * ew[:, None, None]
    a, b = strip_pairs(runs, st)
    one = np.zeros((4, 4))
    one[NF, ND] = one[ND, NF] = one[PF, PD] = one[PD, PF] = ONE_STRIP
    ea, eb, T = np.r_[ea, a], np.r_[eb, b], np.concatenate([T, np.repeat(one[None], len(a), 0)])
    x = fusion.descend(U.argmin(1), U, ea, eb, T)
    post = fusion.local_posterior(x, U, ea, eb, T)
    # samples of which only the type was known take the class of the region that they lie in
    seeds = [(*q[:4], CLASSES[x[tiles[(q[1] + q[3]) // 2, (q[0] + q[2]) // 2]]] if q[4] in EITHER else q[4]) for q in seeds]
    mu, sd = fit_colour_model(f, seeds, lent=learned)
    return Segmentation(tiles, st, runs, post, mu, sd, ring_contacts(f.metal, f.ridge), trust < 0.2, np.zeros((0, 5), int), None,
                        Problem(np.arange(n), x, U, ea, eb, T, st), None, two_colours=True, skin=skin, opened=opened, thick=thick if opened is not None else None, samples=seeds,
                        shown=kind is None, by_drawing=by_drawing)


def doubtful_blocks(seg: Segmentation, *, near=60, min_tiles=12):
    """Bounding boxes and tile counts of connected blocks of doubtful polarity."""
    t = np.flatnonzero(seg.doubt)
    if len(t) < min_tiles:
        return []
    b = seg.stats[t, :4]
    lo, hi = b[:, :2] - near / 2, b[:, :2] + b[:, 2:4] + near / 2
    hit = (lo[:, None] < hi[None]).all(-1) & (lo[None] < hi[:, None]).all(-1)
    n, g = sparse.csgraph.connected_components(sparse.csr_matrix(hit), directed=False)
    out = []
    for k in range(n):
        q = b[g == k]
        if len(q) >= min_tiles:
            out.append(((int(q[:, 0].min()), int(q[:, 1].min()), int((q[:, 0] + q[:, 2]).max()), int((q[:, 1] + q[:, 3]).max())), len(q)))
    return sorted(out, key=lambda v: -v[1])


def doubtful_devices(seg: Segmentation, transistors, factor=0.65):
    """Lower the confidence of extracted devices that lie on regions of doubtful polarity."""
    hit = []
    for t in transistors:
        x0, y0, x1, y1 = t.bbox
        q = np.unique(seg.tiles[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4])
        if t.ev.source != "manual" and seg.doubt[q[q > 0]].any():
            t.ev.conf = round(t.ev.conf * factor, 3)
            t.ev.note += "; polarity of this block is doubtful"
            hit.append(t.id)
    return hit


def note_devices(seg: Segmentation, transistors, tiles, text, factor=0.85):
    """Add ``text`` to the evidence of extracted devices that lie on the given regions."""
    on = np.zeros(len(seg.stats), bool)
    on[tiles] = True
    if not len(transistors) or not on.any():
        return
    b, k = np.array([t.bbox for t in transistors]), seg.stats[on].astype(int)
    near = (b[:, None, 0] - 4 < k[None, :, 0] + k[None, :, 2]) & (b[:, None, 2] + 4 > k[None, :, 0]) \
        & (b[:, None, 1] - 4 < k[None, :, 1] + k[None, :, 3]) & (b[:, None, 3] + 4 > k[None, :, 1])
    for i in np.flatnonzero(near.any(1)):
        t = transistors[i]
        x0, y0, x1, y1 = t.bbox
        q = np.unique(seg.tiles[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4])
        if t.ev.source != "manual" and on[q[q > 0]].any():
            t.ev.conf = round(t.ev.conf * factor, 3)
            t.ev.note += f"; {text}"


def _refit(cnt, mean, post, mu, sd):
    """Re-estimate colour tables from confidently labelled tiles."""
    lab, ok = post.argmax(1), post.max(1) > 0.97
    mu2, sd2 = mu.copy(), sd.copy()
    for k in range(4):
        t = np.flatnonzero(ok & (lab == k))
        for i in range(NK):
            q = mean[t, i][cnt[t, i] >= 20]
            if len(q) > 15:
                med = np.median(q, 0)
                mu2[k, i] = 0.5 * mu[k, i] + 0.5 * med
                sd2[k, i] = np.clip(1.48 * np.median(np.abs(q - med), 0), 2.5, 8)
    return _tie_near(mu2, sd2)

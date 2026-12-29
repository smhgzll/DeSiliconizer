"""Full-die feature maps, computed in overlapping strips on a thread pool."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

PAD = 24


@dataclass
class Features:
    bgr: np.ndarray      # uint8 HxWx3, only for display: the photo the metal comes from
    lab: np.ndarray      # uint8 HxWx3, OpenCV Lab
    ridge: np.ndarray    # uint8, dark thin line response (black top-hat of L)
    metal: np.ndarray    # uint8 0/1, bright top metal
    dist: np.ndarray     # float32, distance to nearest metal pixel
    cdist: np.ndarray | None = None      # the same in the photo the colours come from, if that is another one
    marks: np.ndarray | None = None      # outline response of the photo the metal comes from, if that is another one
    lab2: np.ndarray | None = None       # colours of that photo
    dist2: np.ndarray | None = None      # and the distance to its own metal
    like: np.ndarray | None = None       # above 0 where a pixel looks like metal, if samples told that
    silicon: list | None = None          # boxes on bare silicon that the metal was told apart from
    balls: list = field(default_factory=list)        # x, y, radius of bond balls, which count as metal

    @property
    def colour_dist(self):
        """Distance to the metal that tints the colours around it."""
        return self.dist if self.cdist is None else self.cdist

    @property
    def shape(self):
        return self.ridge.shape


def _strips(h: int, n: int):
    edges = np.linspace(0, h, n + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def bare_light(metal, light):
    """Lightness that hardly any surface away from the metal reaches."""
    bare = light[cv2.distanceTransform(1 - metal, cv2.DIST_L2, 3) > 9]
    return float(np.percentile(bare, 95)) if bare.size > 1000 else 255.0


def _touching(piece, n, shape):
    """How many different shapes each of the ``n`` pieces touches."""
    pairs = []
    for a, b in ((piece[:, 1:], shape[:, :-1]), (piece[:, :-1], shape[:, 1:]), (piece[1:], shape[:-1]), (piece[:-1], shape[1:])):
        q = (a > 0) & (b > 0)
        pairs.append(np.unique(a[q].astype(np.int64) << 32 | b[q]))
    return np.bincount(np.unique(np.concatenate(pairs)) >> 32, minlength=n)


def fill_rings(metal, light, *, px=13):
    """Close the rings that contact holes draw on the metal above them.

    A ring is darker than the metal but brighter than any bare surface. A real gap between
    two wires is not: it has a dark outline on both sides. Only gaps that cut a shape in two
    or lie inside one are filled; notches at an edge are drawn that way. ``px`` 0 turns this off.
    """
    if not px:
        return metal
    gap = cv2.morphologyEx(metal, cv2.MORPH_CLOSE, np.ones((px, px), np.uint8)) & (1 - metal)
    n, lbl = cv2.connectedComponents(gap, connectivity=4)
    fill = np.bincount(lbl[light <= bare_light(metal, light)], minlength=n) == 0     # one dark spot: a real gap
    _, shape = cv2.connectedComponents(metal, connectivity=4)
    _, bare = cv2.connectedComponents(1 - metal - gap, connectivity=4)
    fill &= (_touching(lbl, n, shape) > 1) | (_touching(lbl, n, bare) == 0)
    fill[0] = False
    return metal | fill[lbl].astype(np.uint8)


def unlike_silicon(lab, bright, *, share=99.5, near=4, step=3):
    """Pixels whose colour the bare silicon of this die never has: metal, also where it is dim over a contact window.

    Such metal is hardly brighter than silicon but browner. The mix of lightness and tint below keeps 97 % of the windows
    of a K561IE11 where 0.5 % of the silicon passes; lightness alone keeps 95 % and mixed up one kind of silicon with metal.
    ``bright`` is metal beyond doubt. The limit is read from what lies clear of it.
    """
    q = cv2.GaussianBlur(lab, (7, 7), 0).astype(np.float32) @ np.float32([1, 1, 2])
    bare = cv2.distanceTransform(1 - bright, cv2.DIST_L2, 3)[::step, ::step] > near
    v = q[::step, ::step][bare]
    if v.size < 1000:
        return np.zeros(bright.shape, np.uint8), 0.0
    lo, mid = np.percentile(v, (5, 50))
    v = v[v < mid + 2.5 * (mid - lo)]                        # windows of wires too dim to be in ``bright``
    limit = float(np.percentile(v, share))
    return (q > limit).astype(np.uint8), limit


def compute_features(bgr: np.ndarray, *, metal_l: int = 212, metal_min: int = 170, by_tint: bool = False, given=None,
                     close_px: int = 7, ridge_px: int = 9, ring_px: int = 13, ball_px: int = 300, min_metal_area: int = 150, hair_px: int = 0,
                     workers: int | None = None) -> Features:
    """Metal mask, dark-outline response and distance-to-metal for a die image.

    Metal thinner than ``hair_px`` is dropped: bright lines beside the outlines of the silicon, which would join wires.
    ``given`` is a mask of the metal that was found in another way; the brightness is not asked then.
    """
    h, w = bgr.shape[:2]
    workers = workers or os.cpu_count() or 4
    lab = np.empty((h, w, 3), np.uint8)
    ridge = np.empty((h, w), np.uint8)
    metal = np.empty((h, w), np.uint8)
    k_close = np.ones((close_px, close_px), np.uint8)
    k_ridge = np.ones((ridge_px, ridge_px), np.uint8)

    def job(span):
        a, b = span
        a0, b0 = max(0, a - PAD), min(h, b + PAD)
        c = bgr[a0:b0]
        lb = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
        g = cv2.GaussianBlur(lb[..., 0], (3, 3), 0)
        m = ((g > metal_l) & (c.min(axis=2) > metal_min)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
        r = cv2.subtract(cv2.morphologyEx(g, cv2.MORPH_CLOSE, k_ridge), g)
        s = slice(a - a0, b - a0)
        lab[a:b], ridge[a:b], metal[a:b] = lb[s], r[s], m[s]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, _strips(h, workers)))
    if given is not None:
        metal = given.astype(np.uint8)
    elif by_tint:
        metal |= unlike_silicon(lab, metal)[0]
    if hair_px:
        metal = cv2.morphologyEx(metal, cv2.MORPH_OPEN, np.ones((hair_px, hair_px), np.uint8))
    metal = fill_rings(metal, cv2.GaussianBlur(lab[..., 0], (3, 3), 0), px=ring_px)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(metal, connectivity=4)
    keep = st[:, cv2.CC_STAT_AREA] >= min_metal_area
    keep[0] = False
    metal = keep.astype(np.uint8)[lbl]
    balls = bond_balls(lab, metal, ball_px=ball_px)
    for *_, edge in balls:                                   # one step wider, to reach the metal beside it
        cv2.drawContours(metal, [edge], -1, 1, cv2.FILLED)
        cv2.drawContours(metal, [edge], -1, 1, 17)
    dist = cv2.distanceTransform(1 - metal, cv2.DIST_L2, 5)
    return Features(bgr, lab, ridge, metal, dist, balls=[q[:3] for q in balls])


def wire_width(metal, *, longest=120):
    """Width in pixels of the most common metal line, from run lengths across it (0 if there is none)."""
    n = np.zeros(longest)
    for m in (metal, metal.T):
        m = np.ascontiguousarray(m[::3] > 0)
        d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        w = np.nonzero(d < 0)[1] - np.nonzero(d > 0)[1]
        n += np.bincount(w[w < longest], minlength=longest)
    n[:4] = 0                                                # specks
    n = np.convolve(n, [1, 1, 1], "same")
    return int(n.argmax()) if n.max() > 0 else 0


def bond_balls(lab, metal, *, ball_px=300, step=8):
    """Bond wires' balls: large dark discs sitting on metal pads. Returns (x, y, radius, outline) each.

    A ball is metal too: whatever reaches its pad is connected below it, out of sight.
    ``ball_px`` is the smallest diameter, 0 turns this off.
    """
    if not ball_px:
        return []
    light = cv2.resize(lab[..., 0], None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA)
    m = cv2.resize(metal, (light.shape[1], light.shape[0]), interpolation=cv2.INTER_AREA)
    bare = light[cv2.distanceTransform(1 - m, cv2.DIST_L2, 3) > 2]
    if bare.size < 1000:
        return []
    r = max(ball_px / step / 2, 2)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(r) + 1, int(r) + 1))
    out = []
    for level in (0.85, 0.75):                               # a lit ball needs the first, one beside a shadow the second
        dark = cv2.morphologyEx((light < level * np.median(bare)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for c in cv2.findContours(cv2.morphologyEx(dark, cv2.MORPH_OPEN, disc), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            (x, y), rad = cv2.minEnclosingCircle(c)
            if not r <= rad <= 4 * r or cv2.contourArea(c) < 0.75 * np.pi * rad ** 2:
                continue
            a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
            px, py = np.round(x + (rad + 3) * np.cos(a)).astype(int), np.round(y + (rad + 3) * np.sin(a)).astype(int)
            if min(px.min(), py.min()) < 0 or px.max() >= m.shape[1] or py.max() >= m.shape[0]:
                continue
            if m[py, px].mean() <= 0.1:                      # a stain on bare oxide, not on a pad
                continue
            inner = np.zeros(m.shape, np.uint8)
            cv2.drawContours(inner, [c], -1, 1, -1)
            if m[inner > 0].mean() > 0.1:                    # wires close together: a ball hides them (0.3 % on the UM66T, a quarter or more here)
                continue
            if all(np.hypot(x * step - q[0], y * step - q[1]) > q[2] for q in out):
                out.append((int(x * step), int(y * step), int(rad * step), c * step + step // 2))
    return out


def outline_gain(strong, weak, where, *, lo=20, hi=80):
    """How much stronger outlines are in one photo than in the other, on pixels ``where``."""
    w = cv2.dilate(weak, np.ones((5, 5), np.uint8))          # alignment is good to a pixel or two
    q = where & (strong >= lo) & (strong < hi) & (w >= 4)
    return float(np.clip(np.median(strong[q]) / np.median(w[q]), 0.5, 4.0)) if q.sum() > 1000 else 1.0


def dim_metal(f: Features, g: Features, *, metallic=0.3):
    """Metal seen in ``f`` that ``g`` shows too dim to be sure of, but brighter than bare surface.

    That happens over contact holes. A piece that would join two separate shapes of ``g`` is
    refused: there the two dies differ and the brightness is only glare between close wires.
    Unless most of it is clearly brighter than that (``metallic``: how far on the way from bare
    surface to metal): the dark ring round a contact has cut the wire there. In the photos of the
    UM66T 99.9 % of the surface off the metal stays below 0.21, and such a ring is at 0.45.
    """
    light = cv2.GaussianBlur(g.lab[..., 0], (3, 3), 0)
    bare = bare_light(g.metal, g.lab[..., 0])
    more = ((f.metal > 0) & (g.metal == 0) & (light > bare)).astype(np.uint8)
    n, piece = cv2.connectedComponents(more, connectivity=4)
    _, shape = cv2.connectedComponents(g.metal, connectivity=4)
    touch = _touching(piece, n, shape)
    fine = touch == 1
    metal = float(np.median(light[g.metal > 0])) if g.metal.any() else 255.0
    for i in np.flatnonzero(touch > 1):
        fine[i] = i > 0 and np.median(light[piece == i]) >= bare + metallic * (metal - bare)
    return fine[piece] & (more > 0)


def take_metal(f: Features, g: Features, *, edge_px=5) -> Features:
    """Metal from ``g``, colours and outlines from ``f``: two aligned photos of the same layout.

    Metal of ``f`` counts only where it completes a shape of ``g`` (see ``dim_metal``).
    Where the metal differs (scratched off in one, or another ROM content) the outlines of
    ``f`` are edges of its own metal or of damage, so those of ``g`` are used there.
    """
    a = f.metal > 0
    b = (g.metal > 0) | dim_metal(f, g)
    metal = b.astype(np.uint8)
    dist = cv2.distanceTransform(1 - metal, cv2.DIST_L2, 5)
    differ = cv2.morphologyEx((a ^ b).astype(np.uint8), cv2.MORPH_OPEN, np.ones((edge_px, edge_px), np.uint8))
    differ = cv2.dilate(differ, np.ones((2 * edge_px + 1, 2 * edge_px + 1), np.uint8)) > 0
    ridge = f.ridge.copy()
    for part, sure in ((b, a & b), (~b, (f.dist > 9) & (dist > 9))):
        k = outline_gain(f.ridge, g.ridge, sure)
        m = differ & part
        ridge[m] = np.minimum(g.ridge[m] * k, 255).astype(np.uint8)
    return Features(g.bgr, f.lab, ridge, metal, dist, f.dist, g.ridge, g.lab, g.dist, g.balls)

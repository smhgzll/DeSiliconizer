"""Device and connectivity extraction for single-metal, metal-gate CMOS.

Where metal separates two diffusion tiles there are two possibilities:

* the diffusion runs on underneath: its outlines cross the metal as dark seams;
* the metal is a gate: the channel below is undoped, so no outline is there.

The seam strength decides, and is stored with every device as its evidence.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..imaging.features import Features, wire_width
from .cracked import crumbs_at, one_piece
from .hooks import hooked
from .lengthwise import line_across, passages
from .plates import folded_loads, plate_gates
from .polarity import wire_ends
from . import rims, steps, tails, under
from .repeat import metal_twins
from .skin import DARK_CONTACT, DARK_END, SHORT, beside_window, body_straps, capped, contact_windows, opened_windows, lone_bars, nearest_region, strip_ends
from .slanted import slanted
from .staggered import staggered_gates
from .supply import fed, reread
from .underpass import lines_up, narrows
from ..segmentation.metalgate import DIFF, ND, NF, PD, PF, Segmentation, bare_between
from ..segmentation.contacts import edge_lines
from ..segmentation.repair import _tips
from ..segmentation.channels import NEXT_OPENING, open_stretches, straight_bars, widths_over_thin_oxide
from ..segmentation.wells import gate_widths
from ..segmentation.supply import find_supplies, given_supplies, strip_edges


TIP_FROM = 0.4             # evidence needed that diffusion surrounds a wire end (1: seen, 0.5: nothing against it)


@dataclass
class Site:
    """A place where one metal shape lies over diffusion."""
    kind: str                 # gate | cross | end | cover | lost
    metal: int
    a: int                    # tile on the low side
    b: int                    # tile on the high side
    box: tuple                # x0, y0, x1, y1 of the overlap
    axis: int                 # 0: current/diffusion direction is vertical
    seam: tuple               # seam strength at both extents
    open_end: tuple           # metal stops at that extent
    conf: float
    contact: float = 0.0      # probability that a contact cut connects metal and diffusion
    why: str = ""
    wrapped: bool = False     # the diffusion visibly continues around the metal's end
    tip: bool = False         # the metal really ends here, with diffusion around the end
    plain: bool = False       # known to hold no contact
    length: float = 0.0       # of the channel, where it is longer than the box because it is folded
    dark: float | None = None  # how much darker the metal is here than around, if its surface shows contact windows (skin.py)
    narrow: bool = False      # narrower than any gate of this chip is drawn, on a chip whose oxide can be read
    rim: float | None = None  # from about -1 to 1: does it look like metal in an opening of the oxide to the model of rims.py?
    learned: bool = False     # a contact for which only that model speaks
    lined: bool = False       # dark lines run across the metal at both ends of the strip, on a photograph where that tells a contact
    reach: float = 0.0        # above 0: the opening goes on past the strip as at the gates of this chip, not as at its contacts (steps.py)


@dataclass
class Raw:
    metal_lbl: np.ndarray
    metal_stats: np.ndarray
    sites: list
    ties: list                # (metal id, tile, conf)
    seam_thr: float
    links: list = field(default_factory=list)     # accepted connections, filled by connect.build
    seams: np.ndarray = field(default_factory=lambda: np.zeros(0))
    same: list = field(default_factory=list)      # (tile, tile): one strip, apart only by a crack at a gate or crossing
    supplies: dict = field(default_factory=dict)  # metal id: supply.Supply
    fed: list = field(default_factory=list)       # (metal, tile, window): long contacts inside diffusion
    hooks: list = field(default_factory=list)     # (metal, tile, is it ground?, place, text): gate wires that end as a supply pin, see hooks.py
    paired: list = field(default_factory=list)    # (metal, tile, place, text): contacts that the other half of a transmission gate asks for, see drivers.py
    strips: list = field(default_factory=list)    # (region, class, text): read wrong, as the lines across the wire beside it show
    tied: list = field(default_factory=list)      # (metal, is it ground?, place, text): wires that have to be a supply, see drivers.py
    below: list = field(default_factory=list)     # under.Below: strips that lead from the end of a wire below others, found by their outlines


def _otsu(v, lo, hi, bins=64):
    h, e = np.histogram(np.clip(v, lo, hi), bins, (lo, hi))
    c = (e[1:] + e[:-1]) / 2
    w0, w1 = np.cumsum(h), h.sum() - np.cumsum(h)
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w1, 1)
    v = w0 * w1 * (m0 - m1) ** 2
    return float(np.median(c[v >= v.max() * (1 - 1e-6)]))        # clean gap: all cuts in it are equal, take its middle


def _peak(img, axis, along, across):
    """Strongest line running along ``axis`` inside the window (mean along, max across)."""
    a0, a1, c0, c1 = max(along[0], 0), along[1], max(across[0], 0), across[1]
    w = img[a0:a1, c0:c1] if axis == 0 else img[c0:c1, a0:a1]
    if w.size == 0:
        return 0.0
    return float(w.mean(axis).max())


def _line_below(marks, axis, along, across, inner, *, plain=7.0):
    """Outline along ``axis`` in the photo of the metal, against the ground between the outlines (``inner``).

    1 is a line as plain as outlines usually are below metal. The edge of the metal itself is as
    strong between the outlines as at them, so it cancels out.
    """
    if along[1] - along[0] < 5 or inner[1] - inner[0] < 4:
        return 0.0
    w = marks[along[0]:along[1], inner[0]:inner[1]] if axis == 0 else marks[inner[0]:inner[1], along[0]:along[1]]
    return min((_peak(marks, axis, along, across) - float(np.median(w.mean(axis)))) / plain, 1.2) if w.size else 0.0


def _seam(ridge, metal, axis, s, e, p, side):
    """Outline strength on the metal relative to the same outline just off the metal.

    The ratio is near 1 when the diffusion runs on below, near 0 at a channel, and
    does not depend on local focus or contrast. Also tells if the metal ends there.
    """
    lo, hi = (p - 8, p + 1) if side < 0 else (p, p + 9)
    far = (p - 14, p - 9) if side < 0 else (p + 10, p + 15)
    i0, i1 = (s + 6, e - 5) if e - s > 14 else (s + 4, e - 3)
    # Leave out the metal's own edge, which is a strong line too.
    c0 = max(lo - 4, 0)
    body = metal[i0:i1, c0:hi + 4] if axis == 0 else metal[c0:hi + 4, i0:i1].T
    body = body.mean(0) > 0.5 if len(body) else np.zeros(body.shape[1], bool)          # a strip too narrow to look inside
    ok = np.flatnonzero([body[max(k - 4, 0):k + 5].all() for k in range(max(lo, 0) - c0, len(body) - 4)]) + max(lo, 0)
    if 3 <= len(ok) < hi - lo:
        on = _peak(ridge, axis, (i0, i1), (int(ok[0]), int(ok[-1]) + 1))
    else:
        on = _peak(ridge, axis, (i0, i1), (lo, hi))
    off = max(_peak(ridge, axis, (s - 9, s - 2), (lo, hi)), _peak(ridge, axis, (e + 3, e + 10), (lo, hi)), 12.0)
    m = metal[i0:i1, max(far[0], 0):max(far[1], 1)] if axis == 0 else metal[max(far[0], 0):max(far[1], 1), i0:i1]
    # Compared with the wire itself: a thin or blurred wire never fills the window.
    q = (p + 1, p + 21) if side < 0 else (p - 20, p)
    here = metal[i0:i1, max(q[0], 0):q[1]] if axis == 0 else metal[max(q[0], 0):q[1], i0:i1].T
    full = float(here.mean(0).max()) if here.size else 0.0
    return on / off, bool(m.size == 0 or m.mean() < min(0.5, 0.5 * full))


def _walled(metal, axis, s, e, p, side, *, reach=14):
    """Does one of the diffusions end at this extent only because other metal covers it?

    Then no outline of a strip runs here, and a line on the metal says nothing about one.
    """
    M = metal if axis == 0 else metal.T
    q = slice(max(p - reach, 0), p) if side < 0 else slice(p + 1, p + 1 + reach)
    return any(w.size and w.mean(0).max() > 0.7 for w in (M[max(s - 12, 0):max(s - 3, 1), q], M[e + 4:e + 13, q]))


def _drawn(marks, axis, s, e, p, side, *, thr=4.0):
    """Does the second die show the outline that ends the diffusions here? Dirt it does not share."""
    if marks is None:
        return True
    lo, hi = (p - 11, p + 3) if side < 0 else (p - 2, p + 12)
    return max(_peak(marks, axis, (s - 9, s - 2), (lo, hi)), _peak(marks, axis, (e + 3, e + 10), (lo, hi))) >= thr


def _parted(lines, dist, axis, rows, p, q, thr, *, clear=10, least=12, sliver=16):
    """Does an outline run between two neighbouring tiles that end at p and start at q?

    The metal's own edge is an outline too, so only what lies clear of it counts. Where
    nothing does, as in the narrow strips of an array, the answer is no: two strips would
    keep a field gap that is much wider than the crack. A mere sliver of a tile proves nothing.
    """
    if rows[1] - rows[0] < sliver:
        return True
    L, D = (lines, dist) if axis == 0 else (lines.T, dist.T)
    for u, v in ((p - 6, p + 9), (q - 8, q + 7)):
        k = slice(max(rows[0], 0), rows[1]), slice(max(u, 0), v)
        ok = D[k] >= clear
        n = ok.sum(0)
        if (n >= least).any() and ((L[k] * ok).sum(0)[n >= least] / n[n >= least]).max() >= thr:
            return True
    return False


WALLED = 8.0                # outline from wall to wall of a channel: 5 % of the true ones stay below 3


def _wall_to_wall(marks, metal, axis, edge, step, p, q, *, deepest=40, least=6):
    """Strength of an outline that runs between p and q from the metal at ``edge`` to the next metal, 0 if there is none.

    The glow of both walls leaves the middle of such a channel free, so an outline shows in every row.
    """
    A, M = (marks, metal) if axis == 0 else (marks.T, metal.T)
    w = slice(max(p - 3, 0), q + 4)
    r = edge + step * np.arange(1, deepest)
    r = r[(r >= 0) & (r < len(M))]
    free = (M[r][:, w] == 0).all(1)
    if not free.any():
        return 0.0
    r = r[free.argmax():]
    wall = (M[r][:, w] > 0).any(1)
    r = r[:wall.argmax()] if wall.any() else r[:0]           # no second wall: ``_parted`` tells
    return float(cv2.blur(A[r][:, w].astype(np.float32), (3, 1)).min(0).max()) if len(r) >= least else 0.0


def _pieces(rows, metal, dist, tiles, stats, lab, ridge, marks, *, near=14, far=45, plate=110):
    """Group places that are one: neighbours below one metal, apart only by a crack in the tiles.

    On both sides of the metal the two must share a tile, or no outline may run between
    their tiles: one gate can have several drains. Up to ``far`` a gap may be dirt, if the
    second die shows no outline at either side of it and the metal is one short plate.
    Returns (group of every row, sides (low, high) that are no end of the diffusion).
    """
    uf, inner = list(range(len(rows))), [[False, False] for _ in rows]

    def find(i):
        while uf[i] != i:
            i = uf[i]
        return i
    by = defaultdict(list)
    for i, q in enumerate(rows):
        by[q[0], q[3], int(lab[q[1]])].append(i)
    for (_, ax, cl), ids in by.items():
        M, T = (metal, tiles) if ax == 0 else (metal.T, tiles.T)
        ids.sort(key=lambda i: rows[i][6])
        for k, i in enumerate(ids):
            s, e, _, p = rows[i][4:8]
            for j in ids[k + 1:]:
                s2, e2, p2 = rows[j][4:7]
                if p2 - p > far:
                    break
                lo, hi = max(s, s2), min(e, e2)
                if p2 < p - 3 or hi - lo < 0.6 * min(e - s, e2 - s2) or hi - lo < 14:
                    continue
                lines, thr = (ridge, 9.0) if marks is None else (marks, 4.0)
                deep = [min(int(stats[rows[i][t], 3 - ax]), int(stats[rows[j][t], 3 - ax]), 40) for t in (1, 2)]
                if any(rows[i][t] != rows[j][t] and _parted(lines, dist, ax, at, p, p2, thr)
                       for t, at in ((1, (lo - deep[0], lo - 2)), (2, (hi + 3, hi + deep[1] + 1)))):
                    continue
                if marks is not None and any(rows[i][t] != rows[j][t] and _wall_to_wall(marks, metal, ax, at, step, p, p2) >= WALLED
                                             for t, at, step in ((1, lo, -1), (2, hi, 1))):
                    continue
                if p2 - p > near and (marks is None or _drawn(marks, ax, s, e, p, 1) or _drawn(marks, ax, s2, e2, p2, -1)):
                    continue
                if p2 - p > near:
                    row = M[(lo + hi) // 2]
                    left, right = row[max(p - plate, 0):p + 1][::-1], row[p:p + plate + 1]
                    if left.all() or right.all() or left.argmin() + right.argmin() > plate:
                        continue
                if p2 - p > 1 and M[lo + 6:hi - 5, p:p2 + 1].mean() < 0.9:
                    continue
                gap = np.r_[T[max(lo - 12, 0):max(lo - 3, 1), p:p2 + 1].ravel(), T[hi + 4:hi + 13, p:p2 + 1].ravel()]
                gap = gap[gap > 0]
                if len(gap) and (lab[gap] != cl).mean() > 0.5:
                    continue
                inner[i][1] = inner[j][0] = True
                uf[find(j)] = find(i)
                break
    return [find(i) for i in range(len(rows))], inner


def _real_end(metal, axis, s, e, p, side, *, inside=24, outside=30):
    """Where the metal really stops: tiles may end a little before or after it does."""
    M = metal if axis == 0 else metal.T
    q = np.arange(p - side * inside, p + side * outside, side)
    q = q[(q >= 0) & (q < M.shape[1])]
    on = M[s + 6:e - 5, q].mean(0) > 0.5
    k = np.flatnonzero(on[: inside + 1])
    if not len(k):
        return p
    k = int(k[-1])
    stop = np.flatnonzero(~on[k:])
    return int(q[k + stop[0] - 1]) if len(stop) else p


def _first_beyond(tiles, axis, s, e, p, side, *, reach=10, rim=5):
    """Tile met first when leaving the metal at its end, or 0 if unclear.

    It must reach past the wire on both sides, as a contact pad does. What is only as
    wide as the wire is the bed of metal that was scratched off.
    """
    T = tiles if axis == 0 else tiles.T
    q = np.arange(p + side, p + side * (reach + 1), side)
    q = q[(q >= 0) & (q < T.shape[1])]
    mid, half = (s + e) // 2, max((e - s) // 6, 2)
    w = T[max(mid - half, 0):mid + half + 1, q]
    if not w.size:
        return 0
    t = w[np.arange(len(w)), (w > 0).argmax(1)]
    c = np.bincount(t).argmax()
    if (t == c).mean() < 0.7:
        return 0
    pad = T[max(s - rim, 0):e + rim + 1][:, q] == c
    return int(c) if (pad[:4].any(0) & pad[-4:].any(0) & (pad.mean(0) > 0.75)).any() else 0


def _goes_on(ridge, axis, s, e, p, side, *, thr=9.0, share=0.8, reach=(6, 26)):
    """Do both edges of a wire carry on past its end, as the outline of removed metal?"""
    R = ridge if axis == 0 else ridge.T
    a, b = (p - reach[1], p - reach[0]) if side < 0 else (p + reach[0], p + reach[1])
    if a < 0 or b > R.shape[1]:
        return False
    return all((R[max(c - 5, 0):c + 6, a:b].max(0) > thr).mean() >= share for c in (s, e))


def _tip(ridge, metal, axis, s, e, p, side, *, thr=9.0, rim=7):
    """What kind of end is this: ``bend``, ``flush``, ``broken`` or a plain ``end``?

    A contact is drawn with diffusion around it. A wire that turns a corner here, stops
    right at an outline or goes on as the outline of scratched-off metal holds none.
    """
    M, R = (metal, ridge) if axis == 0 else (metal.T, ridge.T)
    inner = slice(p, p + 13) if side < 0 else slice(max(p - 12, 0), p + 1)
    for rows in (slice(max(s - 16, 0), max(s - 3, 1)), slice(e + 4, e + 17)):
        w = M[rows, inner]
        if w.size and w.mean(1).min() > 0.35:
            return "bend"
    a, b = (p - 22, p - 8) if side < 0 else (p + 9, p + 23)
    along = [R[max(c - 3, 0):c + 8, max(a, 0):b] for c in (s, e - 5)]
    if all(w.size and np.median(w, 1).max() > thr for w in along):
        return "broken"
    a, b = (p - rim, p - 1) if side < 0 else (p + 2, p + rim + 1)
    across = R[max(s - 8, 0):e + 9, max(a, 0):b]
    if across.size and np.quantile(across, 0.2, axis=0).max() > thr:
        return "flush"
    return "end"


def _wraps(tiles, is_field, a, b, ridge, metal, axis, s, e, p, side, thr=0.6, cross_thr=9.0):
    """Does the diffusion's side outline pass by outside an open metal end?

    Then the diffusion is continuous around the tip: a wire ending in a contact, not a gate.
    """
    # The site starts where the tiles end; look for the metal's real tip from there.
    q = np.arange(p, p + 20) if side < 0 else np.arange(p, p - 20, -1)
    q = q[(q >= 0) & (q < metal.shape[1 - axis])]
    m = (metal[s + 6:e - 5, q] if axis == 0 else metal[q, s + 6:e - 5].T).mean(0) > 0.5
    if not m.any():
        return False
    p = int(q[m.argmax()])
    lo, hi = (p - 21, p - 6) if side < 0 else (p + 7, p + 22)
    lo = max(lo, 0)
    w = ridge[s - 6:e + 7, lo:hi] if axis == 0 else ridge[lo:hi, s - 6:e + 7].T
    m = metal[s - 6:e + 7, lo:hi] if axis == 0 else metal[lo:hi, s - 6:e + 7].T
    if w.shape[0] < 12 or w.shape[1] < 5 or m.any():
        return False
    # The line must be unbroken over the full height, so take a low quantile along it.
    prof = np.quantile(cv2.blur(w.astype(np.float32), (1, 5)), 0.1, axis=0)
    k = int(prof.argmax())
    line = prof[k]
    # It must be the outline of these two diffusions, not of a neighbour: between the
    # tip and the line there is nothing but them.
    q0, q1 = (lo + k + 3, p - 3) if side < 0 else (p + 4, lo + k - 2)
    if q1 - q0 < 3:
        return False
    H = tiles.shape[axis]
    def share(rows, t):                       # best row: some lie on the rim or on an outline
        rows = np.clip(rows, 0, H - 1)
        return ((tiles[rows, q0:q1] if axis == 0 else tiles[q0:q1, rows].T) == t).mean(1).max()
    if share(np.arange(s - 12, s - 3), a) < 0.7 or share(np.arange(e + 4, e + 13), b) < 0.7:
        return False
    off = max(_peak(ridge, axis, (s - 14, s - 4), (lo, hi)), _peak(ridge, axis, (e + 5, e + 15), (lo, hi)), 12.0)
    if line / off <= thr:
        return False
    # Field right behind the tip, or outlines running across the gap, prove a cut instead.
    gap = tiles[s + 3:e - 2, q0:q1] if axis == 0 else tiles[q0:q1, s + 3:e - 2]
    if is_field[gap].mean() > 0.2:
        return False
    across = [ridge[max(c - 2, 0):c + 7, q0:q1] if axis == 0 else ridge[q0:q1, max(c - 2, 0):c + 7].T for c in (s, e - 5)]
    return min(float(np.median(q, 1).max()) for q in across) <= cross_thr


def _field_beyond(tiles, is_field, ridge, axis, s, e, p, side, thr=9.0):
    """Is the diffusion cut just past an open metal end?

    Either a field tile sits there, or both diffusion edges carry on past the metal,
    parallel to it, which leaves room for nothing but field between them.
    """
    q = (p - 20, p - 8) if side < 0 else (p + 9, p + 21)
    # Median along the edge: an outline that merely crosses the window must not count.
    def edge(c):
        a0, c0 = max(q[0], 0), max(c - 2, 0)
        w = ridge[c0:c + 7, a0:q[1]] if axis == 0 else ridge[a0:q[1], c0:c + 7].T
        return float(np.median(w, 1).max()) if w.size else 0.0
    edges = [edge(c) for c in (s, e - 5)]
    if min(edges) > thr:
        return True
    lo, hi = (p - 24, p - 4) if side < 0 else (p + 5, p + 25)
    lo = max(lo, 0)
    w = tiles[s + 3:e - 2, lo:hi] if axis == 0 else tiles[lo:hi, s + 3:e - 2]
    return bool(w.size and is_field[w].mean() > 0.15)


TURNS = "a wire that turns below the strip, narrower than the minimum gate length on part of the way"
SURE = (TURNS, "bare field", "field visible", "metal narrower")       # the picture or the design rule leaves no doubt


def _vote_twins(sites, metal, lab, *, least=8, share=0.9):
    """Read a doubtful place like the many others that have the same metal around them.

    On the UM66T this gives the right answer at 99 % of the places that are certain anyway.
    """
    # What a wire does that turns is known for that very place only: for the others it counts as the gate it looks like.
    twins, was = metal_twins(metal, sites, lab), np.array([s.kind == "gate" or s.why.startswith(TURNS) for s in sites])
    for s, k, q in zip(sites, was, twins):
        if len(q) < least or s.why.startswith(SURE):
            continue
        p = was[q].mean()
        if max(p, 1 - p) < share:
            continue
        if (p > 0.5) != k:
            s.kind, s.wrapped, s.tip = "gate" if p > 0.5 else "cross", False, False
            s.why = f"rule: {int(round(max(p, 1 - p) * len(q)))} of {len(q)} places with the same metal are a {'gate' if p > 0.5 else 'plain crossing'}; here: {s.why}"
            s.conf = 0.9 * float(max(p, 1 - p))


UNSEEN = 3                  # an outline below a thin wire is stronger in 99 % of all places
EDGE_SEEN = 11              # an outline beside metal that is there beyond doubt, in the clean photo
EDGE_WITHOUT_METAL = 6      # the same where metal covers less than half of the way: 0 to 3 along real strips, 8 to 15 between two
ONE_EDGE = 0.8           # confidence in a strip of which only one edge goes on behind a wire
NARROWEST = 0.65         # the narrowest strip of diffusion, as a share of the length of a gate
LONGEST_GATE = 46           # px along the channel; what is longer needs a look at the way between


def parted(tiles, is_field, metal, box, axis, *, widest=24, reach=14):
    """Is field seen beside a narrow wire somewhere between two diffusions?

    A wire that runs from one diffusion into the other is neither a gate nor a crossing, and
    no diffusion fits below it unseen. ``box`` is the place between them, ``axis`` the way
    from one to the other. Field on one side is enough where diffusion shows further on.
    """
    x0, y0, x1, y1 = box if axis == 0 else (box[1], box[0], box[3], box[2])
    T, M = (tiles, metal) if axis == 0 else (tiles.T, metal.T)
    lo, hi = max(x0 - widest - reach, 0), min(x1 + widest + reach, M.shape[1])
    m, t = M[y0:y1, lo:hi] > 0, T[y0:y1, lo:hi]
    n, w = m.shape
    col, rows = np.arange(w), np.arange(n)
    far = np.where(m[:, x0 - lo:x1 - lo], np.abs(col[x0 - lo:x1 - lo] - (x0 + x1) / 2 + lo), 1e6)       # the wire next to the middle
    c = far.argmin(1) + x0 - lo
    ok = far.min(1) < 1e6
    left = np.maximum.accumulate(np.where(m, -1, col), 1)[rows, c]
    right = np.minimum.accumulate(np.where(m, w, col)[:, ::-1], 1)[:, ::-1][rows, c]
    ok &= (left >= 0) & (right < w) & (right - left - 1 <= widest)
    seen = []
    for start, step in ((left, -1), (right, 1)):
        k = start[:, None] + step * np.arange(reach)
        inside = (k >= 0) & (k < w)
        k = np.clip(k, 0, w - 1)
        v, stop = t[rows[:, None], k], m[rows[:, None], k] | ~inside
        hit = (v > 0) | stop
        i = hit.argmax(1)
        v = np.where(hit.any(1) & ~stop[rows, i], v[rows, i], 0)
        seen.append(np.where(v == 0, 0, np.where(is_field[v], 1, 2)))
    a, b = (np.where(ok, v, 0) for v in seen)
    both, one, diff = (a == 1) & (b == 1), a + b == 1, (a == 2) | (b == 2)
    return bool(both.any() or (one.sum() >= 2 and diff.sum() >= 8))



def edge_beside(tiles, metal, marks, a, b, box, axis, *, wide=34, along=8, off=2):
    """Strength of the outline that parts regions ``a`` and ``b`` beside the metal; 0 if metal alone parts them.

    Of all ways from one to the other that keep clear of metal, the one that meets the faintest line counts.
    """
    gx, gy = (wide, along) if axis == 0 else (along, wide)
    q = slice(max(box[1] - gy, 0), box[3] + gy), slice(max(box[0] - gx, 0), box[2] + gx)
    A, B = tiles[q] == a, tiles[q] == b
    free = (cv2.erode((metal[q] == 0).astype(np.uint8), np.ones((2 * off - 1, 2 * off - 1), np.uint8)) > 0) | A | B
    line = np.where(A | B, 0, marks[q])

    def joined(level):
        lbl = cv2.connectedComponents((free & (line <= level)).astype(np.uint8), connectivity=4)[1]
        return bool(np.intersect1d(lbl[A], lbl[B]).any())
    if not A.any() or not B.any() or not joined(255):
        return 0
    lo, hi = -1, 255                                         # not joined at lo, joined at hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if joined(mid) else (mid, hi)
    return hi


def covered(metal, box, axis, *, least=5):
    """Share of a strip's width that metal lies over; below its bends and ends the rest of the strip is plain to see."""
    m = metal[box[1]:box[3], box[0]:box[2]]
    return float(((m if axis == 0 else m.T).sum(0) >= least).mean()) if m.size else 0.0


def _beyond(tiles, lab, box, axis, cls, *, far=45, slack=8):
    """What the two strips do beyond either end of the place ``box`` that they share.

    "between": field shows between them; "line": their sides are in line; "offset": one goes on, the other
    does not; "": nothing of that; "?": the picture ends.
    """
    x0, y0, x1, y1 = box if axis == 0 else (box[1], box[0], box[3], box[2])
    T = tiles if axis == 0 else tiles.T
    h, w = T.shape
    n = y1 - y0
    rows = [np.clip(np.arange(*q), 0, h - 1) for q in ((y0 - 7, y0 - 1), (y1 + 1, y1 + 7), (y0 + n // 3, y1 - n // 3 + 1))]
    out = []
    for p in (x0 - np.arange(1, far + 1), x1 - 1 + np.arange(1, far + 1)):
        if p.min() < 0 or p.max() >= w:
            out.append("?")
            continue
        kind = []
        for r in rows:
            q = T[r][:, p]
            c = np.where(q > 0, lab[q], -1)
            kind.append(np.where((c == cls).any(0), 2, np.where(((c == NF) | (c == PF)).any(0), 1, 0)))
        a, b, c = kind
        ends = [int(np.flatnonzero(k == 1)[0]) if (k == 1).any() else None for k in (a, b)]
        ea, eb = (far if e is None else e for e in ends)
        m = np.flatnonzero(c == 1)
        m = m[m < min(ea, eb)]
        if len(m) >= 3 and (a[m[0]:ea] == 2).any() and (b[m[0]:eb] == 2).any():
            out.append("between")
        elif None not in ends and abs(ea - eb) <= slack:
            out.append("line")
        elif ends[0] is not None and (b[ea + slack:eb] == 2).any() or ends[1] is not None and (a[eb + slack:ea] == 2).any():
            out.append("offset")
        else:
            out.append("")
    return out


def side_by_side(tiles, lab, box, axis, cls, *, far=45, slack=8):
    """Are these two strips along a wire, with the wire hiding the gap between them?

    One strip that passes below a wire has its sides in line. Two strips do not: they end at
    different places, and where the wire turns away field shows between them. Both must be
    seen, at either end of the place ``box`` that they share.
    """
    return sorted(_beyond(tiles, lab, box, axis, cls, far=far, slack=slack)) == ["between", "offset"]


def two_islands(tiles, lab, stats, soft, metal, a, b, box, axis, *, level=8, faint=3.0):
    """Do two strips with one end in line lie on both sides of a thin wire?

    Field shows between them where the wire turns away. If they were the two legs of one strip, the edge at the end that
    they share would show on the metal. In the clean photo of the UM66T field shows between the sides of 5 of 2,366
    crossings: at one the metal is plain (2.0), at the others the edge is there (3.7 to 16.5).
    """
    x0, y0, x1, y1 = box
    ends = [(int(stats[t, axis]), int(stats[t, axis] + stats[t, 2 + axis])) for t in (a, b)]
    lo, hi = max(e[0] for e in ends), min(e[1] for e in ends)
    on = np.flatnonzero((metal[y0:y1, x0:x1] > 0).mean(1 - axis) > 0.6)
    shared = [abs(ends[0][k] - ends[1][k]) <= level for k in (0, 1)]
    if hi - lo < 14 or not 8 <= len(on) <= 24 or not any(shared) or "between" not in _beyond(tiles, lab, box, axis, lab[a]):
        return False
    p, q = (y0, x0)[axis] + int(on[0]), (y0, x0)[axis] + int(on[-1]) + 1
    seen = edge_lines(soft, metal, (lo, p, hi, q) if axis == 0 else (p, lo, q, hi), axis, both=True)
    return seen is not None and max(v for v, k in zip(seen, shared) if k) < faint


SIDE_SEEN = 4.0             # outline response of a strip's side seen through metal: 8 and more, or below 3


def ends_at_metal(marks, metal, tiles, lab, box, axis, *, rim=5, near=9, reach=16):
    """Does a strip end where wide metal begins, instead of passing below it?

    Outlines show through the metal of the second photo. Where the side of a strip is seen
    up to the metal, it must go on inside if the strip does.
    """
    x0, y0, x1, y1 = box if axis == 0 else (box[1], box[0], box[3], box[2])
    A, M, T = (marks, metal, tiles) if axis == 0 else (marks.T, metal.T, tiles.T)
    lo, hi = max(x0 - near - 2, 0), min(x1 + near + 2, A.shape[1])
    r = np.flatnonzero((M[y0:y1, x0:x1] > 0).mean(1) > 0.9)
    if len(r) < 2 * rim + 10:
        return False
    rows = slice(y0 + r[0] + rim, y0 + r[-1] - rim + 1)
    line = np.quantile(cv2.dilate(np.ascontiguousarray(A[rows, lo:hi]), np.ones((1, 3), np.uint8)), 0.3, axis=0)
    line = np.where((M[rows, lo:hi] > 0).all(0), line, np.nan)

    def side(x, step):
        """Outline response at this side, and whether one of the strips visibly ends here."""
        v = line[max(x - near - lo, 0):x + near - lo]
        v = float(np.nanmax(v)) if np.isfinite(v).any() else None
        seen = False
        for y in (slice(max(y0 - 7, 0), y0 - 1), slice(y1 + 1, y1 + 7)):
            for u in range(x if step > 0 else x - 1, x + step * reach, step):
                if not 0 <= u < A.shape[1] or M[y, u].any():
                    break
                t = T[y, u]
                t = t[t > 0]
                if len(t):
                    seen |= bool(np.isin(lab[t], (NF, PF)).any())
                    if seen or u != x:
                        break
        return v, seen
    got = [side(x0, -1), side(x1, 1)]
    if any(v is not None and v >= SIDE_SEEN for v, _ in got):
        return False
    return any(v is not None and seen for v, seen in got)


def extract(f: Features, seg: Segmentation, *, max_len=70, min_w=8, min_gate_gap=30, min_gate_metal=18, min_wire_gap=7, min_terminal=8,
            window_links=False, cover_rule=False, by_width="auto", names=()) -> Raw:
    n, ml, ms, _ = cv2.connectedComponentsWithStats(f.metal, connectivity=4)
    r, lab, tconf = seg.runs, seg.label, seg.conf
    is_d = DIFF[lab].astype(bool)
    is_d[0] = False
    is_f = ~is_d
    is_f[0] = False
    gap = r.e - r.s
    # A thin gap counts only between tiles that line up: one strip below a narrow wire.
    v = r.axis == 1
    lo = lambda t: np.where(v, seg.stats[t, 1], seg.stats[t, 0])                          # noqa: E731
    ext = lambda t: np.where(v, seg.stats[t, 3], seg.stats[t, 2])                         # noqa: E731
    level = (np.abs(lo(r.a) - lo(r.b)) <= 5) & (np.abs(lo(r.a) + ext(r.a) - lo(r.b) - ext(r.b)) <= 5)
    alike = is_d[r.a] & (lab[r.a] == lab[r.b]) & (r.a != r.b)
    depth = cv2.distanceTransform((f.metal > 0).astype(np.uint8), cv2.DIST_L2, 3) if f.marks is not None else None
    for i in np.flatnonzero(alike & ~level & (r.metal >= 8) & (gap >= min_wire_gap) & (gap < 15) & (r.length >= min_w)):
        level[i] = lines_up(seg.tiles, r, i)                 # one strip that turns a corner further on
        if not level[i] and f.marks is not None:             # one region that is wider on one side of the wire
            s, e, p0, p1 = int(r.s[i]) + 1, int(r.e[i]), int(r.p0[i]), int(r.p1[i]) + 1
            level[i] = line_across(f.marks, depth, (p0, s, p1, e) if r.axis[i] == 0 else (s, p0, e, p1), r.axis[i]) <= UNSEEN
    base = (r.metal > 3) & ((gap >= 15) | (gap >= min_wire_gap) & level & (r.a != r.b)) & (gap <= max_len) & (r.length >= min_w)
    pair = np.flatnonzero(base & (r.a != r.b) & is_d[r.a] & is_d[r.b] & (lab[r.a] == lab[r.b]))
    # Pieces of one metal shape between the same two tiles (oval plus its neck) are one place.
    merged = {}
    for i in pair[np.lexsort((r.p0[pair], r.axis[pair], r.b[pair], r.a[pair]))]:
        a, b, ax, s, e, p0, p1, w = (int(v[i]) for v in (r.a, r.b, r.axis, r.s, r.e, r.p0, r.p1, r.metal))
        q = merged.setdefault((a, b, ax), [])
        if q and p0 - q[-1][3] <= 14 and abs(s - q[-1][0]) < 20:
            t = q[-1]
            if w > t[4]:
                t[0], t[1], t[4] = s, e, w
            t[3] = max(t[3], p1)
        else:
            q.append([s, e, p0, p1, w])
    rows, vals = [], []
    for (a, b, ax), q in merged.items():
        for s, e, p0, p1, w in q:
            l, lo = _seam(f.ridge, f.metal, ax, s, e, p0, -1)
            h, ho = _seam(f.ridge, f.metal, ax, s, e, p1, +1)
            rows.append((a, b, ax, s, e, p0, p1, w, l, lo, h, ho))
            vals += [v for v, o in ((l, lo), (h, ho)) if not o]
    vals = np.array(vals)
    thr = _otsu(vals, 0, 1.5) if len(vals) > 20 else 0.6
    places = []
    for a, b, ax, s, e, p0, p1, w, l, lo, h, ho in rows:
        box = (p0, s, p1 + 1, e + 1) if ax == 0 else (s, p0, e + 1, p1 + 1)
        c = ml[(box[1] + box[3]) // 2, (box[0] + box[2]) // 2]
        if c == 0:
            sub = ml[box[1]:box[3], box[0]:box[2]]
            sub = sub[sub > 0]
            if not len(sub):
                continue
            c = np.bincount(sub).argmax()
        places.append((int(c), a, b, ax, s, e, p0, p1, w, l, lo, h, ho))
    faint_marks = None if f.marks is None else cv2.GaussianBlur(f.marks.astype(np.float32), (0, 0), 1)
    group, inner = _pieces(places, f.metal, f.dist, seg.tiles, seg.stats, lab, f.ridge, f.marks)
    judged = defaultdict(list)
    drawn, open_gates = None, {}                             # widths of the gates of this chip, and where it shows metal that wide over thin oxide
    if by_width is True or by_width == "auto" and seg.two_colours:
        soft = cv2.GaussianBlur(f.lab[..., 0], (3, 3), 0)
        level = edge_level(soft, f.metal)
        across = lambda site: edge_width(soft, ml, site, level)   # noqa: E731
        if seg.opened is not None:
            drawn, open_gates = _drawn_gates(seg.opened, f.metal, ml, across)
        drawn = drawn or gate_widths([across(Site("", c, a, b, (p0, s, p1 + 1, e + 1) if ax == 0 else (s, p0, e + 1, p1 + 1), ax, (0, 0), (False, False), 0))
                             for c, a, b, ax, s, e, p0, p1, *_ in places])
    for (c, a, b, ax, s, e, p0, p1, w, l, lo, h, ho), g, (il, ih) in zip(places, group, inner):
        box = (p0, s, p1 + 1, e + 1) if ax == 0 else (s, p0, e + 1, p1 + 1)
        if drawn and seg.opened is not None and (o := opening(seg.opened, ml, c, box)) < -OPENED:
            # Thin oxide on both sides: the metal works here, and its width tells how (oxide.py).
            site = Site("", c, a, b, tuple(map(int, box)), ax, (l, h), (lo, ho), 0.0)
            wide = across(site)
            gate = drawn[0] <= wide <= drawn[1]
            site.why = f"{wide:.0f} px {THIN_BELOW}: " + ("a gate" if gate else "a contact, the gates of this chip are "
                                                                      f"{drawn[0]} to {drawn[1]} px wide")
            site.narrow = wide < drawn[0]
            judged[g].append((site, o if gate else -o, 2, p1 - p0 + 1))
            continue
        if e - s >= LONGEST_GATE and parted(seg.tiles, is_f, f.metal, box, ax):
            continue
        closed = [v for v, o in ((l, lo), (h, ho)) if not o]
        real = [_real_end(f.metal, ax, s, e, pp, side) if o else pp for side, o, pp in ((-1, lo, p0), (1, ho, p1))]
        ends = [_tip(f.ridge, f.metal, ax, s, e, pp, side) if o else "" for side, o, pp in ((-1, lo, real[0]), (1, ho, real[1]))]
        mute = [i or _walled(f.metal, ax, s, e, pp, side) or not _drawn(f.marks, ax, s, e, pp, side) for i, side, pp in ((il, -1, p0), (ih, 1, p1))]
        votes = [float(np.tanh((v - thr) / (0.35 * thr))) for v, o, k in ((l, lo, 0), (h, ho, 1)) if not o and not mute[k]]
        opened = [None, None]
        for k, (side, o, pp) in enumerate(((-1, lo, real[0]), (1, ho, real[1]))):
            if o and ends[k] == "bend" and closed:           # the wire goes on: this side says nothing
                continue
            if o:          # a field tile past the metal's end proves the diffusion is cut
                t = _first_beyond(seg.tiles, ax, s, e, pp, side)
                if ends[k] == "end" and t and lab[t] == lab[a]:
                    opened[k] = 1.0                      # diffusion of the same kind right behind the tip
                elif _wraps(seg.tiles, is_f, a, b, f.ridge, f.metal, ax, s, e, pp, side):
                    opened[k] = 1.0
                elif _field_beyond(seg.tiles, is_f, f.ridge, ax, s, e, pp, side):
                    opened[k] = -1.0
                else:
                    opened[k] = 0.5
                votes.append(opened[k])
        sure = False
        z, why = (float(np.mean(votes)), "outline seam on metal") if votes else (-0.5, "as wide as a gate; no outline to follow on either side")
        if any(o and v == -1.0 for o, v in zip((lo, ho), opened)):
            z, why, sure = min(z, -0.8), "field visible between the diffusions past the metal end", True
        lo_, hi_ = max(seg.stats[a, ax], seg.stats[b, ax]), min(seg.stats[a, ax] + seg.stats[a, 2 + ax], seg.stats[b, ax] + seg.stats[b, 2 + ax])
        seen = bare_between(f, seg.mu, seg.sd, box, ax, int(lab[a]), (max(int(lo_), p0 - 30), min(int(hi_), p1 + 31)))
        if seen > 0 and f.marks is not None and edge_beside(seg.tiles, f.metal, f.marks, a, b, box, ax) >= EDGE_SEEN \
                and not narrows(seg.stats, f.metal, depth, f.marks, a, b, box, ax):
            if w < min_gate_metal or e - s >= LONGEST_GATE or covered(f.metal, box, ax) < 0.5:
                continue                                     # two regions side by side, with their outlines in between
            # Two strips, and metal as wide as a gate over the way between them.
            z, why, sure, seen = -0.7, "outlines beside the metal part the strips on both sides of it", True, 0
        if seen:
            z, why, sure = 0.95 * seen, "bare field between the diffusions" if seen < 0 else "diffusion goes on beside the metal", True
        if e - s < min_gate_gap and w < min_gate_metal:      # design rule: too narrow to cover a channel
            z, why, sure = max(z, 0.9), "metal narrower than minimum gate length", False
        elif z <= 0 and seen >= 0 and f.marks is not None and w >= min_gate_metal and _bends(seg.tiles, f.metal, box, ax, a, b):
            z, why, sure = max(z, 0.9), TURNS, False
        if z > 0 and f.marks is not None and covered(f.metal, box, ax) < 0.5 \
                and edge_beside(seg.tiles, f.metal, f.marks, a, b, box, ax) >= EDGE_WITHOUT_METAL:
            continue
        if z > 0 and e - s < LONGEST_GATE and side_by_side(seg.tiles, lab, box, ax, lab[a]):
            continue
        if z > 0 and w <= 24 and faint_marks is not None and two_islands(seg.tiles, lab, seg.stats, faint_marks, f.metal, a, b, box, ax):
            continue
        if z > 0 and w >= 25 and f.marks is not None and ends_at_metal(f.marks, f.metal, seg.tiles, lab, box, ax):
            continue
        tip = any(q == "end" and v is not None and v > TIP_FROM for q, v in zip(ends, opened))
        site = Site("", c, a, b, tuple(map(int, box)), ax, (l, h), (lo, ho), 0.0, why=why, wrapped=1.0 in opened, tip=tip)
        if drawn:
            wide = across(site)
            if wide < drawn[0]:
                z, sure, site.why = 0.9, True, f"{wide:.0f} px of metal: a wire, the gates of this chip are {drawn[0]} px and more"
            elif wide <= drawn[1]:
                z, sure, site.why = -0.9, True, f"{wide:.0f} px of metal, as wide as the gates of this chip are drawn"
            if z < 0 and seg.opened is not None and (o := opening(seg.opened, ml, c, box)) > 0 and not _part_of(box, ax, open_gates.get(c, ())):
                z, sure, site.why = max(o, 0.5), True, THICK_BESIDE + ", which no gate works through: the metal only crosses"
        judged[g].append((site, z, 2 if sure else 1 if votes else 0, p1 - p0 + 1))
    sites, same, slivers = [], [], []
    behind = _behind_cracks(r, lab, seg.stats) if f.marks is not None else {}
    for q in judged.values():
        # Pieces of one place are read alike: by those that show it best, the wide ones counting more.
        top = max(k for _, _, k, _ in q)
        n = sum(w for _, _, k, w in q if k == top)
        z = sum(z * w for _, z, k, w in q if k == top) / n
        s = max((t for t in q if t[2] == top), key=lambda t: t[3])[0]
        s.kind = "cross" if z > 0 else "gate"
        parts = [t[0] for t in q]
        if s.kind == "gate" and seg.opened is None and not (cover_rule and f.marks is not None and _below(seg.tiles, ml, s, min_gate_metal)) \
                and all(_sliver(seg.stats, tconf, t, min_terminal, behind=behind) for t in parts):
            slivers.append(s)                                # a sliver is no source or drain
            s.conf = 0.5
            continue
        s.conf = float((0.5 + 0.5 * abs(z)) * min(tconf[s.a], tconf[s.b]))
        if len(parts) > 1:
            s.why += f"; seen in {len(parts)} pieces"
            same += [(s.a, t.a) for t in parts if t.a != s.a] + [(s.b, t.b) for t in parts if t.b != s.b]
            s.box = tuple(f_(t.box[k] for t in parts) for k, f_ in enumerate((min, min, max, max)))
        sites.append(s)
    strokes, as_gate, strips, below = None, None, [], []
    if drawn and seg.opened is not None:
        sites = [s for s in sites if not crumb(s, sites, drawn[0] * NARROWEST)]
        strokes = steps.Lines(f.lab, ml)
        as_gate = _ask_lines(strokes, ml, sites, lambda s: across(s) < drawn[0])
        for s in [s for s in sites if s.kind == "cross" and opening(seg.opened, ml, s.metal, s.box) >= -OPENED]:
            n = edges_in_line(seg.tiles, s, seg.thick)
            if n == 0:
                s.kind = "apart"
            elif n == 1:
                s.conf = min(s.conf, ONE_EDGE)
            s.why += "; " + ("no edge of the strip goes on in line behind it", "one edge of the strip goes on in line behind it",
                             "both edges of the strip go on in line behind it")[n]
        sites = [s for s in sites if s.kind != "apart"]
        _one_finger(sites, lab, across, drawn[0])
    _vote_twins(sites, f.metal, lab)
    if cover_rule and f.marks is not None:                   # scratched metal is narrower than it was drawn
        thin = [s for s in sites if s.kind == "gate" and 8 <= _width(ml, s) < min_gate_metal - 1]
        soft = cv2.GaussianBlur(f.marks.astype(np.float32), (0, 0), 1) if thin else None
        for s in thin:
            if beside_only(seg.stats, s):
                continue                                     # ``thin`` sites that stay gates are dropped
            if _below(seg.tiles, ml, s, min_gate_metal):
                s.kind, s.conf, s.why = "cross", 0.9, "thin wire over one strip: both sides are in line"
            elif _edges_on(seg.tiles, ml, s, f.metal, f.marks, soft, depth):
                s.kind, s.conf, s.why = "cross", 0.85, "thin wire over one strip: both its edges show on the metal and no line across"
        sites = [s for s in sites if s.kind == "cross" or not any(s is t for t in thin)]
    if f.marks is not None:
        sites = _one_reading(_one_channel(sites), r, lab)
    # Metal that ends inside one diffusion tile: the tile wraps around it.
    for i in np.flatnonzero(base & (r.a == r.b) & is_d[r.a]):
        ax, s, e, p0, p1 = (int(v[i]) for v in (r.axis, r.s, r.e, r.p0, r.p1))
        box = (p0, s, p1 + 1, e + 1) if ax == 0 else (s, p0, e + 1, p1 + 1)
        sub = ml[box[1]:box[3], box[0]:box[2]]
        sub = sub[sub > 0]
        if len(sub):
            sites.append(Site("end", int(np.bincount(sub).argmax()), int(r.a[i]), int(r.a[i]), tuple(map(int, box)),
                              ax, (0, 0), (False, False), float(tconf[r.a[i]]), 0.95, "metal ends inside diffusion"))
    if seg.opened is None:                                   # else the openings in the oxide show all contacts
        sites += find_covers(f, seg, ml, sites, thr)
        sites += find_tips(f, seg, ml, sites)
    for w, n in passages(seg, f.metal, f.marks, longer=LONGEST_GATE, narrow=min_gate_metal):
        x, y = (w.box[0] + w.box[2]) // 2, (w.box[1] + w.box[3]) // 2
        if ml[y, x]:
            sites.append(Site("cross", int(ml[y, x]), w.a, w.b, w.box, w.axis, (0, 0), (False, False), 0.8, plain=True,
                              why=f"goes on below a wire that runs along it: no outline in between in {n} copies of the cell"))
    rails, windows = given_supplies(names, ml), seg.windows
    if len(windows) or rails:
        windows = windows[~strip_edges(windows, seg.tiles, lab, seg.stats)] if len(windows) else windows
        rails = {**find_supplies(windows, seg.tiles, lab, ml), **rails}
        lines = f.ridge if f.marks is None else f.marks
        if seg.opened is None:
            sites = reread(sites, rails, windows, lab, ml, f.metal, lines)
        if f.marks is not None:                              # below a supply line a sliver is a strip that dirt has cut up
            sites += [s for s in reread(slivers, rails, windows, lab, ml, f.metal, lines) if s.kind == "cross"]
    if seg.opened is not None:
        same += across_rims(seg.tiles, lab, seg.thick, r, seg.stats)
    if f.marks is not None:
        same += one_piece(seg.tiles, lab, f.metal, f.marks)
        aslant, wrong = slanted(seg.tiles, lab, f.metal, sites)
        sites = [s for s in sites if not any(s is q for q in wrong)]
        for m, a, b, box, ax, d in aslant:
            sites.append(Site("cross", m, a, b, box, ax, (0, 0), (False, False), 0.85, plain=True,
                              why=f"rule: one of a row of strips that all shift sideways below this wire, here by {abs(d):.0f} px, paired in order"))
        for m, a, b, box, ax in staggered_gates(seg.tiles, lab, f.metal, ml, sites):
            sites.append(Site("gate", m, a, b, box, ax, (0, 0), (False, False), 0.8,
                              why="rule: metal between two strips that it covers in turn, arriving over one and leaving over the other"))
        for m, a, b, box, ax, note in plate_gates(seg.tiles, lab, f.metal, ml, sites):
            sites.append(Site("gate", m, a, b, box, ax, (0, 0), (False, False), 0.7, why=note, plain=True))
        for m, a, b, box, ax, length, note in folded_loads(seg.tiles, lab, f.metal, ml, sites):
            sites.append(Site("gate", m, a, b, box, ax, (0, 0), (False, False), 0.7, why=note, plain=True, length=length))
    if seg.skin is None:
        ties = find_ties(f, seg, ml, ms, sites)
    else:
        ties = _read_skin(seg, ml, ms, sites, drawn, across if drawn else None)
        if seg.opened is not None:
            thin = (lambda s: across(s) < drawn[0]) if drawn else lambda s: s.narrow or across(s) < min_gate_metal
            score, tells = _ask_rims(f, seg, ml, sites, thin, strokes)
            for s in rim_windows([s for s in sites if not s.lined], seg.thick):
                s.tip, s.dark = False, 0.0
                s.why += "; a short stretch at the rim of an opening that serves another region"
            if score is not None:
                sites += contacts_led(f, seg, ml, sites, score, thin, {m for m, _, _ in ties}, drawn[0] if drawn else min_gate_metal)
                if strokes is not None:
                    strips, more = told_by_lines(f, seg, ml, sites, strokes, as_gate, score, tells, across, drawn)
                    sites += more
                    if as_gate is not None:
                        strips += field_by_tails(seg, ml, sites, as_gate)
                sites, own = own_openings(f, ml, sites, score, {m for m, _, _ in ties}, seg.opened)
                below = led_below(f, seg, ml, sites, score, {m for m, _, _ in ties}, drawn[0] if drawn else min_gate_metal, own)
                ties = alone(ties, below)
            strips = strips or []
            strips += [q for q in too_thick(seg, wire_width(f.metal), sites) if q[0] not in {t for t, _, _ in strips}]
            strips += field_goes_on(sites, lab, strips)
    return Raw(ml, ms, sites, ties, thr, [], vals, same, rails, fed(windows, seg, ml) if window_links else [],
               hooked(seg, f.metal, ml, sites) if f.marks is not None else [], strips=strips, below=below)


LONGEST_PAD = 5          # a contact is at most this many times as long as the narrowest gate is wide
PAST_GATE = 1.5          # a gate and its opening go on past the channel by at most this many widths of the narrowest gate
THICK_BESIDE = "over thick oxide"
THIN_BELOW = "of metal over thin oxide"
OPENED = 0.2             # from here on the oxide below the metal counts as thin (oxide.around_metal)


def opening(opened, ml, m, box):
    """-1 to +1: does metal ``m`` lie over thin or over thick oxide in this box? 0 if nothing is seen beside it."""
    q = slice(box[1], box[3]), slice(box[0], box[2])
    v = opened[q][ml[q] == m]
    v = v[v != 0]
    return float(v.mean()) if len(v) else 0.0


def across_rims(tiles, lab, thick, r, stats, *, rim=(5, 11), least=8, sure=0.3, ends=5, step=(6, 3, 14), alike=0.15):
    """[(tile, tile)]: strips that only the rim of an opening in the oxide parts.

    An opening is cut through the oxide after the silicon below got its impurities, so its rim lies across strips. With
    thin oxide on one side of the black line, thick oxide on the other and the same diffusion on both, it is one strip.
    Then the edges of the strip go on beyond the line too. Where an edge comes to the line and does not go on, two
    strips end there side by side (often a supply contact at the end of a row and the first strip of the next device).
    ``r``: what lies side by side (tiles.find_runs). ``rim``: width of the line in px.
    """
    at_rim = (r.a != r.b) & (r.metal <= 1) & (r.e - r.s <= rim[1] + 3)
    at_rim &= (np.minimum(thick[r.a], thick[r.b]) < -sure) & (np.maximum(thick[r.a], thick[r.b]) > sure)
    near, pairs = defaultdict(list), defaultdict(list)
    for i in np.flatnonzero(at_rim).tolist():
        a, b = int(r.a[i]), int(r.b[i])
        near[a].append(i)
        near[b].append(i)
        if lab[a] == lab[b] and DIFF[lab[a]] and rim[0] <= r.e[i] - r.s[i] <= rim[1]:
            pairs[min(a, b), max(a, b)].append(i)

    def ends_alone(me, other, places):
        """px along the line where ``me`` faces a region of another kind right beside the place where it faces ``other``."""
        n = 0
        for j in near[me]:
            left = int(r.a[j]) == me
            o = int(r.b[j]) if left else int(r.a[j])
            if o == other or lab[o] == lab[me]:
                continue
            for i in places:
                if (r.axis[i] == r.axis[j] and (int(r.a[i]) == me) == left and abs(r.s[i] + r.e[i] - r.s[j] - r.e[j]) <= 8
                        and max(r.p0[j] - r.p1[i], r.p0[i] - r.p1[j]) <= rim[1] + 3):
                    n += int(r.length[j])
                    break
        return n

    def beside_each_other(a, b, axis):
        c = 0 if axis == 0 else 1
        size = int(stats[a, c + 2]), int(stats[b, c + 2])
        lo = int(stats[a, c]) - int(stats[b, c])
        hi = lo + size[0] - size[1]
        return (lo * hi > 0 and step[0] <= max(abs(lo), abs(hi)) <= step[2] and min(abs(lo), abs(hi)) >= step[1]
                and abs(size[0] - size[1]) <= alike * min(size))

    return [(a, b) for (a, b), q in pairs.items()
            if sum(int(r.length[i]) for i in q) >= least and max(ends_alone(a, b, q), ends_alone(b, a, q)) < ends
            and not beside_each_other(a, b, r.axis[q[0]])]


def stops_here(ml, site, *, near=10, far=16, aside=12, most=0.1):
    """[(rows behind, along the wire)] of the ends at which the metal of this crossing stops at the strip or just behind it.

    A wire that only bends goes on beside its end and does not count.
    """
    x0, y0, x1, y1 = site.box if site.axis == 1 else (site.box[1], site.box[0], site.box[3], site.box[2])
    m = ml if site.axis == 1 else ml.T
    out = []
    for rows, end in ((slice(max(y0 - far, 0), max(y0 - near, 0)), slice(max(y0 - far, 0), y0 + aside)),
                      (slice(y1 + near, y1 + far), slice(max(y1 - aside, 0), y1 + far))):
        behind, wide = m[rows, x0:x1], m[end, max(x0 - aside, 0):x1 + aside]
        if behind.size and (behind == site.metal).mean() < most and not (wide[:, :aside] == site.metal).any() and not (wide[:, -aside:] == site.metal).any():
            out.append((rows, slice(x0, x1)))
    return out


def stops_inside(tiles, lab, ml, site, **how):
    """Does the metal of this crossing stop at one of its ends, with the same kind of diffusion behind it?

    A wire, and a gate as well, has no purpose there without a contact.
    """
    a = tiles if site.axis == 1 else tiles.T
    for q in stops_here(ml, site, **how):
        t = a[q]
        t = t[t > 0]
        if len(t) and lab[int(np.bincount(t).argmax())] == lab[site.a]:
            return True
    return False


LINES_OF_GATE = 3.0         # least score of steps.learn for a gate of which only the lines across its metal speak


def _ask_lines(lines, ml, sites, narrow, *, sure=0.8, enough=LINES_OF_GATE, conf=0.85):
    """Metal as wide as a gate over oxide that looks thick beside it: a gate all the same if its opening goes on past the strip.

    Returns what steps.learn does."""
    place = lambda s: (s.box, s.metal, s.axis)               # noqa: E731
    crossing = [s for s in sites if s.kind == "cross"]
    score = steps.learn(lines, [place(s) for s in sites if s.kind == "gate" and s.conf > sure],
                        [place(s) for s in crossing if narrow(s) and (s.tip or stops_here(ml, s))])
    if score is None:
        return None
    for s in crossing:
        s.reach, before, behind = score(*place(s))
        if s.reach >= enough and s.why.startswith(THICK_BESIDE):
            s.kind, s.conf = "gate", min(s.conf, conf)
            s.why = (f"as wide as a gate, and dark lines across the metal show an opening that goes on {before} and {behind} px past "
                     "the strip, as at the gates of this chip")
    return score


def rim_windows(sites, thick, *, short=16, limit=0.2):
    """Windows no longer than the rim of an opening is wide, below which the program looked for a region with thick oxide.

    There the wire just comes out of an opening that serves another region. On the CD4046, for which a photograph without
    metal shows the truth, 5 of 32 such windows were open, but 62 of 65 as short ones on regions with thin oxide.
    """
    return [s for s in sites if s.kind == "cover" and max(s.box[2] - s.box[0], s.box[3] - s.box[1]) <= short and thick[s.a] > limit]


def _ask_rims(f, seg, ml, sites, narrow, lines=None, *, sure=0.8, thick=0.3, clear=0.4):
    """Let the model that learned the look of openings on this photograph (rims.py) judge every contact, and narrow wires over strips.

    Returns its score and the kinds of diffusion on which lines at both ends of a strip tell a contact (steps.ends_tell)."""
    over = [s for s in sites if s.kind == "cross" and not s.plain and seg.label[s.a] == seg.label[s.b] and DIFF[seg.label[s.a]]]
    place = lambda s: (s.box, s.metal, s.axis)               # noqa: E731
    covers = [s for s in sites if s.kind == "cover"]
    for s in over:                                           # a wire that ends here serves this strip; a gate may end behind its channel
        s.tip = s.tip or bool(narrow(s) and stops_here(ml, s))
    ends = [s for s in covers if "metal ends here" in s.why or rims.stops(ml, s.box, s.metal)] + [s for s in over if s.tip]
    opened = [place(s) for s in sites if s.kind == "gate" and s.conf > sure] + [place(s) for s in ends]
    closed = [place(s) for s in over if not s.tip and s.reach <= 0 and (s.dark or 0) < DARK_CONTACT and opening(seg.opened, ml, s.metal, s.box) > thick]
    score = rims.learn(f.lab, f.metal, ml, seg.opened, opened, closed)
    if score is None:
        return None, ()
    for s in over + covers:
        s.rim = score(*place(s))
    strip = lambda s: (_along_strip(seg.stats, s), s.metal, s.axis)       # noqa: E731
    tells = () if lines is None else [c for c in (PD, ND) if steps.ends_tell(
        lines, [strip(s) for s in over + covers if seg.label[s.a] == c and s.rim > clear and (s.dark or 0) >= (DARK_END if s.kind == "cover" else DARK_CONTACT)],
        [strip(s) for s in over if seg.label[s.a] == c and s.rim < rims.LINED and not s.tip and (s.dark or 0) < DARK_CONTACT])]
    for s in over + covers:
        lined = s.lined = seg.label[s.a] in tells and s.rim > rims.LINED and narrow(s) and bool(lines.at_ends(*strip(s)))
        by = "stop" if s.kind == "cross" and s.tip else "end" if any(s is t for t in ends) else \
            "dark" if s.kind == "cross" else "shown" if seg.shown else "window"
        held = s.tip or (s.dark or 0) >= (DARK_END if s.kind == "cover" else DARK_CONTACT)
        if held and s.rim < rims.AGAINST[by] and not lined:
            s.tip, s.dark = False, 0.0
            s.why += f"; no opening beside the metal to the model trained on this photograph ({s.rim:.2f})"
        elif not held and s.kind == "cross" and (lined or s.rim >= rims.SURE_OPEN and narrow(s)):
            s.learned = True
    return score, tells


def _along_strip(stats, s):
    """The box of a site, along the wire as long as the strip beside it: that of a window is only the window."""
    if s.kind != "cover":
        return s.box
    k, box, t = 0 if s.axis == 1 else 1, list(s.box), stats[s.a]
    box[1 - k], box[3 - k] = int(t[1 - k]), int(t[1 - k] + t[3 - k])
    return tuple(box)


def _kind_of_row(stats, lab, t, k, *, far=150, share=0.7):
    """The kind of diffusion in the row of strips that region ``t`` lies in, which all begin and end with it; else that of its well.

    ``k``: the axis along the strips, 0 for x."""
    a, z = stats[t, k], stats[t, k] + stats[t, k + 2]
    lo, hi = stats[:, k], stats[:, k] + stats[:, k + 2]
    both = np.minimum(hi, z) - np.maximum(lo, a)
    near = np.maximum(stats[:, 1 - k] - stats[t, 1 - k] - stats[t, 3 - k], stats[t, 1 - k] - stats[:, 1 - k] - stats[:, 3 - k]) <= far
    row = near & DIFF[lab].astype(bool) & (both >= share * (z - a)) & (both >= share * (hi - lo))
    row[[0, t]] = False
    n = np.bincount(lab[row], minlength=4)
    return PD if n[PD] > n[ND] else ND if n[ND] > n[PD] else ND if lab[t] == PF else PD


def told_by_lines(f, seg, ml, sites, lines, as_gate, score, tells, width, drawn, *, widest=60, thin=(3, 10), long=(1.0, 1.5), whole=0.7):
    """What the dark lines across the wires tell where the colours told nothing: (strips, contacts).

    Under thick oxide a strip can have the colour of the field. But only a channel has an opening that goes on past both ends
    of what lies beside the wire by the distances of this chip, and where ``tells`` says so, only a contact has lines right at
    both ends. ``strips``: [(region, class, why)], regions read as field that such a wire runs along; one narrower than
    ``thin[1]`` px may be the rim of an opening and counts only beside a gate with a strip as long on its other side; then what
    lies behind that rim and is as long belongs to the strip as well. ``contacts``: sites on strips read right.
    ``long``: least length of such a contact and of such a gate, in widths of the narrowest gate; what is shorter is the end
    of an opening that serves another strip."""
    region, lab, st, strips, contacts = nearest_region(seg.tiles, 14), seg.label, seg.stats, {}, []
    held = {}
    for s in sites:
        if s.kind in ("gate", "end") or holds_contact(s):
            held.setdefault(s.metal, []).append(s.box)
    for bar in straight_bars(f.metal):
        k = 0 if bar.along == 1 else 1
        R, M, T = (region, ml, seg.tiles) if k == 0 else (region.T, ml.T, seg.tiles.T)
        at = np.arange(bar.start, bar.start + len(bar.low))
        side = [R[at, np.clip(e, 0, R.shape[1] - 1)] for e in (bar.low - 5, bar.high + 5)]
        for way, mine, other in ((-1, side[0], side[1]), (1, side[1], side[0])):
            for t in np.unique(mine[mine > 0]).tolist():
                if t in strips or DIFF[lab[t]] and lab[t] not in tells:
                    continue
                i = np.flatnonzero(mine == t)
                a, z = int(i[0]), int(i[-1]) + 1
                if z - a < max(long[0] * drawn[0], whole * st[t, 3 - k]) or len(i) < 0.8 * (z - a) or not thin[0] <= st[t, 2 + k] <= widest:
                    continue
                lo, hi = int(np.median(bar.low[a:z])), int(np.median(bar.high[a:z])) + 1
                box = (lo, int(at[a]), hi, int(at[z - 1]) + 1) if k == 0 else (int(at[a]), lo, int(at[z - 1]) + 1, hi)
                m = int(np.bincount(M[at[a:z], (lo + hi) // 2]).argmax())
                if not m or (v := score(box, m, int(k == 0))) <= rims.LINED:
                    continue
                w = width(Site("", m, 0, 0, box, int(k == 0), (0, 0), (False, False), 0.0))
                if w < drawn[0]:
                    c = lab[t] if DIFF[lab[t]] else _kind_of_row(st, lab, t, 1 - k)
                    if c not in tells or st[t, 2 + k] < thin[1] and not DIFF[lab[t]] or not lines.at_ends(box, m, int(k == 0)):
                        continue
                    if not DIFF[lab[t]]:
                        strips[t] = c, "read as field, but the lines across the wire beside it are those of a contact"
                    elif not any(q[0] < box[2] and box[0] < q[2] and q[1] < box[3] and box[1] < q[3] for q in held.get(m, ())):
                        contacts.append(Site("cover", m, t, t, box, int(k == 0), (0, 0), (False, False), 0.0, rim=v, learned=True, lined=True,
                                             why="lines run across the wire at both ends of the strip, as at the contacts of this photograph"))
                elif as_gate is not None and not DIFF[lab[t]] and z - a >= long[1] * drawn[0] and w <= drawn[1] and as_gate(box, m, int(k == 0))[0] >= LINES_OF_GATE:
                    o = other[a:z]
                    o = [int(u) for u in np.unique(o[o > 0]) if DIFF[lab[u]] and _as_long(st, u, t, 1 - k)]
                    if st[t, 2 + k] >= thin[1] or o:
                        c = int(lab[o[0]]) if o else _kind_of_row(st, lab, t, 1 - k)
                        strips[t] = c, "read as field, but the lines across the wire beside it are those of a gate: source or drain"
                        middle, x = int(at[(a + z) // 2]), int(st[t, k] if way < 0 else st[t, k] + st[t, k + 2] - 1)
                        behind = T[middle, np.clip(x + way * np.arange(1, 10), 0, T.shape[1] - 1)]
                        u = next((int(q) for q in behind if q > 0 and q != t), 0)
                        if u and not DIFF[lab[u]] and u not in strips and _as_long(st, u, t, 1 - k) and st[u, 2 + k] <= widest:
                            strips[u] = c, "read as field, but it goes on behind the rim of the opening of a gate: source or drain"
    return [(t, c, why) for t, (c, why) in strips.items()], contacts


def field_by_tails(seg, ml, sites, as_gate, *, beside=6, least=15, past=6):
    """[(region, class, why)]: regions read as n+ beside the tail of a gate, past its strip. The drawing rules let only field lie there.

    A gate and its opening go on past the strip, for else the channel would leak around its end; more diffusion beside that
    tail would make a second channel. Only gates count whose opening goes on at both ends by the distance drawn on this
    chip, taken from the place itself or, where dirt has cut the strip to pieces, from the whole length of its strips. On
    the CD4046, for which the type of the silicon is known, 49 of 50 such regions were p silicon. Beside a gate between
    p+ strips the field is the n silicon of the chip itself. It does not hold for regions read as p+: there the diffusion
    reaches some px beyond the opening."""
    region, lab, st, out, works, drawn = nearest_region(seg.tiles, 14), seg.label, seg.stats, {}, set(), []
    for s in sites:
        if s.kind != "gate":
            continue
        k = 1 if s.axis == 1 else 0                          # the wire runs along this axis
        whole, on = list(s.box), [t for t in (s.a, s.b) if t]
        if on:
            whole[k], whole[k + 2] = int(min(st[t, k] for t in on)), int(max(st[t, k] + st[t, k + 2] for t in on))
        for box in dict.fromkeys((tuple(s.box), tuple(whole))):
            if (reach := as_gate.as_drawn(box, s.metal, s.axis)) is not None:
                drawn.append((s, k, box, reach, NF if on and lab[on[0]] == PD else PF))
                works |= {s.a, s.b}
    for s, k, box, reach, field_ in drawn:
        for way, far in ((-1, reach[0]), (1, reach[1])):
            along = int(box[k] - 0.6 * far if way < 0 else box[k + 2] + 0.6 * far)
            for across in (s.box[1 - k] - beside, s.box[3 - k] + beside):
                y, x = (along, across) if k == 1 else (across, along)
                t = int(region[y, x]) if 0 <= y < region.shape[0] and 0 <= x < region.shape[1] else 0
                if t and t not in works and lab[t] == ND and st[t, k + 2] >= least and (
                        st[t, k] + st[t, k + 2] <= box[k] + past if way < 0 else st[t, k] >= box[k + 2] - past):
                    out[t] = field_, "read as n+, but it lies beside the tail of a gate, past the strip: field"
    return [(t, c, why) for t, (c, why) in out.items()]


def too_thick(seg, wire, sites=(), *, times=3.0, ever=5.5, around=40, along=0.25):
    """[(region, class, why)]: regions read as diffusion that are thicker than diffusion is drawn, ``times`` as thick as a wire.

    Diffusion is slow and leaks, so away from metal it is drawn as a strip. On the CD4035A none is thicker than 3 widths of a wire;
    on the CD4046, for which the type of the silicon is known, a guard band of p+ is the thickest at 4.8. In the solved UM66T 3 % are
    thicker than 3 and 0.1 % than 4, sources and drains of broad transistors. So a region with gates on both sides, each over this part
    of its length (``along``), may be up to ``ever`` widths thick."""
    lab, st, out = seg.label, seg.stats, []
    lined = np.zeros((len(st), 2))                           # by gates, before and behind
    for s in sites:
        if s.kind == "gate":
            for t, side in ((s.a, 0), (s.b, 1)):
                lined[t, side] += (s.box[s.axis + 2] - s.box[s.axis]) / max(int(st[t, s.axis + 2]), 1)
    for t in np.flatnonzero(DIFF[lab].astype(bool) & (np.minimum(st[:, 2], st[:, 3]) >= times * wire)):
        x, y, w, h = (int(v) for v in st[t, :4])
        piece = np.pad((seg.tiles[y:y + h, x:x + w] == t).astype(np.uint8), 1)
        thick = 2 * float(cv2.distanceTransform(piece, cv2.DIST_L2, 3).max())
        if not wire or thick < (ever if lined[t].min() >= along else times) * wire:
            continue
        near = np.unique(seg.tiles[max(y - around, 0):y + h + around, max(x - around, 0):x + w + around])
        near = near[(near > 0) & (near != t)]
        n = np.bincount(lab[near], minlength=4)
        out.append((int(t), NF if n[PD] > n[ND] else PF,
                    f"read as diffusion, but {thick:.0f} px thick, {thick / wire:.0f} times the width of a wire: field"))
    return out


def field_goes_on(sites, lab, strips):
    """[(region, class, why)]: n+ on the other side of a wire that only crosses the field told in ``strips``: the same field.

    A wire over thin oxide may lie on a strip that ends below it, so it does not count."""
    told, out = {t: c for t, c, _ in strips if c in (NF, PF)}, []
    pairs = [(s.a, s.b) for s in sites if s.kind == "cross" and THIN_BELOW not in s.why and s.a != s.b]
    while more := {v: told[u] for a, b in pairs for u, v in ((a, b), (b, a)) if u in told and v not in told and v and lab[v] == ND}:
        told.update(more)
        out += [(v, c, "read as n+, but a wire only crosses between it and the field beside the tail of a gate: field") for v, c in more.items()]
    return out


def _as_long(stats, a, b, k, *, tol=8):
    """Do two regions begin and end at the same places along axis ``k``?"""
    return abs(stats[a, k] - stats[b, k]) <= tol and abs(stats[a, k] + stats[a, k + 2] - stats[b, k] - stats[b, k + 2]) <= tol


def contacts_led(f, seg, ml, sites, score, narrow, tied, drawn, *, near=8):
    """Contacts on narrow wire for which no outline spoke: the model led along every wire (rims.led_along) sees an opening there.

    Not where a gate or a contact of the same wire is known. The strips on both sides have to be of one kind of diffusion."""
    held, region, out = {}, nearest_region(seg.tiles, 14), []
    for s in sites:
        if s.kind in ("gate", "end") or holds_contact(s):
            held.setdefault(s.metal, []).append(s)
    for m, box, axis, v in rims.led_along(score, f.metal, ml):
        s = Site("cover", m, 0, 0, box, axis, (0, 0), (False, False), 0.0, rim=v, learned=True,
                 why="to the model trained on this photograph the oxide is opened around the wire here")
        if m in tied or not narrow(s) or any(
                past_channel(g, box, round(drawn), round(PAST_GATE * drawn)) if g.kind == "gate" else
                g.box[0] - near < box[2] and box[0] < g.box[2] + near and g.box[1] - near < box[3] and box[1] < g.box[3] + near for g in held.get(m, ())):
            continue
        out += [replace(s, a=t, b=t) for t in beside_window(box, axis, region, seg.label)]
    return out


def own_openings(f, ml, sites, score, tied, opened=None):
    """(sites, tails): what is known of wires that work gates and have no contact, put right by tails.py.

    A bar that never leaves its opening is a contact where it was read as a gate. At the tail of a gate no channel remains."""
    gates, fed = {}, set(tied)
    for s in sites:
        if s.kind == "gate":
            gates.setdefault(s.metal, []).append((s.box, s.axis))
        elif s.kind == "end" or holds_contact(s):
            fed.add(s.metal)
    own, bars = tails.tails(f.metal, ml, score, gates, fed)
    bars = set(bars) | (tails.islands(ml, opened) & set(gates)) - fed if opened is not None else set(bars)
    out = []
    for s in sites:
        if s.kind == "gate" and s.metal in bars:
            out += [replace(s, kind="cover", a=t, b=t, learned=True, conf=0.0, rim=INSIDE_BAR,
                            why="metal that never leaves its opening and leads nowhere: nothing could drive a gate there") for t in {s.a, s.b} if t]
        elif s.kind != "gate" or not any(t.metal == s.metal and t.axis == s.axis and _shared(t.rest, s.box, s.axis) > 0.5 and _shared(t.rest, s.box, 1 - s.axis) > 0
                                         for t in own):
            out.append(s)
    return out, own


def _shared(a, b, k):
    """Part of the box ``b`` that lies within ``a`` along x (0) or y (1)."""
    return (min(a[k + 2], b[k + 2]) - max(a[k], b[k])) / max(b[k + 2] - b[k], 1)


INSIDE_BAR = 0.5             # what the model would have to say of such a bar: well above the least of a contact


THIN = -0.25                 # a crossing over thin oxide with at least this score is no wire above a strip, whatever else it may be


def led_below(f, seg, ml, sites, score, tied, drawn, own=(), *, near=8):
    """Strips below other wires that start in an opening at the end of a narrow wire or on its way, see under.py.

    Not from ends that work a gate. Where a contact is known already the question is only which other contact its strip leads to,
    and only if no transistor lies at it.
    A wire that works gates and has no contact anywhere must have one, so its best end is taken with a lower score as well.
    """
    held, fed = {}, set()
    for s in sites:
        if s.kind in ("gate", "end") or holds_contact(s):
            held.setdefault(s.metal, []).append(s)
            if s.kind != "gate":
                fed.add(s.metal)
    ends, best = [(t.box, t.metal, max(t.score, 0.0), True) for t in own], {}
    tailed, known, busy = {t.metal for t in own}, set(), {r for s in sites if s.kind == "gate" for r in (s.a, s.b)}
    at = [(box, m, max(score(box, m, axis), score(tail, m, axis))) for box, tail, m, axis in under.wire_ends(f.metal, ml)]
    at += [(box, m, v) for box, m, _, v in under.passing(f.metal, ml, score)
           if not any(z == m and b[0] - near < box[2] and box[0] < b[2] + near and b[1] - near < box[3] and box[1] < b[3] + near for b, z, _ in at)]
    for box, m, v in at:
        if m in tied or m in tailed or min(box[2] - box[0], box[3] - box[1]) >= drawn or any(
                g.kind == "gate" and past_channel(g, box, round(drawn), round(PAST_GATE * drawn)) for g in held.get(m, ())):
            continue
        there = [g for g in held.get(m, ()) if g.kind != "gate" and g.box[0] - near < box[2] and box[0] < g.box[2] + near and g.box[1] - near < box[3] and box[1] < g.box[3] + near]
        if there:
            if v >= under.OPEN and not any(r in busy for g in there for r in (g.a, g.b)):
                known.add(len(ends))
                ends.append((box, m, v, False))
        elif v >= under.OPEN:
            ends.append((box, m, v, m in held and m not in fed))
        elif v >= under.NEEDED and m in held and m not in fed and v > best.get(m, (None, None, -1e9))[2]:
            best[m] = box, m, v, True
    seen = {m for i, (_, m, _, _) in enumerate(ends) if i not in known}
    ends += [q for m, q in best.items() if m not in seen]
    gates, bars = [s.box for s in sites if s.kind == "gate"], [(s.box, s.metal) for s in sites if s.kind == "end" or holds_contact(s)]
    below = under.strips_below(f, seg, ml, ends, gates + [s.box for s in sites if s.kind == "cross" and s.narrow and s.rim is not None and s.rim > THIN],
                               bars, judge=score, known=known)
    return below + _across(f, ml, score, at, bars, gates, held, fed, tied, drawn, {(q.metal, q.other[1]) for q in below if q.other[0] == "m"})


def _across(f, ml, score, at, bars, gates, held, fed, tied, drawn, joined, *, same=6):
    """Strips from one opening to another that faces it across other wires (under.face_to_face). ``joined``: pairs of wires known to share a strip."""
    places = [(tuple(map(int, box)), m, v) for box, m, v in at if v >= under.OPEN and m not in tied and min(box[2] - box[0], box[3] - box[1]) < PAST_GATE * drawn and not any(
        g.kind == "gate" and past_channel(g, box, round(drawn), round(PAST_GATE * drawn)) for g in held.get(m, ()))]
    places += [(tuple(map(int, b)), m, 0.0) for b, m in bars if m not in tied and not any(
        z == m and max(abs(o[k] + o[k + 2] - b[k] - b[k + 2]) for k in (0, 1)) <= 2 * same for o, z, _ in places)]
    out = {}
    for i, j, seen, share, box in under.face_to_face(f.lab, f.metal, ml, [p[:2] for p in places], gates, score):
        (a, m, v), (_, z, w) = places[i], places[j]
        needed = any(q in held and q not in fed for q in (m, z))
        if not joined & {(m, z), (z, m)} and share > out.get((m, z), (0.0,))[0]:
            out[m, z] = share, under.Below(m, ("m", z), ((a[0] + a[2]) // 2, (a[1] + a[3]) // 2), max(v, w), seen, share, needed, box)
    return [q for _, q in out.values()]


def alone(ties, below):
    """Straps to the body without those to which a strip leads from another wire: a bar that belongs to a wire is no lone bar."""
    bars = {m for m, _, _ in ties}
    led = {m for q in below or () if q.other[0] == "m" and (q.metal in bars) != (q.other[1] in bars) for m in (q.metal, q.other[1])}
    return [t for t in ties if t[0] not in led]


def holds_contact(s):
    """Is this place over diffusion taken as a contact?"""
    return s.learned or s.tip or (s.dark or 0) >= (DARK_END if s.kind == "cover" else DARK_CONTACT)


def past_channel(gate, box, beside, past, *, flare=14):
    """Is this box at a channel, or right behind its end where the gate and its opening go on?

    ``beside``: distance in any direction. Along the metal it may be up to ``past``, also where the gate gets wider at its end.
    """
    k, g = gate.axis, gate.box
    along, off = max(box[k] - g[k + 2], g[k] - box[k + 2]), max(box[1 - k] - g[3 - k], g[1 - k] - box[3 - k])
    return max(along, off) < beside or 0 < along <= past and off <= flare


def _contacts_with_caps(seg, ml, sites, drawn, across, *, dark=DARK_CONTACT):
    """Metal as wide as a gate that ends at diffusion is a contact (skin.capped): correct ``sites`` in place."""
    channels = [s for s in sites if s.kind == "gate"]
    past = PAST_GATE * drawn[0]
    for m, box, axis, regions in capped(seg.opened, seg.thick, seg.tiles, seg.label, ml, (drawn[0] * NARROWEST, drawn[0] * LONGEST_PAD)):
        if across(Site("cover", m, 0, 0, box, axis, (0, 0), (False, False), 0.9)) < drawn[0]:
            continue                                         # skin.opened_windows finds those
        here = []
        for s in channels:
            if s.metal == m:
                far = max(s.box[0] - box[2], box[0] - s.box[2], s.box[1] - box[3], box[1] - s.box[3])
                k = 1 if s.axis == 1 else 0                  # the metal of the gate runs along this side of its box
                inside = min(s.box[k + 2], box[k + 2]) - max(s.box[k], box[k]) >= 0.5 * (s.box[k + 2] - s.box[k])
                if far < 0 and inside:
                    here.append(s)
                elif far <= past:
                    break                                    # the end of a gate whose body was read wrong
        else:
            sites[:] = [s for s in sites if not any(s is t for t in here)]
            for t in regions:
                sites.append(Site("cover", m, t, t, box, axis, (0, 0), (False, False), 0.9, dark=float(dark),
                                  why="the metal ends here in an opening of the oxide with diffusion around its end: no gate ends like that"))


def _read_skin(seg, ml, ms, sites, drawn, across=None, *, wire=16.5, inside=8, alone=(26, 12.0), reach=40):
    """Tell every contact site how dark the window on its wire is (0: none), add windows no site was found for, return the straps.

    Lone metal much wider than a gate is a strap, not a gate. A gate ends over field, whatever its end looks like.
    ``alone``: least length and strength of a window where the outlines alone did not tell of a crossing.
    ``across`` tells how wide the metal of a site is in the photo.
    """
    known, shade = seg.skin[0], seg.skin[3]
    broad = {m for m in {s.metal for s in sites} if drawn and min(ms[m, 2:4]) > drawn[1]}
    if seg.opened is None:
        broad |= lone_bars(sites, ml, ms, seg.tiles, seg.label)
    if seg.opened is not None and across:
        _contacts_with_caps(seg, ml, sites, drawn, across)
    ties = body_straps(seg.tiles, seg.label, seg.conf, seg.skin, ml, ms, {s.metal for s in sites if s.kind == "gate"} - (broad if seg.opened is None else set()),
                       seg.opened, seg.thick)
    tied = {m for m, _, _ in ties}
    on = {}
    narrow = drawn[0] if drawn else wire
    for w in contact_windows(shade, ml, narrow, light=seg.skin[4]) if seg.opened is None else \
            opened_windows(seg.opened, ml, narrow, drawn[1] if drawn else None):
        on.setdefault(w[0], []).append(w)
    met = set()
    for s in sites:
        if s.kind == "gate" and s.metal in tied and seg.opened is None:
            s.kind, s.conf, s.why = "cross", 0.9, "below a strap that ties the source to its body"
        if seg.opened is not None and s.kind == "cross" and not s.plain and seg.label[s.a] == seg.label[s.b] and DIFF[seg.label[s.a]]:
            s.tip = s.tip or stops_inside(seg.tiles, seg.label, ml, s)
        if s.kind in ("cross", "end", "cover"):
            if s.kind != "cover" or seg.opened is None:      # those are known by what lies around the metal's end already
                s.dark = 0.0
            if s.kind == "cross" and seg.opened is not None and opening(seg.opened, ml, s.metal, s.box) > OPENED:
                continue                                     # over thick oxide; a window that reaches into it belongs to something else
            for w in on.get(s.metal, ()):
                k = 0 if w[2] == 0 else 1
                if min(w[1][k + 2], s.box[k + 2]) - max(w[1][k], s.box[k]) >= min(inside, s.box[k + 2] - s.box[k]) \
                        and min(w[1][3 - k], s.box[3 - k]) > max(w[1][1 - k], s.box[1 - k]):
                    s.dark = max(s.dark, w[3] - (SHORT[1] if s.kind == "cross" and w[1][k + 2] - w[1][k] < SHORT[0] else 0.0))
                    met.add(w)
    near = nearest_region(seg.tiles, 14)
    channels = {}                                            # a gate's own opening goes on past its channel: no contact there
    for s in sites:
        if s.kind == "gate" and seg.opened is not None:
            channels.setdefault(s.metal, []).append(s)
    for m, windows in on.items():
        for w in windows:
            if any(past_channel(g, w[1], round(narrow), round(PAST_GATE * narrow)) for g in channels.get(m, ())):
                continue
            if m in tied or w in met or seg.opened is None and (w[3] < alone[1] or max(w[1][2] - w[1][0], w[1][3] - w[1][1]) < alone[0]):
                continue
            for t in beside_window(w[1], w[2], near, seg.label):
                sites.append(Site("cover", m, t, t, w[1], w[2], (0, 0), (False, False), 0.9, dark=w[3],
                                  why="the oxide was opened around the wire here" if seg.opened is not None else
                                  f"a contact window shows on the wire here, {w[3]:.0f} levels darker and yellower than the metal around"))
    if seg.opened is not None:
        return ties
    known_ = {(s.metal, t) for s in sites if s.kind in ("cover", "end", "cross") and s.dark >= (DARK_CONTACT if s.kind == "cross" else DARK_END) for t in (s.a, s.b)}
    channels = {(s.metal, t) for s in sites if s.kind == "gate" for t in (s.a, s.b)}
    for m, t, box, axis, v in strip_ends(seg.tiles, seg.label, shade, ml, round(drawn[0]) if drawn else round(wire)):
        if m in tied or (m, t) in known_ or (m, t) in channels and v < DARK_CONTACT:
            continue
        if v < DARK_CONTACT and min(box[2] - box[0], box[3] - box[1]) > (drawn[0] if drawn else wire) and any(
                s.metal == m and s.kind == "gate" and s.box[0] - reach < box[2] and box[0] < s.box[2] + reach
                and s.box[1] - reach < box[3] and box[1] < s.box[3] + reach for s in sites):
            continue                                         # the end of a gate
        sites.append(Site("end", m, t, t, box, axis, (0, 0), (False, False), 0.9 if v >= DARK_END else 0.8, dark=max(v, DARK_END),
                          why="the wire ends at this strip: it would have no purpose there without a contact"))
    return ties


def _bends(tiles, metal, box, axis, a, b, *, wire=16, rim=14, least=10, few=8, share=0.33, pad=8):
    """Is it a wire that crosses the strip and turns there? It is as narrow as a wire on part of the way then.

    Between two strips on both sides of a gate there is more room than the outlines need (``rim``), even at its neck.
    Less of the way is enough (``few``) where the metal is hardly wider than a wire anywhere: that is no gate's neck.
    """
    x0, y0, x1, y1 = box
    q = (slice(max(y0 - pad, 0), y1 + pad), slice(x0, x1)) if axis == 0 else (slice(y0, y1), slice(max(x0 - pad, 0), x1 + pad))
    t, m = (tiles[q], metal[q]) if axis == 0 else (tiles[q].T, metal[q].T)
    on_a, on_b = t == a, t == b
    both = on_a.any(0) & on_b.any(0)
    gap = np.argmax(on_b, 0) - (len(t) - np.argmax(on_a[::-1], 0))
    wide = (m > 0).sum(0)
    ok = both & (wide > 0) & (wide < wire) & (gap > 0) & (gap - wide <= rim)
    longest = max((len(v) for v in "".join("x" if v else " " for v in ok).split()), default=0)
    slim = (wide > 0).any() and (wide[wide > 0] < wire + 2).mean() >= 0.9
    return longest >= max(few if slim else least, share * both.sum())


def _one_reading(sites, r, lab, *, crack=9, beside=10):
    """Take a crossing into the gate beside it if one metal has both between the same two strips.

    If the strip went on below the metal, both strips would be one and the gate beside it no transistor.
    Such pairs come from dirt that parts the end of one strip, so that the end of the channel is judged
    on its own: there the metal narrows to a wire, and the edges of the neck look like those of a strip.
    """
    piece = {}

    def find(t):
        while piece.get(t, t) != t:
            t = piece[t]
        return t
    for i in np.flatnonzero((r.metal <= 1) & (r.e - r.s <= crack) & (r.length >= 4) & (r.a != r.b) & (lab[r.a] == lab[r.b]) & DIFF[lab[r.a]]):
        piece[find(int(r.a[i]))] = find(int(r.b[i]))
    groups, gone = defaultdict(list), set()
    for s in sites:
        if s.kind in ("gate", "cross") and s.a != s.b:
            groups[s.metal, s.axis, find(s.a), find(s.b)].append(s)
    for (_, axis, _, _), q in groups.items():
        k = axis                                             # the channel runs along x for a vertical strip
        gates = [s for s in q if s.kind == "gate"]
        for c in q:
            for g in gates if c.kind == "cross" else ():
                apart = max(c.box[k] - g.box[k + 2], g.box[k] - c.box[k + 2])
                level = min(c.box[3 - k], g.box[3 - k]) - max(c.box[1 - k], g.box[1 - k])
                if apart <= beside and level >= 8 and id(c) not in gone:
                    g.box = tuple(f(u, v) for f, u, v in zip((min, min, max, max), g.box, c.box))
                    g.why += "; its end behind a crack in the strip is part of it"
                    gone.add(id(c))
    return [s for s in sites if id(s) not in gone]


def _one_finger(sites, lab, across, least, *, gap=10, level=10, reach=40):
    """Read a crossing right behind a gate on the same finger of metal as more of the gate, in place.

    The body lies between a gate and the next contact on the same wire. Pieces that touch come from a grain that
    makes the metal look narrow, or from a strip whose class changes along the gate. The crossing must not be longer
    than all that is known of the gate within ``reach``, or as wide as a gate: ``least``, the width of the narrowest one.
    """
    gates = [s for s in sites if s.kind == "gate"]
    for c in [s for s in sites if s.kind == "cross"]:
        k = c.axis
        away = lambda g: max(c.box[k] - g.box[k + 2], g.box[k] - c.box[k + 2])       # noqa: E731, B023
        same = [g for g in gates if g.metal == c.metal and g.axis == k and lab[g.a] == lab[c.a] and away(g) <= reach     # noqa: B023
                and min(c.box[3 - k], g.box[3 - k]) - max(c.box[1 - k], g.box[1 - k]) >= level]
        if any(away(g) <= gap for g in same) \
                and (c.box[k + 2] - c.box[k] <= sum(g.box[k + 2] - g.box[k] for g in same) or across(c) >= least):
            c.kind, c.conf = "gate", min(c.conf, ONE_EDGE)
            c.why += "; a gate, as the same finger of metal is one right beside it"


def _one_channel(sites):
    """Join two gate sites that are one channel: a wire crosses the strip on one side of it and hides the middle."""
    cross = {(s.metal, *sorted((s.a, s.b))): s for s in sites if s.kind == "cross"}
    side, gone = defaultdict(list), set()
    for s in sites:
        if s.kind == "gate":
            side[s.metal, s.axis, 0, s.a].append((s, s.b))
            side[s.metal, s.axis, 1, s.b].append((s, s.a))
    for (m, axis, _, _), q in side.items():
        k = axis                                             # the channel runs along x for a vertical strip
        q = sorted(q, key=lambda v: v[0].box[k])
        for (s, t), (s2, t2) in zip(q, q[1:]):
            c = cross.get((m, *sorted((t, t2)))) if t != t2 else None
            if c is None or c.axis == axis or id(s) in gone or not (s.box[k + 2] - 3 <= c.box[k] and c.box[k + 2] <= s2.box[k] + 3):
                continue
            s2.box = tuple(f(u, v) for f, u, v in zip((min, min, max, max), s.box, s2.box))
            s2.conf = max(s.conf, s2.conf)
            s2.why += "; goes on below the wire that crosses the strip beside it"
            gone.add(id(s))
    return [s for s in sites if id(s) not in gone]


def in_line(tiles, s, wire, ml=None, *, slack=5, halo=11, near=10):
    """Do the diffusions on both sides of a thin wire have their sides in line, as one strip has?

    ``halo`` is how far the tiles stay away from metal and outlines. A wider gap may hide field.
    Metal beside one of them (``ml``) hides its rim: there one side in line is enough, the other may lie ``halo`` px off.
    """
    x0, y0, x1, y1 = s.box if s.axis == 0 else (s.box[1], s.box[0], s.box[3], s.box[2])
    if y1 - y0 > wire + 2 * halo:
        return False
    T = tiles if s.axis == 0 else tiles.T
    a = np.flatnonzero((T[max(y0 - near, 0):y0] == s.a).any(0))
    b = np.flatnonzero((T[y1:y1 + near] == s.b).any(0))
    if not len(a) or not len(b):
        return False
    off = [abs(int(a[0] - b[0])), abs(int(a[-1] - b[-1]))]
    if ml is not None and min(off) <= slack < max(off) <= halo:
        M, low = ml if s.axis == 0 else ml.T, off[0] > off[1]
        k = max(a[0], b[0]) if low else min(a[-1], b[-1])                                      # the rim that lies further in
        r = slice(y1, y1 + near) if k == (b[0] if low else b[-1]) else slice(max(y0 - near, 0), y0)
        side = M[r, max(k - halo - 2, 0):k] if low else M[r, k + 1:k + halo + 3]
        return bool((side > 0).any(1).mean() > 0.6)
    return max(off) <= slack


def widen(tiles, stats, lab, ml, s, *, reach=60, behind=14, thin=8, cover=0.6, slit=28):
    """The box of gate ``s``, extended to where the same channel goes on beside it.

    Next to metal a region can be cut in two, or a sliver of it read as something else, because
    of the shade the metal throws. The channel is one if the metal covers it and the regions on
    both sides are the same, or pieces of the same strip. One side is enough where nothing can be
    told on the other: the same wire covers it, or it is a slit of less than ``slit`` px between two wires.
    """
    v = s.axis == 0
    T, M = (tiles, ml) if v else (tiles.T, ml.T)
    x0, y0, x1, y1 = s.box if v else (s.box[1], s.box[0], s.box[3], s.box[2])
    top, across, thick = (1, 0, 3) if v else (0, 1, 2)

    def piece(t, of):                                        # another piece of the strip ``of``?
        a, b = stats[t], stats[of]
        gap = max(a[across], b[across]) - min(a[across] + a[5 - thick], b[across] + b[5 - thick])
        crumb = min(a[4], b[4]) < 250                        # what dirt left of the strip has no straight side
        return lab[t] == lab[of] and gap <= 5 and abs(int(a[top]) - int(b[top])) <= (12 if crumb else 4)

    def shows(line, of):                                     # does the same strip lie on this side of the metal?
        for t in line[line > 0]:
            if t == of or piece(t, of):
                return 1
            if stats[t, thick] > thin:                       # a region of its own
                return -1
        return 0

    def hidden(met):                                         # metal seen from the gate outwards
        if (met[:behind] == s.metal).mean() > 0.9:
            return True
        free = np.flatnonzero(met == 0)
        return len(free) > 0 and free[0] <= 5 and bool((met[free[0]:free[0] + slit] > 0).any())

    def goes_on(p):
        col = T[max(y0 - 3 - behind, 0):y1 + behind + 3, p]
        k = y0 - max(y0 - 3 - behind, 0)
        met = M[y0:y1, p]
        if (met == s.metal).mean() < cover or (met[met > 0] != s.metal).any():
            return False
        one, two = shows(col[:k + 1][::-1], s.a), shows(col[len(col) - behind - 4:], s.b)
        if one == two == 1:
            return True
        if one != 1 and two == 1:
            return hidden(M[max(y0 - slit - 8, 0):y0 + 4, p][::-1]) or (None if one == 0 else False)
        if two != 1 and one == 1:
            return hidden(M[y1 - 4:y1 + slit + 8, p]) or (None if two == 0 else False)
        return False

    def further(p, way):                                     # beside metal a few columns show nothing on one side
        for k in range(1, 11):
            if not lo <= p + way * k < hi:
                return None
            if g := goes_on(p + way * k):
                return p + way * k
            if g is False and k >= 6:
                return None
        return None
    lo, hi, p0, p1 = max(x0 - reach, 0), min(x1 + reach, T.shape[1]), x0, x1
    while (p := further(p0, -1)) is not None:
        p0 = p
    while (p := further(p1 - 1, 1)) is not None:
        p1 = p + 1
    return (p0, y0, p1, y1) if v else (y0, p0, y1, p1)


def _behind_cracks(r, lab, stats, *, crack=5, share=0.8, least=12):
    """{(region, axis): widest region of the same class right behind a crack that runs along all of it}."""
    out = {}
    for i in np.flatnonzero((r.metal <= 1) & (r.e - r.s <= crack) & (r.length >= least) & (r.a != r.b) & (lab[r.a] == lab[r.b]) & DIFF[lab[r.a]].astype(bool)):
        k = int(r.axis[i])
        for t, o in ((int(r.a[i]), int(r.b[i])), (int(r.b[i]), int(r.a[i]))):
            if r.length[i] >= share * stats[t, 2 + k]:
                out[t, k] = max(out.get((t, k), 0), int(stats[o, 3 - k]))
    return out


def _sliver(stats, conf, s, least, *, long=20, thin=5, sure=0.9, behind=None):
    """Is one side of gate ``s`` too thin to be a source or drain?

    Between two wires only a slit of a strip can be seen. That is one if it runs along the
    whole channel and its class is beyond doubt.
    """
    for t in (s.a, s.b):
        across, along = stats[t, 3 - s.axis], stats[t, 2 + s.axis]
        if across >= thin and (behind or {}).get((t, s.axis), 0) >= least:
            continue                                         # dirt has split a strip along its edge
        if across < least and not (across >= thin and along >= long and conf[t] >= sure and s.box[2 + s.axis] - s.box[s.axis] >= long):
            return True
    return False


def _below(tiles, ml, s, min_gate_metal):
    """Is this one strip that passes below a wire too thin for a gate?"""
    w = _width(ml, s)
    return 8 <= w < min_gate_metal - 1 and in_line(tiles, s, w, ml)


def beside_only(stats, s, *, least=0.5):
    """Do both strips of thin crossing ``s`` lie side by side for much wider than the crossing itself?

    A strip that passes below a thin wire does so with its whole width. If the metal between both is thin on a
    small part of their width only, they are two strips that end below wider metal, and the thin part is its rim.
    """
    ends = [(int(stats[t, s.axis]), int(stats[t, s.axis] + stats[t, 2 + s.axis])) for t in (s.a, s.b)]
    common = min(q[1] for q in ends) - max(q[0] for q in ends)
    return s.box[2 + s.axis] - s.box[s.axis] < least * common


def _edges_on(tiles, ml, s, metal, marks, soft, depth, *, least=4.5):
    """Do both edges of one strip show on the wire above it, and no line across? Then dirt may hide more of its sides than usual."""
    v = edge_lines(soft, metal, s.box, s.axis)
    return v is not None and v >= least and line_across(marks, depth, s.box, s.axis) <= UNSEEN \
        and in_line(tiles, s, _width(ml, s) + 4, slack=11)


def _width(ml, s):
    """Median width of the metal between the two diffusions of a site, in px."""
    m = ml[s.box[1]:s.box[3], s.box[0]:s.box[2]] == s.metal
    return float(np.median(m.sum(0 if s.axis == 0 else 1))) if m.size else 0.0


def crumb(s, sites, least, *, gap=14, off=8):
    """Is a site shorter along the wire than any strip is wide, with no other piece of the same crossing next to it?

    Two regions that touch the same wire at a corner of an opening are no strip that goes on below it.
    """
    k = 0 if s.axis == 0 else 1
    long = lambda q: q.box[k + 2] - q.box[k]                 # noqa: E731
    if long(s) >= least:
        return False
    return not any(q is not s and q.metal == s.metal and q.axis == s.axis and q.kind == s.kind and long(q) >= least
                   and s.box[k] - q.box[k + 2] <= gap and q.box[k] - s.box[k + 2] <= gap and abs(s.box[1 - k] - q.box[1 - k]) <= off
                   and abs(s.box[3 - k] - q.box[3 - k]) <= off for q in sites)


def edges_in_line(tiles, s, thick=None, *, deep=5, gap=6, slack=6):
    """How many of the two edges of a strip go on in line behind a wire that crosses it: 0, 1 or 2.

    A strip below thick oxide was drawn as one shape, so what comes out behind the wire is as wide as what went in, or
    it turns a corner there and one edge goes on. Two regions that merely face each other have no edge in common.
    A strip (``thick`` over 0) that ends in the wider opening of a contact (below 0) counts as 2.
    """
    T = tiles if s.axis == 0 else tiles.T
    x0, y0, x1, y1 = s.box if s.axis == 0 else (s.box[1], s.box[0], s.box[3], s.box[2])
    m, ends = (x0 + x1) // 2, []
    for t, rows in ((s.a, slice(max(y0 - deep, 0), y0)), (s.b, slice(y1, y1 + deep))):
        c = np.flatnonzero((T[rows] == t).any(0))
        if not len(c):
            ends.append((x0, x1 - 1))
            continue
        cut = np.flatnonzero(np.diff(c) > gap)
        lo, hi = np.r_[c[0], c[cut + 1]], np.r_[c[cut], c[-1]]
        i = np.argmin(np.maximum(lo - m, 0) + np.maximum(m - hi, 0))
        ends.append((int(lo[i]), int(hi[i])))
    (a0, a1), (b0, b1) = ends
    n = int(abs(a0 - b0) <= slack) + int(abs(a1 - b1) <= slack)
    if n < 2 and thick is not None:
        (p, u0, u1), (q, v0, v1) = sorted(((s.a, a0, a1), (s.b, b0, b1)), key=lambda e: e[2] - e[1])
        if thick[p] > 0 > thick[q] and u0 >= v0 - slack and u1 <= v1 + slack:
            return 2
    return n


def _drawn_gates(opened, metal, ml, across):
    """(``gate_widths`` from the metal over thin oxide alone, {metal: [(box, axis)] of the pieces as wide as that})."""
    at = lambda box: int(ml[(box[1] + box[3]) // 2, (box[0] + box[2]) // 2])             # noqa: E731
    wide = lambda box, axis: across(Site("", at(box), 0, 0, box, axis, (0, 0), (False, False), 0)) if at(box) else 0.0     # noqa: E731
    drawn, gates = gate_widths(widths_over_thin_oxide(opened, metal, wide)), defaultdict(list)
    for box, axis in open_stretches(opened, metal, gap=NEXT_OPENING) if drawn else ():
        if drawn[0] <= wide(box, axis) <= drawn[1]:
            gates[at(box)].append((box, axis))
    return drawn, gates


def _part_of(box, axis, pieces, *, share=0.6):
    """Does ``box`` lie along one of the ``pieces`` for ``share`` of its length? The oxide of a gate is the same all along."""
    k = 1 if axis == 1 else 0                                # the metal runs along this side of the box
    return any(axis == other and min(q[3 - k], box[3 - k]) > max(q[1 - k], box[1 - k])
               and min(q[k + 2], box[k + 2]) - max(q[k], box[k]) >= share * (box[k + 2] - box[k]) for q, other in pieces)


def edge_level(light, metal, *, share=0.25):
    """Brightness that parts metal from what lies beside it: nearer to the dark side, as grains darken the metal."""
    on, off = np.median(light[metal > 0][::7]), np.median(light[metal == 0][::7])
    return float(off + share * (on - off))


def edge_width(light, ml, s, level, *, far=22, least=4):
    """Width of the metal of a site between its two edges in the photo, in px, with fractions; the median along the site.

    The mask loses the rim of the metal where grains lie in it, by a few px here and none there. The edges themselves
    are sharp. ``light`` is the brightness, slightly smoothed.
    """
    x0, y0, x1, y1 = s.box
    a, b = (x0, x1) if s.axis == 1 else (y0, y1)
    A = max(a - far, 0)
    cut = (lambda q: q[y0:y1, A:b + far]) if s.axis == 1 else (lambda q: q[A:b + far, x0:x1].T)
    on, l = cut(ml) == s.metal, cut(light).astype(np.float32)
    on[:, :a - A] = on[:, b - A:] = False
    k = np.flatnonzero(on.sum(1) >= least)
    if not len(k):
        return _width(ml, s)
    on, l, n = on[k], l[k], on.shape[1]
    r, out = np.arange(len(k)), []
    for flip in (False, True):
        o, q = (on[:, ::-1], l[:, ::-1]) if flip else (on, l)
        i = o.argmax(1)                                      # the outermost pixel of the mask, and from there outwards
        dark = (q < level) & (np.arange(n) < i[:, None])
        j = np.where(dark.any(1), n - 1 - dark[:, ::-1].argmax(1), 0)
        v, u = q[r, j], q[r, np.minimum(j + 1, n - 1)]
        out.append(j + np.where(u > v, np.clip((level - v) / np.maximum(u - v, 1e-3), 0, 1), 0))
    return float(np.median(n - 1 - out[0] - out[1]))


def find_covers(f: Features, seg: Segmentation, ml, sites, thr, *, reach=12, max_half=14.0, min_span=12, max_span=110, min_depth=16):
    """Diffusion strips that end underneath a wire.

    A channel needs diffusion on both sides and field never needs to touch metal, so
    a strip whose full width runs into a narrow wire and does not come out again is a
    contact. A strip that does so at gate-wide metal has lost its other half: ``lost``.
    """
    lab, conf = seg.label, seg.conf
    is_d = DIFF[lab].astype(bool)
    is_d[0] = False
    dt = cv2.distanceTransform(f.metal, cv2.DIST_L2, 3)
    inside = tips = None
    if f.marks is not None:
        inside = np.where(dt >= 4, f.marks, 0)               # a bend of the wire is no outline of a strip
        tips = np.array([(x, y, ml[y, x]) for x, y in wire_ends(f.metal, widest=2 * max_half) if ml[y, x]]).reshape(-1, 3)
    known, taken = defaultdict(list), defaultdict(list)
    drains = {t for s in sites if s.kind == "gate" for t in (s.a, s.b)} if f.marks is not None else set()
    for s in sites:
        known[s.a, s.metal].append(s.box)
        known[s.b, s.metal].append(s.box)
        taken[s.metal].append(s.box)
    # Only diffusion pixels close to metal can start a strip end.
    pts = cv2.findNonZero(((f.dist <= reach + 1) & (f.dist > 0)).astype(np.uint8) & is_d.astype(np.uint8)[seg.tiles])
    out = []
    if pts is None:
        return out
    px, py = pts.reshape(-1, 2).T.astype(np.int64)
    for axis in (0, 1):
        T, M, D = (seg.tiles, ml, dt) if axis == 0 else (seg.tiles.T, ml.T, dt.T)
        H = T.shape[0]
        ay, ax_ = (py, px) if axis == 0 else (px, py)
        for sg in (1, -1):
            edge = T[np.clip(ay + sg, 0, H - 1), ax_] == 0
            y, x = ay[edge], ax_[edge]
            t, m, dist = T[y, x], np.zeros(len(y), np.int64), np.zeros(len(y), int)
            live = np.ones(len(y), bool)
            for k in range(1, reach + 1):
                yy = np.clip(y + sg * k, 0, H - 1)
                live &= T[yy, x] == 0
                hit = live & (M[yy, x] > 0)
                m[hit], dist[hit] = M[yy, x][hit], k
                live &= ~hit
            sel = m > 0
            y, x, t, m, dist = (v[sel] for v in (y, x, t, m, dist))
            if not len(y):
                continue
            o = np.lexsort((x, m, t))
            y, x, t, m, dist = (v[o] for v in (y, x, t, m, dist))
            brk = np.r_[True, (t[1:] != t[:-1]) | (m[1:] != m[:-1]) | (np.diff(x) > 6) | (np.abs(np.diff(y)) > 12)]
            st = np.flatnonzero(brk)
            en = np.r_[st[1:], len(y)] - 1
            for i, j in zip(st, en):
                x0, x1 = int(x[i]), int(x[j])
                if not min_span <= x1 - x0 + 1 <= max_span:
                    continue
                c = (i + j) // 2
                yb = int(np.median(y[i:j + 1]))
                # the wire must take the strip's whole width at that end
                row = T[min(max(yb - sg * 10, 0), H - 1), max(x0 - 60, 0):x1 + 60] == t[c]
                if row.sum() > 1.35 * (x1 - x0 + 1) + 6:
                    continue
                ys = np.clip(yb + sg * np.arange(1, 45), 0, H - 1)
                half = float(D[min(ys[0], ys[29]):max(ys[0], ys[29]) + 1, x0:x1 + 1].max())
                run = int(np.argmin(np.r_[M[ys, (x0 + x1) // 2] == m[c], False][dist[c]:])) or 1
                y0, y1 = sorted((yb + sg * 2, yb + sg * (int(dist[c]) + min(run, 30))))
                box = (x0, y0, x1 + 1, y1 + 1) if axis == 0 else (y0, x0, y1 + 1, x1 + 1)
                seen_px = seg.stats[t[c], 3 if axis == 0 else 2]
                if seen_px < min_depth and not (seen_px >= 8 and int(t[c]) in drains):      # a scrap between two wires is no strip
                    continue
                if any(box[0] < b[2] + 6 and b[0] < box[2] + 6 and box[1] < b[3] + 6 and b[1] < box[3] + 6
                       for b in known[int(t[c]), int(m[c])]):
                    continue
                # One spot of metal is either a gate, a crossing or a strip-end contact.
                if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken[int(m[c])]):
                    continue
                # Side outlines must run on below the metal; if the strip closed before it, they stop.
                probe = T[min(max(yb - sg * 5, 0), H - 1), max(x0 - 60, 0):x1 + 60] == t[c]
                at = np.flatnonzero(probe) + max(x0 - 60, 0)
                xl, xr = (int(at[0]), int(at[-1])) if len(at) else (x0, x1)
                ym = yb + sg * int(dist[c])
                on_, off_ = (tuple(sorted((u, v))) for u, v in ((ym + sg * 2, ym + sg * 13), (yb - sg * 12, yb - sg)))
                side = [_peak(f.ridge, axis, on_, w) / max(_peak(f.ridge, axis, off_, w), 12.0)
                        for w in ((xl - 8, xl + 1), (xr, xr + 9))]
                cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
                stops = inside is not None and ((tips[:, 2] == m[c]) & (np.abs(tips[:, 0] - cx) < 45) & (np.abs(tips[:, 1] - cy) < 45)).any()
                seen = float(np.mean([np.tanh((v - thr) / (0.35 * thr)) for v in side])) > 0.2
                if stops:
                    # Metal ends only where it has something to do, so here a faint outline will do.
                    deep = tuple(sorted((ym + sg * 5, ym + sg * min(run - 4, 16))))
                    side = [max(v, _line_below(inside, axis, deep, w, (xl + 4, xr - 3))) for v, w in zip(side, ((xl - 8, xl + 1), (xr, xr + 9)))]
                z = float(np.mean([np.tanh((v - thr) / (0.35 * thr)) for v in side]))
                if z <= 0.2:
                    continue
                # Both outlines come out again on the far side: the strip only passes below.
                yf = yb + sg * (int(dist[c]) + run)
                if run < len(ys) - 14:
                    span = tuple(sorted((yf + sg * 3, yf + sg * 14)))
                    past = [_peak(f.ridge, axis, span, w) / max(_peak(f.ridge, axis, off_, w), 12.0) for w in ((xl - 6, xl), (xr + 1, xr + 7))]
                    if f.marks is not None and not stops:
                        ground = f.metal[tuple(slice(*q) for q in ((span, (xl - 8, xr + 9)) if axis == 0 else ((xl - 8, xr + 9), span)))]
                        if not ground.any():
                            past = [max(v, _line_below(f.marks, axis, span, w, (xl + 4, xr - 3))) for v, w in zip(past, ((xl - 6, xl + 1), (xr, xr + 7)))]
                    if min(past) > 0.7:
                        continue
                q = float(conf[t[c]]) * (0.5 + 0.5 * z) * (1.0 if seen else 0.7)
                other = _behind(T[min(max(yf + sg * 4, 0), H - 1), x0:x1 + 1], lab, int(t[c])) if 8 <= run < 18 and not stops else 0
                if other:
                    out.append(Site("cross", int(m[c]), *((int(t[c]), other) if sg > 0 else (other, int(t[c]))), tuple(map(int, box)), axis, tuple(side), (False, False),
                                    min(q, 0.85), why="diffusion of the same type goes on behind the wire"))
                    continue
                kind, why = ("cover", "diffusion ends under a wire") if half <= max_half else \
                            ("lost", "gate-wide metal with diffusion on one side only")
                out.append(Site(kind, int(m[c]), int(t[c]), int(t[c]), tuple(map(int, box)), axis,
                                tuple(side), (False, False), q, why=why, tip=bool(stops)))
    return out


def _behind(row, lab, t, *, least=8):
    """The region of the type of ``t`` that ``row``, a line just behind a wire, meets on at least so many pixels; 0 if there is none."""
    ids, n = np.unique(row[row > 0], return_counts=True)
    same = [(int(k), int(i)) for i, k in zip(ids, n) if k >= least and i != t and lab[i] == lab[t]]
    return max(same)[1] if same else 0


def find_tips(f: Features, seg: Segmentation, ml, sites, *, reach=12):
    """Wire ends pointing straight into diffusion: a wire stops there only to contact it."""
    lab, conf = seg.label, seg.conf
    H, W = f.metal.shape
    views = [(lambda a: a, lambda x, y: (x, y)), (lambda a: a[:, ::-1], lambda x, y: (W - 1 - x, y)),
             (lambda a: a.T, lambda x, y: (y, x)), (lambda a: a.T[:, ::-1], lambda x, y: (y, H - 1 - x))]
    taken = defaultdict(list)
    for s in sites:
        taken[s.metal].append(s.box)

    def scan(k):
        view, back = views[k]
        M, T, out = np.ascontiguousarray(view(f.metal)), view(seg.tiles), []
        for x, y0, y1 in _tips(M, wmin=7, wmax=26):
            w = T[y0 + 1:y1, x + 1:x + reach + 6]
            if w.shape[1] < reach or w.shape[0] < 4:
                continue
            first = np.where(w.any(1), (w > 0).argmax(1), 99)
            if np.median(first) > reach:
                continue
            t = w[np.arange(len(w)), np.minimum(first, w.shape[1] - 1)]
            c = int(np.bincount(t[t > 0]).argmax())
            if DIFF[lab[c]] and (t == c).mean() > 0.7:
                (ax, ay), (bx, by) = back(x - 14, y0), back(x + 4, y1)
                out.append((c, (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)), k // 2))
        return out
    with ThreadPoolExecutor(4) as ex:
        found = [q for r in ex.map(scan, range(4)) for q in r]
    out = []
    for t, b, ax in found:
        sub = ml[b[1]:b[3] + 1, b[0]:b[2] + 1]
        sub = sub[sub > 0]
        if not len(sub):
            continue
        m = int(np.bincount(sub).argmax())
        if any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] for q in taken[m]):
            continue
        out.append(Site("end", m, t, t, tuple(map(int, b)), ax, (0, 0), (False, False), float(conf[t]) * 0.9,
                        why="wire end points into diffusion"))
    return out


def find_ties(f: Features, seg: Segmentation, ml, ms, sites=(), *, long_px=(24, 75), short_px=(8, 26), longest=1000):
    """Isolated metal bars beside a diffusion: source-to-body straps, i.e. supply pins.

    The shortest are drawn 26 px long and come out at 24 to 28 (docs/BENCHMARKS.md).
    """
    w, h, a = ms[:, 2], ms[:, 3], ms[:, 4]
    lng, sht = np.maximum(w, h), np.minimum(w, h)
    ok = (lng >= long_px[0]) & (lng <= long_px[1]) & (sht >= short_px[0]) & (sht <= short_px[1]) & (a > 0.7 * w * h)
    ok &= (lng >= long_px[0] + 2) | (lng >= 1.5 * sht)       # shorter and nearly square: a scrap of something else
    out = []
    lab, conf = seg.label, seg.conf
    channel = {s.metal for s in sites if s.kind == "gate" and s.conf > 0.7}
    for m in np.flatnonzero(ok[1:]) + 1:
        if m in channel:                       # the stump of a broken gate, not a strap
            continue
        x, y, ww, hh = (int(v) for v in ms[m, :4])
        ax, (s, e), (p0, p1) = (0, (y, y + hh), (x, x + ww - 1)) if ww > hh else (1, (x, x + ww), (y, y + hh - 1))
        if sum(_goes_on(f.ridge, ax, s, e, q, side) for side, q in ((-1, p0), (1, p1))) == 2:
            continue                           # a scrap of a broken wire: its edges carry on both ways
        p = 11
        win = seg.tiles[max(y - p, 0):y + hh + p, max(x - p, 0):x + ww + p]
        t, c = np.unique(win[win > 0], return_counts=True)
        k = DIFF[lab[t]].astype(bool)
        if k.any():
            t, c = t[k], c[k]
            # A strap serves one body: never let it join p+ and n+ (that would short the rails).
            kind = max((PD, ND), key=lambda q: (c * conf[t])[lab[t] == q].sum())
            t, c = t[lab[t] == kind], c[lab[t] == kind]
            o = np.argsort(-c)
            for j in o[: 1 + int(len(o) > 1 and c[o[1]] > 0.4 * c[o[0]])]:
                out.append((int(m), int(t[j]), float(conf[t[j]])))
            if f.marks is not None:
                got = {k for i, k, _ in out if i == m}
                out += [(int(m), k, float(conf[k])) for k in crumbs_at((x, y, ww, hh), seg.tiles, lab, kind, seg.stats) if k not in got]
    for m in np.flatnonzero((lng > long_px[1]) & (lng <= longest) & (sht >= short_px[0]) & (sht <= short_px[1]) & (a > 0.5 * w * h)):   # a slot in it bulges
        if m and m not in channel:
            out += [(int(m), t, float(conf[t])) for t in _strap(seg.tiles, lab, [int(v) for v in ms[m, :4]])]
    return out


def _strap(tiles, lab, bar, *, reach=22, share=0.7, body_share=0.6, least=0.4):
    """Diffusion regions that a long metal bar ties to the body below them, if it is such a strap.

    A strap lies on the edge of a source: diffusion all along one side, the body it sits in all
    along the other. A wire of that length passes by both kinds on either side. Dirt may hide
    a part of either side: the shares are meant of what can be read, and that has to be ``least``.
    """
    x, y, w, h = bar
    T, (u, v, n, t) = (tiles, (x, y, w, h)) if w >= h else (tiles.T, (y, x, h, w))
    sides = []
    for r in (np.arange(v - 5, v - reach, -1), np.arange(v + t + 4, v + t + reach - 1)):
        r = r[(r >= 0) & (r < len(T))]
        if not len(r):
            return []
        q = T[r][:, u + 2:u + n - 2]
        sides.append(q[(q > 0).argmax(0), np.arange(q.shape[1])])
    for d, body in ((PD, NF), (ND, PF)):
        for a, b in (sides, sides[::-1]):
            on, off = (lab[a] == d) & (a > 0), (lab[b] == body) & (b > 0)
            if min((a > 0).mean(), (b > 0).mean()) >= least and on.sum() >= share * (a > 0).sum() and off.sum() >= body_share * (b > 0).sum():
                return [int(k) for k, c in zip(*np.unique(a[on], return_counts=True)) if c >= 8]
    return []

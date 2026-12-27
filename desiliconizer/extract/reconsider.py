"""Read a few regions the other way where that brings transistors to life.

Colours leave some regions open: a second labelling costs next to nothing. Which one is
right shows in the metal. Real diffusion leads somewhere: every piece has a contact, or lies
between two gates that do. Field read as diffusion gives gates too, but dead ones.

So for every region beside a wide piece of metal that is no gate yet, the cheapest labelling
with that region exchanged is found, and the live gates on it are counted from the metal alone.
What looks better is then extracted in full, and kept only if the extraction finds live gates
there and found none before.
Every change is an inference and is reported as one; docs/BENCHMARKS.md has the numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..segmentation.contacts import beside, past_edge
from ..segmentation.metalgate import CLEAR_COST, CLEAR_LINE, ND, NF, PD, PF, Segmentation, clear_line
from .polarity import DUAL, wire_ends

SWAP = np.zeros(4, int)
SWAP[[NF, PF, PD, ND]] = PD, ND, NF, PF
GATE_PX, LONGEST_PX = 18, 70
SPLIT_PX = 5                         # drawn outlines are 6-9 px wide
NEED = {"dual": 1, "swap": 2}        # live gates to gain; field and strip exchanged alone is a weaker case
WORTH = 6.0                          # what one live gate may cost


@dataclass
class Reading:
    tiles: np.ndarray
    classes: np.ndarray
    kind: str
    cost: float
    gain: int
    box: tuple


class Live:
    """Counts gates between two diffusions that both lead somewhere."""

    def __init__(self, seg: Segmentation, metal, *, least=8, around=20, joined=()):
        """``joined``: pairs of regions known to be one strip."""
        r, n = seg.runs, len(seg.stats)
        self.joined = [(int(a), int(b)) for a, b in joined]
        ok = (r.metal > 3) & (r.a != r.b) & (r.e - r.s <= LONGEST_PX) & (r.length >= least)
        self.wide = self._at(r, np.flatnonzero(ok & (r.metal >= GATE_PX)), n)
        self.thin = self._at(r, np.flatnonzero(ok & (r.metal < GATE_PX) & (r.length >= 12)), n)
        for i in np.flatnonzero((r.metal <= 1) & (r.a != r.b) & (r.e - r.s <= SPLIT_PX) & (r.length >= 6)):      # one strip, parted by a speck
            self.thin[int(r.a[i])].append(int(r.b[i]))
            self.thin[int(r.b[i])].append(int(r.a[i]))
        for a, b in self.joined:
            self.thin[a].append(b)
            self.thin[b].append(a)
        self.touch = np.zeros(n, bool)
        if seg.contacts is not None:
            both = seg.contacts.both
            for near in beside(seg.contacts.rows if both is None else np.vstack([seg.contacts.rows, both]), metal, seg.tiles):
                self.touch[list(near)] = True
        if seg.edges is not None:
            for t in past_edge(seg.edges, seg.tiles):
                self.touch[t] = True
        # Half the width of the metal. The end of a plate is the edge of a gate, not a contact.
        self.half = cv2.distanceTransform(metal, cv2.DIST_L2, 3)
        for x, y in wire_ends(metal, widest=GATE_PX - 1):    # an end with one region all round it
            w = seg.tiles[max(y - around, 0):y + around + 1, max(x - around, 0):x + around + 1]
            t, k = np.unique(w[w > 0], return_counts=True)
            if k.sum() > 40 and k.max() > 0.75 * k.sum():
                self.touch[t[k.argmax()]] = True
        for t in _under_bars(metal, seg.tiles):
            self.touch[t] = True

    @staticmethod
    def _at(r, which, n):
        out = [[] for _ in range(n)]
        for i in which:
            a, b = int(r.a[i]), int(r.b[i])
            out[a].append(b)
            out[b].append(a)
        return out

    def gates(self, lab, tiles, *, hops=4):
        """Pairs of regions with a live gate between them, at least one of them in ``tiles``."""
        area = edge = {int(t) for t in tiles}
        for _ in range(hops):
            edge = {o for t in edge if lab[t] in (PD, ND) for o in self.wide[t] + self.thin[t] if lab[o] == lab[t]} - area
            area = area | edge
        root = {t: t for t in area}

        def find(t):
            while root[t] != t:
                t = root[t]
            return t

        strips = [t for t in area if lab[t] in (PD, ND)]
        for t in strips:
            for o in self.thin[t]:
                if o in root and lab[o] == lab[t]:
                    root[find(t)] = find(o)
        pairs = {(t, o) for t in strips for o in self.wide[t] if t < o and o in root and lab[o] == lab[t] and find(o) != find(t)}
        return _living({(a, b): (find(a), find(b)) for a, b in pairs}, {find(t) for t in strips if self.touch[t]} | {find(t) for t in edge}, set(tiles))


def _under_bars(metal, tiles, *, thick=(8, 34), longest=1000, reach=16, share=0.4):
    """Regions along a side of a lone bar of metal. It touches no other metal, so it must touch what lies below it."""
    _, lb, st, _ = cv2.connectedComponentsWithStats(metal, connectivity=4)
    short, long = np.minimum(st[:, 2], st[:, 3]), np.maximum(st[:, 2], st[:, 3])
    ok = (short >= thick[0]) & (short <= thick[1]) & (long >= 1.5 * short) & (long <= longest) & (st[:, 4] > 0.7 * short * long)
    ok[0] = False
    for x, y, w, h, _ in st[ok].tolist():
        flat = w >= h
        for near in ((slice(max(y - reach, 0), y), slice(x, x + w)) if flat else (slice(y, y + h), slice(max(x - reach, 0), x)),
                     (slice(y + h, y + h + reach), slice(x, x + w)) if flat else (slice(y, y + h), slice(x + w, x + w + reach))):
            q = tiles[near] if flat else tiles[near].T
            t, k = np.unique(q[q > 0], return_counts=True)
            yield from (int(i) for i in t if (q == i).any(0).mean() > share)


def _living(pairs, ends, tiles):
    """Of gates {(tile, tile): (net, net)} those with something behind both sides."""
    alive = {v for q in pairs.values() for v in q}
    while True:
        beyond = {v: set() for v in alive}
        for a, b in pairs.values():
            if a in alive and b in alive:
                beyond[a].add(b)
                beyond[b].add(a)
        dead = {v for v in alive if v not in ends and len(beyond[v]) < 2}
        if not dead:
            return {k for k, (a, b) in pairs.items() if a in alive and b in alive and (k[0] in tiles or k[1] in tiles)}
        alive -= dead


def _extracted(raw, live: Live, lab):
    """The same from an extraction: {(tile, tile): (net, net)} and the nets with a contact."""
    root = {}

    def find(t):
        while root.setdefault(t, t) != t:
            t = root[t]
        return t

    ends = set(np.flatnonzero(live.touch & np.isin(lab, (PD, ND))).tolist())
    for s in raw.sites:
        if s.kind == "cross":
            root[find(int(s.a))] = find(int(s.b))
        x0, y0, x1, y1 = s.box
        if s.kind == "cover" or (s.kind == "end" or s.kind == "cross" and s.tip) and 2 * live.half[y0:y1, x0:x1].max(initial=0) < GATE_PX:
            ends.add(int(s.a))
    for a, b in live.joined:
        if lab[a] == lab[b]:
            root[find(a)] = find(b)
    pairs = {(int(s.a), int(s.b)): (find(int(s.a)), find(int(s.b))) for s in raw.sites if s.kind == "gate"}
    return {k: v for k, v in pairs.items() if v[0] != v[1]}, {find(t) for t in ends}


def clear_pairs(seg: Segmentation):
    """Pairs of groups with an outline between them that the clean photo shows beyond doubt, as an array of two columns."""
    c, r, grp = seg.contacts, seg.runs, seg.problem.grp
    if c is None or c.marks is None:
        return np.zeros((0, 2), int)
    line = clear_line(r, c.metal, c.marks)
    k = np.flatnonzero((line >= CLEAR_LINE[0]) & (line < CLEAR_LINE[1]) & (grp[r.a] != grp[r.b]))
    return np.unique(np.sort(np.c_[grp[r.a[k]], grp[r.b[k]]], 1), axis=0)


def readings(seg: Segmentation, live: Live, *, limit=12.0, reach=350, lines=None):
    """Other labellings that cost at most ``limit`` and bring gates to life, best first.

    ``lines`` are pairs from ``clear_pairs``. The labelling as a whole was found without them (see ``by_outlines``),
    but of two readings of a few regions the one that they fit is the cheaper one.
    """
    q, lab, st = seg.problem, seg.label, seg.stats
    out = []
    ask = {int(q.grp[t]) for t in range(1, len(st)) if live.wide[t] and not live.gates(lab, [t], hops=2)} - {int(q.grp[0])}
    for kind, table in (("dual", DUAL), ("swap", SWAP)):
        seen = set()
        for g in sorted(ask):
            force = {g}
            for _ in range(5):
                groups, cost = q.other(sorted(force, key=lambda h: h != g), table)
                if lines is not None and len(lines):
                    near = lines[np.isin(lines, groups).any(1)]
                    y = np.where(np.isin(near, groups), table[q.x[near]], q.x[near])
                    cost = max(cost + float((CLEAR_COST[y[:, 0], y[:, 1]] - CLEAR_COST[q.x[near[:, 0]], q.x[near[:, 1]]]).sum()), 0.0)
                if cost > limit or g not in groups:            # some regions never gain from it, or are given
                    break
                groups = groups[(np.abs(q.centre[groups] - q.centre[g]) < reach).all(1)]
                if (key := groups.tobytes()) in seen:
                    break
                seen.add(key)
                t = np.concatenate([q.members[h] for h in groups])
                new = lab.copy()
                new[t] = table[lab[t]]
                gain = len(live.gates(new, t)) - len(live.gates(lab, t))
                if gain >= NEED[kind] and cost <= WORTH * gain:
                    b = st[t]
                    box = (int(b[:, 0].min()), int(b[:, 1].min()), int((b[:, 0] + b[:, 2]).max()), int((b[:, 1] + b[:, 3]).max()))
                    out.append(Reading(t, new[t], kind, float(cost), gain, box))
                # What faces a new strip across a wide piece of metal was read like it, so it goes the same way.
                more = {int(q.grp[o]) for i in t if new[i] in (PD, ND) for o in live.wide[i] if lab[o] == lab[i] and new[o] == lab[o]}
                if not more - force:
                    break
                force |= more
    return sorted(out, key=lambda v: (-v.gain, v.cost))


def _type_from_around(seg, v: Reading, pairs):
    """n+ within bare substrate, or p+ within bare well, is no transistor: take the other type.

    Only if every gate lies within the region itself, so that no neighbour has settled the type.
    """
    own = set(v.tiles.tolist())
    if any((a in own) != (b in own) for a, b in pairs):
        return v.classes
    r, lab = seg.runs, seg.label.copy()
    lab[v.tiles] = v.classes                 # field read anew along with the strip is what lies around it
    strip = {int(t) for t, c in zip(v.tiles, v.classes) if c in (PD, ND)}
    a, b = (np.isin(k, list(strip)) for k in (r.a, r.b))
    k = np.flatnonzero((a ^ b) & (r.metal == 0) & (r.e - r.s <= 12))
    o = np.where(a[k], r.b[k], r.a[k])
    px = np.bincount(lab[o], r.length[k], 4)
    out = v.classes.copy()
    if px[NF] > 0.7 * px.sum():
        out[v.classes == ND] = PD
    elif px[PF] > 0.7 * px.sum():
        out[v.classes == PD] = ND
    return out


def reconsider(seg: Segmentation, raw, extract, metal, *, rounds=3, limit=12.0, joined=()):
    """Returns (segmentation, extraction, list of (box, tiles, text)); ``extract`` maps a segmentation to sites.

    ``joined``: pairs of regions with no line between them (``unparted``).
    """
    done = []
    if seg.contacts is None or seg.problem is None:
        return seg, raw, done
    live = Live(seg, metal, joined=joined)
    refused, lines = set(), clear_pairs(seg)
    for _ in range(rounds):
        picked, taken = [], np.zeros(len(seg.stats), bool)
        for v in readings(seg, live, limit=limit, lines=lines):
            if not taken[v.tiles].any() and v.tiles.tobytes() not in refused:
                picked.append(v)
                taken[v.tiles] = True
        if not picked:
            break
        trial = seg.with_classes(np.concatenate([v.tiles for v in picked]), np.concatenate([v.classes for v in picked]))
        before, after = _extracted(raw, live, seg.label), _extracted(extract(trial), live, trial.label)
        good = []
        for v in picked:
            own = set(v.tiles.tolist())
            a, b = _living(*before, own), _living(*after, own)
            if not a and len(b) >= NEED[v.kind] and v.cost <= WORTH * len(b):           # nothing worked there, now something does
                v.classes = _type_from_around(seg, v, b)
                good.append(v)
                done.append((v.box, v.tiles, f"{len(v.tiles)} regions read the other way: {len(b)} transistors there lead somewhere, none before"))
            else:
                refused.add(v.tiles.tobytes())
        if not good:
            break
        seg = seg.problem.settle(seg, np.concatenate([v.tiles for v in good]), np.concatenate([v.classes for v in good]))
        raw = extract(seg)
    return seg, raw, done

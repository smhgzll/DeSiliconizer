"""Long buried conductors that were read as field together with the ring around them.

A strip that carries a net below other wires lies between two rings of the opposite field. Exchange strip and field
for all of them at once, and the picture fits nearly as well: the colours of p+ and p field hardly differ, nor do
those of n+ and n field. What decides is where the strip leads. If one end of it is known, and gates wait there for a
driver that no other wire brings, it has to go on; right behind the next wire, in line, it cannot be field. The
cheapest reading in which it goes on all the way is taken if it ends at the contact of another wire.
"""
from __future__ import annotations

import numpy as np

from ..segmentation.classes import ND, NF, PD, PF
from .polarity import DUAL

SAME_COLOUR = {PD: PF, ND: NF}


def _across(r, *, wire=(4, 17), rims=12, least=12):
    """Runs that cross a thin wire and leave no room beside it for an outline and another region."""
    return np.flatnonzero((r.metal >= wire[0]) & (r.metal <= wire[1]) & (r.a != r.b) & (r.e - r.s - 1 <= r.metal + rims) & (r.length >= least))


def driverless(d):
    """({region: net} of the strips in nets that control gates but have no driver, {region: metal that has a contact there})."""
    gates, ends = {t.gate for t in d.transistors}, {n for t in d.transistors for n in (t.source, t.drain)}
    rails = {d.vdd, d.gnd}
    starts = {int(t): n.id for n in d.nets if n.id in gates and n.id not in ends | rails for t in n.tiles}
    signal = {m for n in d.nets if n.id not in rails for m in n.metal}
    touched = {}
    for c in d.contacts:
        if c.metal in signal and c.tile is not None:
            touched.setdefault(int(c.tile), set()).add(int(c.metal))
    return starts, touched


def buried(seg, starts, touched, *, limit=25.0, whole=0.75, rounds=8):
    """[(box, tiles, classes, cost, text)] of the strips that go on. ``starts``: region -> net, see ``driverless``.

    ``touched``: regions with a contact of some wire -> the metal of these wires.
    """
    p, lab, st, r = seg.problem, seg.label, seg.stats, seg.runs
    if p is None or not starts:
        return []
    near = {}
    for i in _across(r):
        a, b, n = int(r.a[i]), int(r.b[i]), int(r.length[i])
        near.setdefault(a, []).append((b, n, int(r.axis[i])))
        near.setdefault(b, []).append((a, n, int(r.axis[i])))
    known, out, used = len(p.grp), [], set()
    for t, net in starts.items():
        c = int(lab[t])
        if c not in SAME_COLOUR:
            continue
        field = SAME_COLOUR[c]
        force = {int(p.grp[o]) for o, n, ax in near.get(t, ()) if o < known and lab[o] == field and n >= whole * st[t, 2 + ax]}
        end, groups, cost = None, None, 0.0
        for _ in range(rounds if force else 0):
            groups, cost = p.other(sorted(force), DUAL)
            if cost > limit or not force <= {int(g) for g in groups}:
                groups = None
                break
            tiles = np.concatenate([p.members[g] for g in groups])
            new = lab.copy()
            new[tiles] = DUAL[lab[tiles]]
            strip = [int(q) for q in tiles if new[q] == c]
            ends = {o for q in strip for o, _, _ in near.get(q, ()) if new[o] == c and starts.get(o) != net and o not in strip}
            end = next((q for q in [*strip, *ends] if touched.get(q)), None)
            more = {int(p.grp[o]) for q in strip for o, _, _ in near.get(q, ()) if o < known and new[o] == field} - force
            if not more:
                break
            force |= more
        else:
            groups = None
        if groups is None or end is None or used & {int(g) for g in groups}:
            continue
        used |= {int(g) for g in groups}
        b = st[tiles]
        box = (int(b[:, 0].min()), int(b[:, 1].min()), int((b[:, 0] + b[:, 2]).max()), int((b[:, 1] + b[:, 3]).max()))
        out.append((box, tiles, new[tiles], float(cost), f"a strip that ends at gates without a driver goes on below the next wire: {len(tiles)} regions read as "
                    f"strip and field exchanged, up to the contact of another wire; the colours are {cost:.0f} against it"))
    return out

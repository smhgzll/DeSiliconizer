"""What the circuit asks of places that the picture alone leaves open: a driver's other half, and strips that only pass below.

All rules look at the finished netlist, and all ask for a layout that leaves one explanation only:

* a net is driven one way. Beside its metal lies a small region read as field; in line with it come
  the gate of the existing half and, behind that, a strip of the missing kind. With p and n, strip and
  gap exchanged the region is the missing drain, and colours and neighbours hardly mind (``turned_halves``);
* the same with a single region between that gate and a thin wire, read as field though the net goes on
  behind the wire (``swapped_drains``);
* one transistor alone joins two nets that have no other transistor, and one of them drives gates.
  Then nothing would ever drive them: the strip passes below the wire (``lone_passages``);
* the only contact of a gate wire lies on the source of an inverter that this wire itself drives. The wire
  has no driver, and the inverter works only if that source is a supply: an option, tied for good (``tied_options``).

* one half of a transmission gate ends in a strip without a contact, right below the wire that the other
  half leads to (``other_channels``).

What is found is an inference and is reported as one.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from ..segmentation.classes import ND, NF, PD, PF
from .metalgate import Site
from .polarity import DUAL
from .reconsider import SWAP

BACK = {PD: PF, ND: NF}                                      # how a strip looks when p and n, strip and gap are exchanged


def _across(p, seg, ml, gates, kind, *, far=130, edge=9, share=0.5):
    """(strip, metal, axis, box) of a channel between region ``p`` and a strip of a kind, below one of the metals, or None."""
    x, y, w, h = (int(v) for v in seg.stats[p, :4])
    lab, best = seg.label, None
    for axis, T, M, a, n, lo, hi in ((1, seg.tiles, ml, y, h, x, x + w), (0, seg.tiles.T, ml.T, x, w, y, y + h)):
        for step in (1, -1):
            hit = []
            for k in range(a, a + n):
                own = np.flatnonzero(T[k, lo:hi] == p)
                if not len(own):
                    continue
                s = lo + int(own[-1] if step == 1 else own[0])
                cut = slice(s, s + far + 2 * edge) if step == 1 else slice(s, max(s - far - 2 * edge, 0), -1)
                m, t = M[k, cut], T[k, cut]
                on = np.flatnonzero(m)
                if not len(on) or on[0] > edge or m[on[0]] not in gates or (t[1:on[0]] > 0).any() and (t[1:on[0]] != p).any():
                    continue
                off = np.flatnonzero(m[on[0]:] != m[on[0]])
                if not len(off) or m[on[0] + off[0]] or off[0] > far:
                    continue
                e = int(on[0] + off[0])
                u = t[e:e + edge]
                u = u[u > 0]
                if len(u) and lab[u[0]] == kind:
                    hit.append((int(u[0]), int(m[on[0]]), k, s + step * int(on[0]), s + step * (e - 1)))
            if len(hit) < share * n:
                continue
            (strip, metal), c = Counter(q[:2] for q in hit).most_common(1)[0]
            if c < share * n or best and c <= best[0]:
                continue
            q = np.array([q[2:] for q in hit if q[:2] == (strip, metal)])
            u, v = sorted((int(np.median(q[:, 1])), int(np.median(q[:, 2]))))
            box = (u, int(q[:, 0].min()), v + 1, int(q[:, 0].max()) + 1) if axis else (int(q[:, 0].min()), u, int(q[:, 0].max()) + 1, v + 1)
            best = c, strip, metal, axis, box
    return best and best[1:]


def turned_halves(d, seg, ml, nets, *, cost=6.0, near=11, touch=40, largest=130):
    """List of (box, regions, their classes, gate site, text) for drivers whose other half is read with p and n exchanged.

    ``nets``: ids of the nets with half a driver.
    """
    P, lab, st, out = seg.problem, seg.label, seg.stats, []
    if P is None:
        return out
    have, by, net = defaultdict(set), defaultdict(set), {n.id: n for n in d.nets}
    for t in d.transistors:
        for n in {t.source, t.drain}:
            have[n].add(t.type)
            by[n].add(t.gate)
    for n in sorted(nets):
        if n in (d.vdd, d.gnd) or n not in net or len(have[n]) != 1:
            continue
        kind = PD if have[n] == {"nmos"} else ND
        gates = {m for g in by[n] if g in net and g not in (d.vdd, d.gnd) for m in net[g].metal}
        for k in net[n].metal:
            for p in _beside(k, ml, seg.tiles, near, touch):
                if p >= len(P.grp) or lab[p] != BACK[kind] or st[p, 2:4].max() > largest:
                    continue
                got = _across(p, seg, ml, gates, kind)
                if got is None:
                    continue
                tiles, price = _turn(P, p)
                if price > cost or lab[got[0]] != kind or got[0] in tiles:
                    continue
                strip, metal, axis, box = got
                low = p if st[p, 1 - axis] < st[strip, 1 - axis] else strip
                site = Site("gate", metal, low, strip if low == p else p, box, axis, (0.0, 0.0), (False, False), 0.6, 0.0,
                            "the missing half of a driver: strip, gate and supply strip in line, with p and n read the other way")
                x0, y0 = st[tiles, 0].min(), st[tiles, 1].min()
                x1, y1 = (st[tiles, 0] + st[tiles, 2]).max(), (st[tiles, 1] + st[tiles, 3]).max()
                out.append(((int(x0), int(y0), int(x1), int(y1)), tiles, DUAL[lab[tiles]], site,
                            f"{len(tiles)} regions read with p and n exchanged: one is the drain that the driver of this net lacks"))
    return out


def swapped_drains(d, seg, ml, nets, *, cost=6.0, wide=18, longest=70, least=12, crack=5):
    """List of (box, regions, their classes, text) for drivers whose other half misses its drain, because that is read as field.

    One region between two wires: beyond the first, which is as wide as a gate and belongs to the gate that the
    existing half has, lies the supply strip of the missing half. Beyond the second, which is narrower than any
    gate, lies a strip of that kind that is part of the net. ``nets``: ids of the nets with half a driver.
    """
    P, lab, r, out, done = seg.problem, seg.label, seg.runs, [], set()
    if P is None:
        return out
    have, by, net = defaultdict(set), defaultdict(set), {n.id: n for n in d.nets}
    for t in d.transistors:                                  # only channels to a supply: a transmission gate may join the net as well
        for n in {t.source, t.drain}:
            if (d.vdd if t.type == "pmos" else d.gnd) in (t.source, t.drain):
                have[n].add(t.type)
                by[n].add(t.gate)
    of = {int(t): n.id for n in d.nets for t in n.tiles}
    beyond = defaultdict(list)                               # region -> (other region, run) across metal or a crack
    for i in np.flatnonzero((r.a != r.b) & (r.e - r.s <= longest) & (r.length >= least) & (r.metal > 3)
                            | (r.a != r.b) & (r.metal <= 1) & (r.e - r.s <= crack) & (r.length >= least)):
        beyond[int(r.a[i])].append((int(r.b[i]), i))
        beyond[int(r.b[i])].append((int(r.a[i]), i))

    def wire(i):
        c, p = int(r.s[i] + r.e[i]) // 2, int(r.p0[i] + r.p1[i]) // 2
        return int(ml[c, p] if r.axis[i] == 0 else ml[p, c])
    for n in sorted(nets):
        if n in (d.vdd, d.gnd) or n not in net or len(have[n]) != 1:
            continue
        kind, rail = (PD, d.vdd) if have[n] == {"nmos"} else (ND, d.gnd)
        gates = {m for g in by[n] if g in net and g not in (d.vdd, d.gnd) for m in net[g].metal}
        gap = int(np.flatnonzero(SWAP == kind)[0])
        for t in net[n].tiles:
            for p, i in beyond[int(t)] if lab[t] == kind else ():
                if lab[p] != gap or r.metal[i] >= wide or p in done or p >= len(P.grp):
                    continue
                for q, j in beyond[p]:
                    if lab[q] != kind or of.get(q) != rail or r.metal[j] < wide or wire(j) not in gates or r.axis[i] != r.axis[j]:
                        continue
                    groups, price = P.other([int(P.grp[p])], SWAP)
                    tiles = np.concatenate([P.members[h] for h in groups]) if len(groups) else np.zeros(0, int)
                    if price > cost or p not in tiles or len(tiles) > 3:
                        continue
                    done.add(p)
                    x, y, w, h = (int(v) for v in seg.stats[p, :4])
                    out.append(((x, y, x + w, y + h), tiles, SWAP[lab[tiles]],
                                "read as the drain that the driver of this net lacks: the gate and the supply strip on its one side, the net on its other"))
                    break
    return out


def _beside(k, ml, tiles, near, touch):
    """Regions along the edge of a metal shape."""
    ys, xs = np.nonzero(ml == k)
    if not len(ys):
        return []
    q = np.s_[max(ys.min() - near, 0):ys.max() + near + 1, max(xs.min() - near, 0):xs.max() + near + 1]
    on = cv2.dilate((ml[q] == k).astype(np.uint8), np.ones((2 * near + 1, 2 * near + 1), np.uint8)) > 0
    t, n = np.unique(tiles[q][on], return_counts=True)
    return [int(p) for p, c in zip(t, n) if p and c >= touch]


def _turn(P, p, *, rounds=4, reach=90):
    """(regions, cost) of exchanging p and n at a region, with all neighbours that then rather go along."""
    g, price = P.other([int(P.grp[p])], DUAL)
    done = {int(v) for v in g}
    for _ in range(rounds):
        near = np.flatnonzero((np.abs(P.centre - P.centre[P.grp[p]]) < reach).all(1))
        more = None
        for h in near:
            if int(h) in done or h == P.grp[0]:
                continue
            u, c = P.other(sorted(done | {int(h)}), DUAL)
            if c < price - 1e-6:
                price, more = c, {int(v) for v in u}
        if more is None:
            break
        done = more
    return np.concatenate([P.members[h] for h in sorted(done)]), float(price)


def lone_passages(d):
    """Boxes of transistors that alone join two nets without any other transistor, one of which drives gates."""
    ends, gates = Counter(), Counter(t.gate for t in d.transistors)
    for t in d.transistors:
        ends.update({t.source, t.drain})
    rails = {d.vdd, d.gnd}
    return [tuple(int(v) for v in t.bbox) for t in d.transistors
            if t.source != t.drain and not rails & {t.source, t.drain} and ends[t.source] == ends[t.drain] == 1
            and gates[t.source] + gates[t.drain]]


def tied_options(d):
    """List of (metal, is it ground?, place, text) for gate wires that hang on the source of an inverter they drive themselves."""
    ends, out, net = defaultdict(list), [], {n.id: n for n in d.nets}
    for t in d.transistors:
        for n in {t.source, t.drain}:
            ends[n].append(t)
    for t in d.transistors:
        n = t.gate
        if n in (d.vdd, d.gnd) or n not in (t.source, t.drain) or t.source == t.drain or len(ends[n]) != 1 or not net[n].metal:
            continue
        far, rail = t.drain if t.source == n else t.source, d.gnd if t.type == "pmos" else d.vdd
        if any(u.type != t.type and u.gate == n and {u.source, u.drain} == {far, rail} for u in ends[far]):
            at = min(net[n].metal, key=lambda m: min((abs(c.x - t.bbox[0]) + abs(c.y - t.bbox[1]) for c in d.contacts if c.metal == m), default=1 << 20))
            out.append((int(at), t.type == "nmos", ((t.bbox[0] + t.bbox[2]) // 2, (t.bbox[1] + t.bbox[3]) // 2),
                        "tied for good: the only contact of this gate wire is the source of an inverter that it drives itself, which has to be a supply"))
    return out


def other_channels(d, sites):
    """List of (metal, region, place, text): contacts missing at one half of a transmission gate.

    Both halves join the same two nets, and their gates are each other's inverse. At all 328 ends in the UM66T
    where both halves have a contact they agree. Where one half ends in a strip without any contact, and the wire
    that the other half leads to passes right over this strip, it has its contact there. More transistors of the
    same type may share the strip if the wire has no way to that supply of its own: the inverter that feeds a
    flip-flop back has its drain there. Otherwise it could be the inner node of a stack, which needs no contact.
    """
    ends, net, inverse, out = defaultdict(list), {n.id: n for n in d.nets}, set(), []
    for t in d.transistors:
        for n in {t.source, t.drain}:
            ends[n].append(t)
    for n, v in ends.items():
        up, down = ({t.gate for t in v if t.type == k and r in (t.source, t.drain)} for k, r in (("pmos", d.vdd), ("nmos", d.gnd)))
        if n not in (d.vdd, d.gnd):
            inverse |= {frozenset((n, g)) for g in up & down}
    over = defaultdict(list)
    for s in sites:
        if s.kind in ("cross", "cover", "end"):
            for t in {s.a, s.b}:
                over[t].append(s)
    for n, v in ends.items():
        if net[n].metal or n in (d.vdd, d.gnd) or len({t.type for t in v}) != 1:
            continue
        to = set()
        for t in v:
            far = t.drain if t.source == n else t.source
            if far not in (n, d.vdd, d.gnd):
                to |= {u.drain if u.source == far else u.source for u in ends[far]
                       if u.type != t.type and u.source != u.drain and frozenset((u.gate, t.gate)) in inverse}
        if len(to) != 1 or not (metal := set(net[wire := to.pop()].metal)):
            continue
        rail = d.vdd if v[0].type == "pmos" else d.gnd
        if len(v) > 1 and any(t.type == v[0].type and rail in (t.source, t.drain) for t in ends[wire]):
            continue
        for k, s in sorted(((k, s) for k in net[n].tiles for s in over[k] if s.metal in metal), key=lambda i: -i[1].conf)[:1]:
            out.append((int(s.metal), int(k), ((s.box[0] + s.box[2]) // 2, (s.box[1] + s.box[3]) // 2),
                        "the other half of this transmission gate leads to the wire that passes over this strip, and the strip has no other way out"))
    return out


def pass_below(raw, boxes, *, conf=0.8):
    """Read the gates at these places as crossings."""
    n = 0
    for s in raw.sites:
        if s.kind == "gate" and s.conf < 0.99 and any(s.box[0] < b[2] and b[0] < s.box[2] and s.box[1] < b[3] and b[1] < s.box[3] for b in boxes):
            s.kind, s.conf, s.why = "cross", conf, "as a transistor it would be the only one on both its nets: the strip passes below"
            n += 1
    return n


def add_gates(raw, sites):
    """Put gates in that the extraction does not look for, because the channel is too long; not where it found one already."""
    for q in sites:
        b = q.box
        if not any(s.kind == "gate" and s.metal == q.metal and s.box[0] < b[2] and b[0] < s.box[2] and s.box[1] < b[3] and b[1] < s.box[3] for s in raw.sites):
            raw.sites = [s for s in raw.sites if not (s.metal == q.metal and s.kind != "gate" and {s.a, s.b} == {q.a, q.b})] + [q]

"""Transistors with an end that leads nowhere, and the contact that was missed there.

A drain or source without any contact serves no purpose, so one was overlooked. Often the wire only
ends at a corner of the strip and does not cross it, so that nobody asked for a contact at this place.
A ring on a wire that is too weak to count by itself decides here: measured on the UM66T, a second
wire with such a ring lies at 1 of 200 ends whose contact is known.
"""
from collections import Counter

import cv2
import numpy as np

from ..segmentation.classes import ND, PD
from ..segmentation.contacts import arcs_at, wire_tips


def loose_ends(rim, metal, ml, tiles, lab, stats, gates, node, linked, *, barred=(), least=10, clear=0.75, reach=24, share=0.3):
    """[(metal, region, (x, y), strength)] for the ends that a ring on exactly one wire explains.

    ``rim``: strength of a closed ring round each pixel, half size. ``node(region)`` names the strip that a
    region is a part of. ``linked``: strips with a contact. ``barred``: metal that is no wire.
    """
    ends, over, parts = Counter(), {}, {}
    for m, a, b in {(g.metal, *sorted((node(g.a), node(g.b)))) for g in gates}:
        for q in {a, b}:
            ends[q] += 1
            over.setdefault(q, set()).add(m)
    alone = {q for q, n in ends.items() if n == 1 and q not in linked}
    for t in np.flatnonzero(np.isin(lab, (PD, ND))):
        if t and stats[t, 4] and (q := node(int(t))) in alone:
            parts.setdefault(q, []).append(int(t))
    out = []
    for q, own in parts.items():
        best = {}
        for t in own:
            for m, v in _rings(rim, ml, stats[t], reach, over[q] | set(barred), least * clear).items():
                for z, x, y in v:
                    if z > best.get(m, (0,))[0] and (at := _within(x, y, own, metal, tiles, lab, reach, share)):
                        best[m] = (z, x, y, at)
        rank = sorted(best.items(), key=lambda i: -i[1][0])
        if rank and rank[0][1][0] >= least and (len(rank) == 1 or rank[1][1][0] <= clear * rank[0][1][0]):
            m, (z, x, y, t) = rank[0]
            out.append((m, t, (x, y), z))
    return out


def slotted(crossings, marks, metal, node, alone, *, least=10.0, clear=0.4):
    """[(metal, region, (x, y), strength)] for the same ends where a contact is long: a slot along the wire.

    A slot shows no ring, but its two ends are lines across the wire. ``alone`` are the strips without a
    contact that end one channel only. Where a wire just passes they show nothing: 3 at most, against 13 and more.
    """
    best = {}
    for s in crossings:
        q = node(s.a)
        if q in alone and (v := arcs_at(marks, metal, s.box, s.axis)):
            m = best.setdefault(q, {})
            if v > m.get(s.metal, (0,))[0]:
                m[s.metal] = (v, s)
    out = []
    for wires in best.values():
        rank = sorted(wires.values(), key=lambda i: -i[0])
        v, s = rank[0]
        if v >= least and (len(rank) == 1 or rank[1][0] <= clear * v):
            out.append((s.metal, s.a, ((s.box[0] + s.box[2]) // 2, (s.box[1] + s.box[3]) // 2), v))
    return out


def ends_alone(gates, node, linked):
    """Strips without a contact that end one channel only."""
    ends = Counter()
    for m, a, b in {(g.metal, *sorted((node(g.a), node(g.b)))) for g in gates}:
        for q in {a, b}:
            ends[q] += 1
    return {q for q, n in ends.items() if n == 1 and q not in linked}


def _rings(rim, ml, box, reach, but, least, tries=4):
    """{metal: [(strength, x, y)]}: the strongest rings on every wire near a region, best first."""
    x0, y0, w, h = (int(v) for v in box[:4])
    j0, i0 = max(y0 - reach, 0) // 2, max(x0 - reach, 0) // 2
    m = ml[2 * j0:y0 + h + reach:2, 2 * i0:x0 + w + reach:2]
    v = rim[j0:j0 + m.shape[0], i0:i0 + m.shape[1]].astype(int)
    m, out = m[:v.shape[0], :v.shape[1]], {}
    for k in np.unique(m[v >= least]):
        if not k or int(k) in but:
            continue
        u = np.where(m == k, v, 0)
        for _ in range(tries):
            j, i = np.unravel_index(int(u.argmax()), u.shape)
            if u[j, i] < least:
                break
            out.setdefault(int(k), []).append((int(u[j, i]), 2 * int(i + i0), 2 * int(j + j0)))
            u[max(j - 6, 0):j + 7, max(i - 6, 0):i + 7] = 0
    return out


def _within(x, y, own, metal, tiles, lab, reach, share, least=20):
    """The region of ``own`` that lies most round a point, or None if another strip is there or field prevails."""
    j, i = max(y - reach, 0), max(x - reach, 0)
    q = np.s_[j:y + reach + 1, i:x + reach + 1]
    yy, xx = np.ogrid[:tiles[q].shape[0], :tiles[q].shape[1]]
    near = tiles[q][((yy + j - y) ** 2 + (xx + i - x) ** 2 <= reach ** 2) & (metal[q] == 0)]
    k, n = np.unique(near[near > 0], return_counts=True)
    k, n = k[n >= least], n[n >= least]
    mine, strip = np.isin(k, own), np.isin(lab[k], (PD, ND))
    if not mine.any() or (strip & ~mine).any() or n[mine].sum() < share * n.sum():
        return None
    return int(k[mine][n[mine].argmax()])


def marked_ends(metal, marks, ml, tiles, lab, linked, *, body=14, strength=8.0, share=0.9, around=20, near=30, least=60):
    """[(metal, region, (x, y), strength)] for wires that end inside one diffusion with a mark at their end.

    That is a contact: on the UM66T 839 of 842 such ends have one by other evidence (docs/BENCHMARKS.md). ``linked``
    holds the places of the contacts known already, {metal: [(x, y)]}; ends near one of them are left out.
    """
    out = []
    for ax, s, a, b, v in wire_tips(metal, body=body):
        x, y = ((a + b) // 2, v - s * 8) if ax == 0 else (v - s * 8, (a + b) // 2)
        m = int(ml[y, x])
        if not m or any(abs(u - x) < near and abs(w - y) < near for u, w in linked.get(m, ())):
            continue
        z = float(marks[max(y - 6, 0):y + 7, max(x - 3, 0):x + 4].max())
        t = tiles[max(y - around, 0):y + around + 1, max(x - around, 0):x + around + 1]
        t = t[t > 0]
        if z < strength or len(t) < least:
            continue
        n = np.bincount(lab[t], minlength=4)
        k = int(n.argmax())
        if k in (PD, ND) and n[k] >= share * n.sum():
            out.append((m, int(np.bincount(t[lab[t] == k]).argmax()), (int(x), int(y)), z))
    return out


def elbow_ends(metal, marks, ml, tiles, lab, linked, *, free=(6, 30), high=(6, 24), strength=20.0, reach=14, share=0.9, near=18):
    """The same for wires that end in a short stub beside their last leg: [(metal, region, (x, y), strength)].

    The stub is too short for ``marked_ends``. It counts if one diffusion lies before it and the clean photo shows
    a clear mark in it, the edge of a contact window. On the UM66T 488 of 499 stubs before diffusion have a contact
    by other evidence, and 374 of the 380 with such a mark.
    """
    out, (H, W) = [], metal.shape
    views = [(lambda a: a, lambda x, y: (x, y)), (lambda a: a[:, ::-1], lambda x, y: (W - 1 - x, y)),
             (lambda a: a.T, lambda x, y: (y, x)), (lambda a: a.T[:, ::-1], lambda x, y: (y, H - 1 - x))]
    solid = (metal > 0).astype(np.uint8)
    for view, back in views:
        M, T, K, L = (np.ascontiguousarray(view(q)) for q in (solid, tiles, marks, ml))
        edge = M.copy()
        edge[:, :-1] &= 1 - M[:, 1:]
        st = cv2.connectedComponentsWithStats(cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)[2][1:]
        st = st[(st[:, 3] >= high[0]) & (st[:, 3] <= high[1]) & (st[:, 2] <= 9) & (st[:, 1] >= 3) & (st[:, 1] + st[:, 3] + 2 < len(M)) & (st[:, 0] + st[:, 2] > 40)]
        for x, y, w, h, _ in st.tolist():
            x1, c = x + w - 1, y + h // 2
            sides = [np.flatnonzero(M[r, x1 - 40:x1 + 1][::-1]) for r in (y - 3, y + h + 2)]
            stub = min(int(q[0]) if len(q) else 41 for q in sides)
            if not free[0] <= stub <= free[1] or not M[c, x1 - stub - 6:x1 - 2].all():
                continue
            front = T[y + 1:y + h - 1, x1 + 1:x1 + reach + 1]
            front = front[front > 0]
            if not len(front):
                continue
            t = int(np.bincount(front).argmax())
            inside = K[y + 2:y + h - 2, x1 - 20:x1 - 4]
            z = float(np.median(inside.max(1))) if inside.size else 0.0
            m, at = int(L[c, x1 - 4]), back(int(x1 - 8), int(c))
            if lab[t] not in (PD, ND) or (front == t).mean() < share or z < strength or not m:
                continue
            if not any(abs(u - at[0]) < near and abs(v - at[1]) < near for u, v in linked.get(m, ())):
                out.append((m, t, at, z))
    return out


def with_own_contact(gates, links, *, longest=60):
    """Gates in whose channel their own wire has its contact: the wire ends on the strip there, and nothing is switched.

    A wide transistor is left alone, whose metal may well cover a channel and a contact.
    """
    at = {}
    for q in links:
        for (kind, m), (other, t) in ((q.a, q.b), (q.b, q.a)):
            if kind == "m" and other == "d" and q.site is not None and q.ev is not None and q.ev.source in ("image", "rule"):
                x0, y0, x1, y1 = q.site.box if hasattr(q.site, "box") else (*q.site[:2], *q.site[-2:])
                at.setdefault((m, t), []).append(((x0 + x1) / 2, (y0 + y1) / 2))
    out = []
    for s in gates:
        x0, y0, x1, y1 = s.box
        if max(x1 - x0, y1 - y0) <= longest and any(x0 <= x <= x1 and y0 <= y <= y1 for t in {s.a, s.b} for x, y in at.get((s.metal, t), ())):
            out.append(s)
    return out

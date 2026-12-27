"""Recognise larger structures by their behaviour or regularity, never by position or name.

Counters, shift registers and LFSRs follow from what each flip-flop loads. ROM-like
arrays follow from transistors sitting on a regular lattice with some places empty.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..ir.model import Block, Design, Evidence
from .logic import Logic

TYPES = ("toggle_ff", "ripple_counter", "shift_register", "lfsr", "transistor_array")


def _join(boxes):
    b = np.array(boxes)
    return (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max()))


def _xor_of(lg, on1, on0, stop):
    """Flip-flop outputs whose XOR/XNOR is this load function, or None. Second value: inverted.

    Looks through any combinational logic in between.
    """
    a, b = lg.cone(on1, stop), lg.cone(on0, stop)
    if not a or not b or a[0] != b[0] or not 2 <= len(a[0]) <= 8:
        return None
    v, f, g = a[0], a[1], b[1]
    par = sum(1 << i for i in range(1 << len(v)) if bin(i).count("1") % 2)
    full = (1 << (1 << len(v))) - 1
    if f == par and g == full ^ par:
        return v, False
    if f == full ^ par and g == par:
        return v, True
    return None


def find_chains(d: Design, lg: Logic):
    rep = lg.alias.find
    blk = {b.members["q"]: b for b in d.blocks if b.type == "dff"}
    q_of = {}
    for q in lg.flops:
        q_of.setdefault(rep(q.slave.net)[0], q)
    toggles, prev = [], {}
    for q in lg.flops:
        me, inv = rep(q.slave.net)
        on1 = q.master.on1
        # slave = master ^ inverted; toggle: the next value is always the complement of this one
        load1_when = {frozenset(c) for c in on1}
        want = 1 ^ inv if q.inverted else inv                           # literal of "slave == ..." loading master 1
        if load1_when == {frozenset([(me, want)])} and q.master.on0 == {frozenset([(me, 1 - want)])}:
            toggles.append(q)
            continue
        for c in on1:
            for v, _ in c:
                if v in q_of and q_of[v] is not q and rep(q_of[v].slave.clock)[0] == rep(q.slave.clock)[0]:
                    prev.setdefault(id(q), []).append(q_of[v])
    out = []

    def add(kind, name, qs, params, note):
        bl = [blk[q.slave.net] for q in qs if q.slave.net in blk]
        if bl:
            out.append(Block(0, kind, name, dict(bits=[q.slave.net for q in qs], clock=qs[0].slave.clock,
                                                 transistors=sorted({t for b in bl for t in b.members["transistors"]})),
                             params, _join([b.bbox for b in bl]), Evidence("inferred", min(b.ev.conf for b in bl), note)))
    # ripple counters: each toggle clocks the next
    tq = {rep(q.slave.net)[0]: q for q in toggles}
    nxt = {}
    for q in toggles:
        c = rep(q.slave.clock)[0]
        if c in tq and tq[c] is not q:
            nxt[id(tq[c])] = q
    heads = [q for q in toggles if rep(q.slave.clock)[0] not in tq]
    for h in heads:
        ch, seen = [h], {id(h)}
        while id(ch[-1]) in nxt and id(nxt[id(ch[-1])]) not in seen:
            ch.append(nxt[id(ch[-1])])
            seen.add(id(ch[-1]))
        if len(ch) > 1:
            add("ripple_counter", f"counter{len(ch)}_n{h.slave.net}", ch, dict(bits=len(ch), divides_by=2 ** len(ch)),
                "each stage toggles and clocks the next")
        else:
            add("toggle_ff", f"toggle_n{h.slave.net}", ch, dict(divides_by=2), "loads its own complement")
    # shift registers and LFSRs
    single = {i: v[0] for i, v in prev.items() if len(v) == 1}
    byid = {id(q): q for q in lg.flops}
    follow = defaultdict(list)
    for i, p in single.items():
        follow[id(p)].append(i)
    starts = [id(q) for q in lg.flops if id(q) not in single and id(q) in follow]
    for s in starts:
        ch, seen = [s], {s}
        while follow.get(ch[-1]):
            n = follow[ch[-1]][0]
            if n in seen:
                break
            ch.append(n)
            seen.add(n)
        if len(ch) < 2:
            continue
        qs = [byid[i] for i in ch]
        x = _xor_of(lg, qs[0].master.on1, qs[0].master.on0, set(q_of))
        reps = [rep(q.slave.net)[0] for q in qs]
        if x and all(v in reps for v in x[0]):
            add("lfsr", f"lfsr{len(qs)}_n{qs[0].slave.net}", qs,
                dict(bits=len(qs), taps=sorted(reps.index(v) for v in x[0]), xnor=x[1]), "shift chain fed by an XOR of its own bits")
        else:
            add("shift_register", f"shift{len(qs)}_n{qs[0].slave.net}", qs, dict(bits=len(qs)), "each stage loads the one before")
    return out


def _lines(v, tol):
    """Cluster coordinates into lines: (centres, member index lists)."""
    o = np.argsort(v)
    cut = np.flatnonzero(np.diff(v[o]) > tol) + 1
    return [(float(v[g].mean()), g) for g in np.split(o, cut)]


def find_arrays(d: Design, *, min_devices=60, tol=7, min_line=4):
    """Regular lattices of equal transistors with vacant places: ROMs, decoders."""
    out = []
    for typ in ("pmos", "nmos"):
        T = [t for t in d.transistors if t.type == typ and t.w < 120]
        if len(T) < min_devices:
            continue
        c = np.array([((t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2) for t in T])
        parent = list(range(len(T)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for ax in (0, 1):                                    # aligned neighbours belong together
            o = np.lexsort((c[:, 1 - ax], np.round(c[:, ax] / tol)))
            for i, j in zip(o[:-1], o[1:]):
                if abs(c[i, ax] - c[j, ax]) < tol and abs(c[i, 1 - ax] - c[j, 1 - ax]) < 230:
                    parent[find(i)] = find(j)
        for root, n in Counter(find(i) for i in range(len(T))).items():
            if n < min_devices:
                continue
            m = np.array([i for i in range(len(T)) if find(i) == root])
            for _ in range(12):                              # keep only well-filled lines
                xs = [(x, g) for x, g in _lines(c[m, 0], tol) if len(g) >= min_line]
                ys = [(y, g) for y, g in _lines(c[m, 1], tol) if len(g) >= min_line]
                keep = np.zeros(len(m), bool)
                kx, ky = np.zeros(len(m), bool), np.zeros(len(m), bool)
                for _, g in xs:
                    kx[g] = True
                for _, g in ys:
                    ky[g] = True
                keep = kx & ky
                if keep.all() or not keep.any():
                    break
                m = m[keep]
            if not keep.all() or len(m) < min_devices or len(xs) < 4 or len(ys) < 4:
                continue                                     # no lattice, or it still loses lines
            bits = np.full((len(ys), len(xs)), -1, int)
            ix, iy = np.zeros(len(m), int), np.zeros(len(m), int)
            for k, (_, g) in enumerate(xs):
                ix[g] = k
            for k, (_, g) in enumerate(ys):
                iy[g] = k
            for q, x, y in zip(m, ix, iy):
                bits[y, x] = T[q].id
            fill = len(m) / bits.size
            if not 0.15 < fill < 0.95:
                continue
            ts = [T[i] for i in m]
            out.append(Block(0, "transistor_array", f"array_{typ}_{len(ys)}x{len(xs)}",
                             dict(transistors=[t.id for t in ts]),
                             dict(rows=[round(y) for y, _ in ys], cols=[round(x) for x, _ in xs],
                                  present=["".join("1" if b >= 0 else "0" for b in r) for r in bits], fill=round(fill, 3)),
                             _join([t.bbox for t in ts]),
                             Evidence("inferred", float(np.mean([t.ev.conf for t in ts])), "regular lattice of equal transistors")))
    return out


def find_blocks(d: Design, lg: Logic):
    d.blocks = [b for b in d.blocks if b.type not in TYPES]
    for b in find_chains(d, lg) + find_arrays(d):
        b.id = len(d.blocks)
        d.blocks.append(b)
    return d.blocks

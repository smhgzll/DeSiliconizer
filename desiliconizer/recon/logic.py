"""From switch-level drive conditions to gates, latches and flip-flops.

Nothing here matches a cell library.  A net's meaning follows from what drives it:

* always exactly one rail      -> combinational gate
* its own value keeps it alive -> static latch
* sometimes no rail            -> tri-state node, or dynamic storage if gates listen to it
* two latches on opposite clock phases, one feeding the other -> flip-flop

Where two chains pull at one net, the one that passes its level well decides: a 1 through
p-channels, a 0 through n-channels. That is how a reset overrides a latch that has only one
of its two pass transistors switched off. Such nets are listed as contention.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product

from ..ir.model import Block, Design, Evidence, Gate, Issue
from .gates import classify, sop
from .switch import (Alias, Drive, _absorb, analyse, bridges_rails, by_strength, complementary, components, find_strong, isop, kind, literal_drive, pass_inputs,
                     truth, well_driven)


@dataclass
class Latch:
    net: int
    clock: int                 # representative net
    level: int                 # transparent while clock == level
    on1: frozenset             # data condition for loading 1, clock removed
    on0: frozenset
    async1: frozenset = frozenset()
    async0: frozenset = frozenset()
    static: bool = True        # False: keeps its value as charge only
    transistors: tuple = ()
    state: object = None       # exact next value as a State, if it has more to say than the fields above

    @property
    def data_inputs(self):
        return sorted({v for c in self.on1 | self.on0 for v, _ in c})


@dataclass
class FlipFlop:
    slave: Latch
    master: Latch
    inverted: bool             # slave takes the complement of the master
    edge: str = "posedge"
    aset: frozenset = frozenset()      # sets the slave whatever the clock does
    areset: frozenset = frozenset()


@dataclass
class Logic:
    """Everything later stages need: per net its drive, plus storage elements."""
    alias: Alias
    drives: dict = field(default_factory=dict)        # net -> Drive
    kinds: dict = field(default_factory=dict)         # net -> kind
    latches: dict = field(default_factory=dict)       # net -> Latch
    flops: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)           # net -> Drive in terms of the nets really wired to the gates
    inputs: set = field(default_factory=set)          # nets whose value comes from outside the extracted circuit

    def cone(self, cubes, stop, max_vars=8):
        """Function of ``cubes`` in terms of ``stop`` nets and undriven nets: (order, truth table) or None."""
        leaves, inner, todo = [], [], [v for c in cubes for v, _ in c]
        while todo:
            v = todo.pop()
            if v in leaves or v in inner:
                continue
            if v in stop or self.kinds.get(v) != "static" or v in self.drives[v].inputs:
                leaves.append(v)
            else:
                inner.append(v)
                todo += self.drives[v].inputs
            if len(leaves) > max_vars or len(inner) > 60:
                return None
        leaves.sort()
        size = 1 << len(leaves)
        val = {v: truth([frozenset([(v, 1)])], leaves) for v in leaves}
        full = (1 << size) - 1

        def table(cs):
            out = 0
            for c in cs:
                p = full
                for v, w in c:
                    x = value(v)
                    p &= x if w else full ^ x
                out |= p
            return out

        def value(v, busy=frozenset()):
            if v not in val:
                if v in busy:
                    raise RecursionError
                val[v] = table(self.drives[v].on1)
            return val[v]
        try:
            return leaves, table(cubes)
        except RecursionError:                         # a combinational loop
            return None


MAX_FIGHTS = 0.25              # share of the cases in which a well driven net may be pulled the other way


def given_of(lg):
    return {n: Drive(n, frozenset(), frozenset(), ()) for n in lg.inputs}


def _latch(n, dr, alias):
    """Explain a net with memory as a latch, or None."""
    r, inv = alias.find(n)
    me = {1: (r, 1 ^ inv), 0: (r, inv)}                # literals meaning n==1 and n==0
    if any(me[0] in c for c in dr.on1) or any(me[1] in c for c in dr.on0):
        return None                                    # it would flip itself
    hold = any(me[1] in c for c in dr.on1) or any(me[0] in c for c in dr.on0)
    l1 = [c for c in dr.on1 if me[1] not in c]
    l0 = [c for c in dr.on0 if me[0] not in c]
    if not l1 or not l0:
        return None
    votes = Counter(q for c in l1 + l0 for q in c)
    best = None
    for (v, w), _ in votes.most_common():
        c1, c0 = [c for c in l1 if (v, w) in c], [c for c in l0 if (v, w) in c]
        a1, a0 = [c for c in l1 if (v, w) not in c], [c for c in l0 if (v, w) not in c]
        if not c1 or not c0 or any((v, 1 - w) in c for c in a1 + a0):
            continue
        key = (len(a1) + len(a0), -(len(c1) + len(c0)))
        if best is None or key < best[0]:
            strip = lambda cs: frozenset(c - {(v, w)} for c in cs)            # noqa: E731
            best = key, Latch(n, v, w, strip(c1), strip(c0), frozenset(a1), frozenset(a0), hold, dr.transistors)
    if best is None:
        return None
    q = best[1]
    if frozenset() in q.on1 or frozenset() in q.on0:                          # no data left: a set/reset pulse
        return None
    return q


def _state_latch(n, st, alias, transistors):
    """Explain a net as a latch by what it does, whatever the circuit looks like, or None.

    On one phase of the clock the next value must not depend on the present one: that is the
    data. On the other phase the net keeps its value, unless some input sets or resets it.
    """
    me, inv = alias.find(n)
    if me not in st.order or st.on1 | st.on0 != (1 << (1 << len(st.order))) - 1:
        return None
    k, best = len(st.order), None
    at = {v: k - 1 - i for i, v in enumerate(st.order)}

    def nxt(env, q):
        return st.on1 >> (sum(b << at[v] for v, b in env.items()) | (q ^ inv) << at[me]) & 1
    for clock in st.order:
        rest = [v for v in st.order if v not in (me, clock)]
        rows = [dict(zip(rest, b)) for b in product((0, 1), repeat=len(rest))]
        for level in (1, 0):
            load = [(nxt({**a, clock: level}, 0), nxt({**a, clock: level}, 1)) for a in rows]
            keep = [(nxt({**a, clock: 1 - level}, 0), nxt({**a, clock: 1 - level}, 1)) for a in rows]
            if clock == me or any(x != y for x, y in load) or (1, 0) in keep or (0, 1) not in keep:
                continue
            force = [v for v in rest if any(keep[i] != keep[j] for i, a in enumerate(rows) for j, b in enumerate(rows)
                                            if a[v] < b[v] and all(a[u] == b[u] for u in rest if u != v))]
            data = [v for v in rest if v not in force]
            seen = defaultdict(set)                      # data -> value loaded, while nothing forces the net
            for a, (x, _), q in zip(rows, load, keep):
                if q == (0, 1):
                    seen[tuple(a[v] for v in data)].add(x)
            if any(len(v) > 1 for v in seen.values()) or len({min(v) for v in seen.values()}) < 2:
                continue

            def cubes(order, chosen):
                t = sum(1 << sum(b << (len(order) - 1 - i) for i, b in enumerate(q)) for q in set(chosen))
                return frozenset(isop(t, t, order)[0])
            forced = lambda what: cubes(force, [tuple(a[v] for v in force) for a, q in zip(rows, keep) if q == what])      # noqa: E731
            q = Latch(n, clock, level, cubes(data, [a for a, v in seen.items() if v == {1}]), cubes(data, [a for a, v in seen.items() if v == {0}]),
                      forced((1, 1)), forced((0, 0)), True, transistors, st)
            if best is None or len(force) < best[0]:
                best = len(force), q
    return best and best[1]


def recognise(d: Design) -> Logic:
    """Fill d.gates and the storage blocks; list everything that could not be explained."""
    tr = {t.id: t for t in d.transistors}
    loads = Counter(t.gate for t in d.transistors)
    comps, lg = components(d), Logic(Alias())
    strong = {}
    for _ in range(12):                                # every inverter found sharpens the next round
        new = sum(find_strong(c, d, lg.alias, strong) for c in comps)
        for n, dr in strong.items():
            v = dr.inputs
            if len(v) == 1 and v[0] != lg.alias.find(n)[0]:
                new += lg.alias.tie(n, v[0], next(iter(next(iter(dr.on1))))[1] == 0)
        if not new:
            break
        # Literals changed: restate what is already known in terms of the new representatives.
        for n, dr in strong.items():
            re = lambda cs: _absorb(q for q in (frozenset(lg.alias.literal(*x) for x in c) for c in cs)   # noqa: E731
                                    if not any((v, 1 - w) in q for v, w in q))
            strong[n] = Drive(n, re(dr.on1), re(dr.on0), dr.transistors, contention=dr.contention, load=dr.load)
    for c in comps:
        given = {n: Drive(n, frozenset(), frozenset(), ()) for n in pass_inputs(c, d, loads) if n not in strong}
        lg.inputs |= set(given)
        analyse(c, d, lg.alias, {**strong, **given})
    for i in ("contention", "drive_conflict", "unresolved_logic", "undriven_net", "half_driven_net", "external_input"):
        d.issues = [q for q in d.issues if q.kind != i]
    d.gates.clear()
    d.blocks = [b for b in d.blocks if b.type not in ("latch", "dff")]
    tally = Counter()
    pads = {n.id for n in d.nets if set(n.metal) & set(d.meta.get("pads", ()))} - {d.vdd, d.gnd}

    def box(ts):
        b = [tr[i].bbox for i in ts]
        return (min(q[0] for q in b), min(q[1] for q in b), max(q[2] for q in b), max(q[3] for q in b))

    def sure(ts):
        return min(tr[i].ev.conf for i in ts)
    for c in comps:
        near, good = {n: strong[n] for n in c.nets if n in strong}, None
        for n, dr in c.drives.items():
            if n in lg.inputs:
                lg.kinds[n], lg.drives[n] = "input", dr
                tally["input"] += 1
                d.issues.append(Issue("external_input", f"net n{n} enters through a transmission gate and nothing drives it: "
                                      "an input, or a broken wire", refs=[n]))
                continue
            k = kind(dr, near, lg.alias)
            if n in pads and loads[n] and k in ("pullup", "pulldown") and frozenset() in dr.on0 | dr.on1:
                lg.kinds[n], lg.drives[n] = "input", dr
                lg.inputs.add(n)
                tally["input"] += 1
                d.issues.append(Issue("external_input", f"net n{n} comes from a bond pad; on the chip only a transistor that is always on holds it {'high' if k == 'pullup' else 'low'}",
                                      refs=[n]))
                continue
            r = lg.alias.find(n)[0]
            own = any(v == r for v in dr.inputs)
            st = None
            if k == "conflict":
                good = good or well_driven(c, d, lg.alias, {**strong, **given_of(lg)})
                st = by_strength(dr, good[n], strong, lg.alias)
                if st and st.fights <= MAX_FIGHTS:       # more than that is no reset but a wrong connection
                    dr = Drive(n, st.cubes(st.on1), st.cubes(st.on0), dr.transistors, contention=st.fights > 0)
                    k = "static" if st.on1 | st.on0 == (1 << (1 << len(st.order))) - 1 else "tristate"
                    own = r in dr.inputs
                else:
                    st = None
            if k == "conflict" and not loads[n] and not bridges_rails(c, d, lg.alias, strong, n, {m for m in c.nets if loads[m]}):
                continue
            q = _latch(n, dr, lg.alias) if k in ("static", "tristate") and (own or loads[n]) else None
            if q is None and st and k == "static" and own:
                q = _state_latch(n, st, lg.alias, dr.transistors)
            if q and (k == "tristate" or own):
                k = "latch" if q.static else "dynamic_latch"
                lg.latches[n] = q
            lg.drives[n], lg.kinds[n] = dr, k
            if k in ("static", "tristate", "latch", "dynamic_latch"):
                if st:                                 # its own value may be written as that of another net
                    turn = lg.alias.find(n)[1]
                    say = lambda cs: frozenset(frozenset((n, w ^ turn) if v == r else (v, w) for v, w in q_) for q_ in cs)     # noqa: E731
                    lg.raw[n] = Drive(n, say(dr.on1), say(dr.on0), dr.transistors, contention=dr.contention)
                else:
                    lg.raw[n] = literal_drive(dr, tr, d, {**strong, **{i: 0 for i in lg.inputs}})
            wrong = _no_gate(n, lg.raw[n], tr) if k in ("static", "tristate") else ""
            if wrong:
                k = lg.kinds[n] = "unresolved"
                del lg.raw[n]
            if not loads[n] and n not in strong and k not in ("conflict", "latch"):
                if len(c.nets) > 1:
                    continue                           # internal stack node, no gate listens
            tally[k] += 1
            ts = dr.transistors
            if dr.contention:
                d.issues.append(Issue("contention", f"net n{n} has a complete driver, but another chain also reaches it", refs=[n]))
            if k in ("static", "tristate"):
                w = lg.raw[n]
                fn = sop(w.on0, neg=True) if k == "static" else f"{sop(w.on1)} ? 1 : {sop(w.on0)} ? 0 : hold"
                d.gates.append(Gate(len(d.gates), classify(w, k), n, w.inputs, fn, list(ts), box(ts),
                                    Evidence("rule", sure(ts), "exact switch-level function" + (
                                        "" if dr.load is None else f"; transistor {dr.load} always conducts, but it is so long that every other chain wins"))))
            elif k == "conflict":
                d.issues.append(Issue("drive_conflict", f"net n{n} can be tied to both rails at once", refs=[n]))
            elif k == "unresolved":
                d.issues.append(Issue("unresolved_logic", f"net n{n}: {wrong or 'too many inputs or paths for exact analysis'}", refs=[n]))
            elif k == "floating":
                d.issues.append(Issue("undriven_net", f"net n{n} drives {loads[n]} gate(s) but has no path to a rail", refs=[n]))
            elif k in ("pullup", "pulldown"):
                d.issues.append(Issue("half_driven_net", f"net n{n} has only a {k}", refs=[n]))
    _pair(d, lg, box, sure)
    driven = {t.source for t in d.transistors} | {t.drain for t in d.transistors}
    for n in loads:
        if n not in driven and n in pads:
            d.issues.append(Issue("external_input", f"net n{n} comes from a bond pad and nothing on the chip drives it: an input of the chip", refs=[n]))
            lg.kinds[n] = "input"
            tally["input"] += 1
        elif n not in driven and n not in (d.vdd, d.gnd):
            d.issues.append(Issue("undriven_net", f"net n{n} drives {loads[n]} gate(s) but no channel or contact feeds it", refs=[n]))
            lg.kinds[n] = "no driver"
            tally["no driver"] += 1
    d.meta["net_kinds"] = dict(tally)
    d.meta["weak_loads"] = sorted(q.load for q in strong.values() if q.load is not None)
    return lg


def _no_gate(n, dr, tr):
    """Why this driver, though it reaches both rails, cannot be a gate that somebody drew; empty if it can be one."""
    if n in dr.inputs:
        return "its value depends on itself and it is no latch; one of the connections here must be wrong"
    if dr.load is None and len({tr[i].type for i in dr.transistors}) < 2:
        return "transistors of one type alone lead to both rails; one of the connections here must be wrong"
    between = {}
    for t in (tr[i] for i in dr.transistors):
        between.setdefault((t.gate, frozenset((t.source, t.drain))), set()).add(t.type)
    if any(len(types) > 1 and len(ends) > 1 for (_, ends), types in between.items()):
        return "one wire switches an n and a p transistor between the same two nets, so one of them always conducts; one of the connections here must be wrong"
    return ""


def _forced(s, m, alias):
    """When is the slave ``s`` of master ``m`` set or reset whatever the clock does? (set, reset) cubes, or None if unclear."""
    force = sorted({v for q in (s, m) for c in q.async1 | q.async0 for v, _ in c})
    if not force:
        return frozenset(), frozenset()
    (rs, is_), (rm, im) = alias.find(s.net), alias.find(m.net)

    def inputs(q):
        return set(q.state.order) if q.state else {v for c in q.on1 | q.on0 | q.async1 | q.async0 for v, _ in c} | {q.clock}
    rest = sorted((inputs(s) | inputs(m)) - {rs, rm, *force})
    if len(rest) > 7 or len(force) > 4 or rs in force or rm in force:
        return None
    holds = lambda cs, e: any(all(e[v] == w for v, w in c) for c in cs)          # noqa: E731

    def step(q, e, now):
        if q.state:
            i = sum(e[v] << (len(q.state.order) - 1 - k) for k, v in enumerate(q.state.order))
            return q.state.on1 >> i & 1
        for cs, val in ((q.async1, 1), (q.async0, 0), *(((q.on1, 1), (q.on0, 0)) if e[q.clock] == q.level else ())):
            if holds(cs, e):
                return val
        return now
    out = {0: 0, 1: 0}
    for k, f in enumerate(product((0, 1), repeat=len(force))):
        e0 = dict(zip(force, f))
        if not any(holds(q.async1 | q.async0, e0) for q in (s, m)):
            continue
        ends = set()
        for b in product((0, 1), repeat=len(rest) + 2):
            e, (vs, vm) = {**e0, **dict(zip(rest, b))}, b[-2:]
            for _ in range(6):
                e[rs], e[rm] = vs ^ is_, vm ^ im
                vm = step(m, e, vm)
                e[rm] = vm ^ im
                vs = step(s, e, vs)
            ends.add(vs)
        if len(ends) > 1:
            return None
        out[ends.pop()] |= 1 << k
    return tuple(frozenset(isop(out[v], out[v], force)[0]) for v in (1, 0))


def _pair(d, lg, box, sure):
    """Two latches on opposite phases, the second loading only the first, are a flip-flop."""
    rep = {}
    for n in lg.latches:
        rep.setdefault(lg.alias.find(n)[0], n)
    # feeds[m]: latches that load nothing but m, on the opposite phase of the same clock
    feeds, fed = {}, {}
    for n, s in lg.latches.items():
        v = s.data_inputs
        if len(v) != 1 or v[0] not in rep or len(s.on1) != 1 or len(s.on0) != 1:
            continue
        m = lg.latches[rep[v[0]]]
        if m.net != n and m.clock == s.clock and m.level != s.level:
            feeds.setdefault(m.net, []).append(n)
            fed[n] = m.net

    def outside(n, own):
        r = lg.alias.find(n)[0]
        return sum(1 for t in d.transistors if t.id not in own and lg.alias.find(t.gate)[0] == r)

    # Along a chain masters and slaves alternate, starting at the latch that takes other data.
    role = {}

    def walk(start):
        role[start] = 0
        todo = [start]
        while todo:
            m = todo.pop()
            for n in feeds.get(m, ()):
                if n not in role:
                    role[n] = 1 - role[m]
                    todo.append(n)
    for n in lg.latches:
        if n not in fed and n in feeds:
            walk(n)
    for n in list(fed):
        if n not in role:                              # a closed ring: either phase can be the slave
            ring, m = [n], fed[n]                      # keep the reading whose outputs are used outside
            while m not in ring and m in fed:
                ring.append(m)
                m = fed[m]
            own = {t for q in ring for t in lg.latches[q].transistors}
            use = [sum(outside(q, own) for q in ring[k::2]) for k in (0, 1)]
            walk(ring[1] if use[0] >= use[1] and len(ring) > 1 else ring[0])
    paired = set()
    for n, mn in fed.items():
        if role.get(n) != 1 or role.get(mn) != 0:
            continue
        s, m = lg.latches[n], lg.latches[mn]
        inv_rep = next(iter(next(iter(s.on1))))[1] == 0                    # s loads 1 when representative is 0
        inv = inv_rep ^ bool(lg.alias.find(m.net)[1])
        force = _forced(s, m, lg.alias)
        if force is None:                              # set and reset leave the two latches in no clear state
            continue
        lg.flops.append(FlipFlop(s, m, inv, "posedge" if s.level else "negedge", *force))
        paired |= {n, m.net}
    for q in lg.flops:
        ts = sorted({*q.slave.transistors, *q.master.transistors})
        d.blocks.append(Block(len(d.blocks), "dff", f"dff_n{q.slave.net}",
                              dict(q=q.slave.net, master=q.master.net, clock=q.slave.clock, transistors=ts),
                              dict(edge=q.edge, load1=sop(q.master.on1), load0=sop(q.master.on0), inverted=q.inverted,
                                   complete=complementary(q.master.on1, q.master.on0),
                                   **{k: sop(v) for k, v in (("set", q.aset), ("reset", q.areset)) if v}),
                              box(ts), Evidence("rule", sure(ts), "two latches on opposite phases of one clock")))
    for n, q in lg.latches.items():
        if n not in paired:
            d.blocks.append(Block(len(d.blocks), "latch", f"latch_n{n}",
                                  dict(q=n, clock=q.clock, transistors=list(q.transistors)),
                                  dict(level=q.level, load1=sop(q.on1), load0=sop(q.on0), static=q.static,
                                       complete=complementary(q.on1, q.on0)),
                                  box(q.transistors), Evidence("rule", sure(q.transistors),
                                                               "static latch" if q.static else "charge storage node")))

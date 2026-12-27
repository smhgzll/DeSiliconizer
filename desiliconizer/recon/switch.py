"""Exact switch-level analysis of channel-connected components.

A net is 1 when some chain of conducting channels ties it to power, 0 when one
ties it to ground, and keeps its charge when neither does.  Both conditions are
collected as sums of products over gate nets.  Static gates, tri-state drivers,
transmission-gate multiplexers and latches are all special cases of this rule,
so no cell library is needed and nothing has to match a template.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product

from ..ir.model import Design

MAX_CUBES = 600
MAX_VARS = 12
P_SLOWER = 2.5                   # resistance of a PMOS against an NMOS of equal shape
WINS = 0.65                      # share of the pull that decides a net, as in the simulator


@dataclass
class Drive:
    """on1/on0: frozensets of cubes; a cube is a frozenset of (net, required value)."""
    net: int
    on1: frozenset
    on0: frozenset
    transistors: tuple
    complete: bool = True            # False: path limit hit
    contention: bool = False         # a complete driver exists, but other chains disagree with it
    load: int | None = None          # a transistor that always conducts, and only decides while nothing else does

    @property
    def inputs(self):
        return sorted({v for c in self.on1 | self.on0 for v, _ in c})


@dataclass
class Component:
    nets: list
    transistors: list
    drives: dict = field(default_factory=dict)


def components(d: Design):
    """Groups of transistors joined through sources and drains, rails excluded."""
    rails = {d.vdd, d.gnd}
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for t in d.transistors:
        ch = [n for n in (t.source, t.drain) if n not in rails]
        if len(ch) == 2:
            parent[find(ch[0])] = find(ch[1])
        elif ch:
            find(ch[0])
    comp = defaultdict(lambda: Component([], []))
    for t in d.transistors:
        ch = [n for n in (t.source, t.drain) if n not in rails]
        if ch:
            comp[find(ch[0])].transistors.append(t)
    for n in list(parent):
        comp[find(n)].nets.append(n)
    return [c for c in comp.values() if c.transistors]


def _absorb(cubes):
    out = []
    for c in sorted(cubes, key=len):
        if not any(o <= c for o in out):
            out.append(c)
    return frozenset(out)


class Alias:
    """Nets that always equal another net or its complement (inverter and buffer outputs)."""

    def __init__(self):
        self.p = {}

    def find(self, n):
        """(representative, inverted)"""
        inv = 0
        while n in self.p:
            n, i = self.p[n]
            inv ^= i
        return n, inv

    def tie(self, n, other, inverted):
        """Record n == other (^ inverted). Returns False if that is already known or a paradox."""
        a, i = self.find(n)
        b, j = self.find(other)
        if a == b:
            return False
        self.p[a] = (b, i ^ j ^ int(inverted))
        return True

    def literal(self, net, value):
        r, i = self.find(net)
        return r, value ^ i


def _paths(adj, start, stop, first, rails, max_depth, max_steps, only=None):
    """All conducting chains from ``start``: net -> set of cubes, plus the transistors used."""
    found, used = defaultdict(set), defaultdict(set)
    vdd, gnd = rails
    complete, steps = True, 0
    stack = [(start, first, frozenset([start]), ())]
    while stack:
        n, cube, seen, path = stack.pop()
        for m, (g, v), tid, typ in adj[n]:
            if only and typ != only:
                continue
            steps += 1
            if m in seen or m == vdd or m == gnd or (g, 1 - v) in cube:
                continue
            if g in rails and v != (g == vdd):
                continue                                       # gate tied so it never conducts
            q = cube if g in rails else cube | {(g, v)}
            found[m].add(q)
            used[m] |= {*path, tid}
            if m in stop:
                continue                                       # that net decides its own value
            if len(path) + 1 < max_depth and len(found[m]) < MAX_CUBES and steps < max_steps:
                stack.append((m, q, seen | {m}, (*path, tid)))
            else:
                complete = False
    return found, used, complete


def pass_gates(c, rails):
    """Ids of transistors that form transmission gates: P and N in parallel between two signals."""
    by = defaultdict(lambda: ([], []))
    for t in c.transistors:
        if t.source not in rails and t.drain not in rails and t.source != t.drain:
            by[frozenset((t.source, t.drain))][t.type == "pmos"].append(t.id)
    return {i for n, p in by.values() if n and p for i in n + p}


def _adjacency(c, alias, skip=()):
    adj = defaultdict(list)
    for t in c.transistors:
        if t.id in skip:
            continue
        lit = alias.literal(t.gate, 1 if t.type == "nmos" else 0)
        adj[t.source].append((t.drain, lit, t.id, t.type))
        adj[t.drain].append((t.source, lit, t.id, t.type))
    return adj


def complementary(on1, on0):
    v = sorted({x for c in on1 | on0 for x, _ in c})
    if not on1 or not on0 or len(v) > MAX_VARS:
        return False
    a, b, full = truth(on1, v), truth(on0, v), (1 << (1 << len(v))) - 1
    return not a & b and a | b == full


def always_on(c: Component, d: Design):
    """{net: (transistor, value it pulls to)} for transistors to a rail whose gate is tied so that they always conduct."""
    out = {}
    for t in c.transistors:
        rail, tied = (d.gnd, d.vdd) if t.type == "nmos" else (d.vdd, d.gnd)
        ends = {t.source, t.drain}
        if t.gate == tied and rail in ends and len(ends) == 2:
            out[(ends - {rail}).pop()] = t, int(rail == d.vdd)
    return out


def resistance(t):
    return max(t.l, 1.0) / max(t.w, 1.0) * (P_SLOWER if t.type == "pmos" else 1.0)


def _worst(c, n, rail, typ, skip, stop, max_depth, max_steps):
    """Resistance of the weakest chain of one type from ``n`` to a rail."""
    adj, worst, steps = defaultdict(list), 0.0, 0
    for t in c.transistors:
        if t.type == typ and t.id not in skip:
            adj[t.source].append((t.drain, resistance(t)))
            adj[t.drain].append((t.source, resistance(t)))
    stack = [(n, 0.0, frozenset([n]))]
    while stack and steps < max_steps:
        q, r, seen = stack.pop()
        for m, w in adj[q]:
            steps += 1
            if m == rail:
                worst = max(worst, r + w)
            elif m not in seen and m not in stop and len(seen) < max_depth:
                stack.append((m, r + w, seen | {m}))
    return worst if steps < max_steps else float("inf")


def negate(cubes):
    """Cubes that hold exactly where none of the given ones does."""
    v = sorted({x for q in cubes for x, _ in q})
    t = ~truth(cubes, v) & ((1 << (1 << len(v))) - 1)
    return frozenset(isop(t, t, v)[0])


def _ratioed(c, d, n, load, value, chains, skip, strong, max_depth, max_steps):
    """Drive of a net that a weak transistor always holds at ``value`` and stronger chains pull away from it, or None.

    ``chains``: {value: (cubes, transistors)} without the load.
    """
    (away, used), (same, more) = chains[1 - value], chains[value]
    away, same = _absorb(away), _absorb(same)
    v = {x for q in away | same for x, _ in q}
    if not away or frozenset() in away or len(v) > MAX_VARS:
        return None
    order = sorted(v)
    if truth(away, order) & truth(same, order):
        return None
    rail, typ = (d.gnd, "nmos") if value else (d.vdd, "pmos")
    r = resistance(load)
    if r < WINS * (r + _worst(c, n, rail, typ, skip, strong, max_depth, max_steps)):
        return None
    on = {1 - value: away, value: negate(away)}
    return Drive(n, on[1], on[0], tuple(sorted({*used, *more, load.id})), load=load.id)


def find_strong(c: Component, d: Design, alias: Alias, strong: dict, *, max_depth=6, max_steps=6000):
    """Add nets with a complete p-channel pull-up and n-channel pull-down of their own.

    Such a net always has a value, so pass gates hanging on it only carry it onwards.
    """
    rails, new = (d.vdd, d.gnd), 0
    held = always_on(c, d)
    carry = pass_gates(c, rails)                           # they carry values, they never make them
    adj = _adjacency(c, alias, carry)
    depths = [k for k in (1, 2, 3, max_depth) if k <= max_depth]
    up = {k: _paths(adj, d.vdd, strong, frozenset(), rails, k, max_steps, "pmos") for k in depths}
    dn = {k: _paths(adj, d.gnd, strong, frozenset(), rails, k, max_steps, "nmos") for k in depths}
    order = sorted(((i, j) for i in depths for j in depths), key=lambda q: (sum(q), max(q)))
    if held:
        skip = carry | {t.id for t, _ in held.values()}
        bare = _adjacency(c, alias, skip)
        ways = {v: _paths(bare, rail, strong, frozenset(), rails, max_depth, max_steps, typ)
                for v, rail, typ in ((1, d.vdd, "pmos"), (0, d.gnd, "nmos"))}
        for n, (t, value) in held.items():
            if n not in strong and ways[0][2] and ways[1][2]:
                q = _ratioed(c, d, n, t, value, {v: (w[0].get(n, ()), w[1].get(n, ())) for v, w in ways.items()}, skip, strong, max_depth, max_steps)
                if q:
                    strong[n] = q
                    new += 1
    for n in c.nets:
        if n in strong or not up[depths[-1]][0].get(n) or not dn[depths[-1]][0].get(n):
            continue
        # The shortest complete driver wins; longer chains that disagree are reported as contention.
        for i, j in order:
            on1, on0 = _absorb(up[i][0].get(n, ())), _absorb(dn[j][0].get(n, ()))
            if complementary(on1, on0):
                q = Drive(n, on1, on0, tuple(sorted(up[i][1][n] | dn[j][1][n])))
                full1, full0 = _absorb(up[depths[-1]][0][n]), _absorb(dn[depths[-1]][0][n])
                q.contention = (full1, full0) != (on1, on0) and not complementary(full1, full0)
                strong[n] = q
                new += 1
                break
    return new


def analyse(c: Component, d: Design, alias=None, strong=None, *, max_depth=10, max_steps=20000):
    """Fill ``c.drives`` with the conditions tying each net to 1 and to 0."""
    alias, strong = alias or Alias(), strong or {}
    adj, rails = _adjacency(c, alias), (d.vdd, d.gnd)
    on = {1: defaultdict(set), 0: defaultdict(set)}
    used, complete = defaultdict(set), True
    starts = [(d.vdd, 1, frozenset()), (d.gnd, 0, frozenset())]
    for n in c.nets:
        if n in strong:
            starts += [(n, v, frozenset([alias.literal(n, v)])) for v in (1, 0)]
    for start, value, first in starts:
        f, u, ok = _paths(adj, start, strong, first, rails, max_depth, max_steps)
        complete &= ok
        for m, q in f.items():
            on[value][m] |= q
        for m, q in u.items():
            used[m] |= q
    c.drives = {n: strong[n] if n in strong else
                Drive(n, _absorb(on[1][n]), _absorb(on[0][n]), tuple(sorted(used[n])), complete) for n in c.nets}
    return c


def well_driven(c: Component, d: Design, alias, strong, *, max_depth=10, max_steps=20000):
    """Per net the chains that pass their level well: a 1 through p-channels only, a 0 through n-channels only.

    An n-channel stops conducting a threshold below its gate, so a 1 that came through one
    is weak, and the same holds for a 0 through a p-channel.
    """
    adj, rails = _adjacency(c, alias), (d.vdd, d.gnd)
    on = {1: defaultdict(set), 0: defaultdict(set)}
    used = defaultdict(set)
    starts = [(d.vdd, 1, frozenset()), (d.gnd, 0, frozenset())]
    starts += [(n, v, frozenset([alias.literal(n, v)])) for n in c.nets if n in strong for v in (1, 0)]
    for start, value, first in starts:
        f, u, _ = _paths(adj, start, strong, first, rails, max_depth, max_steps, "pmos" if value else "nmos")
        for m, q in f.items():
            on[value][m] |= q
        for m, q in u.items():
            used[m] |= q
    return {n: Drive(n, _absorb(on[1][n]), _absorb(on[0][n]), tuple(sorted(used[n]))) for n in c.nets}


def bridges_rails(c: Component, d: Design, alias, strong, n, loaded, *, max_depth=10, max_steps=20000):
    """Can power meet ground at ``n``, a net no gate listens to, without passing a net that one does?

    If they meet at such a net as well, the fight is told there.
    """
    adj, rails = _adjacency(c, alias), (d.vdd, d.gnd)
    on = [_paths(adj, r, loaded, frozenset(), rails, max_depth, max_steps)[0].get(n, ()) for r in rails]
    return kind(Drive(n, _absorb(on[0]), _absorb(on[1]), ()), strong, alias) == "conflict"


def isop(low, high, order):
    """Few cubes for a function between two truth tables, ``low`` <= f <= ``high`` (Minato and Morreale).

    Returns (list of cubes, truth table). The first variable is the top bit, as in ``truth``.
    """
    if not low:
        return [], 0
    size = 1 << len(order)
    if high == (1 << size) - 1:
        return [frozenset()], high
    v, rest, half = order[0], order[1:], size >> 1
    m = (1 << half) - 1
    l0, l1, h0, h1 = low & m, low >> half, high & m, high >> half
    c0, t0 = isop(l0 & ~h1, h0, rest)
    c1, t1 = isop(l1 & ~h0, h1, rest)
    both, tb = isop(l0 & ~t0 | l1 & ~t1, h0 & h1, rest)
    return [c | {(v, 0)} for c in c0] + [c | {(v, 1)} for c in c1] + both, (t1 | tb) << half | t0 | tb


@dataclass
class State:
    """What a net does as a function of independent nets, itself among them if it can hold its value."""
    order: list
    on1: int                         # truth tables over ``order``
    on0: int
    fights: float                    # share of the cases in which a chain that passes its level badly disagrees

    def cubes(self, table):
        return frozenset(isop(table, table, self.order)[0])


def by_strength(dr: Drive, good: Drive, strong, alias, *, max_vars=8):
    """Decide a net that two chains pull apart by how well each of them passes its level.

    A chain that passes its level badly counts only where no good one conducts. Gate outputs
    are replaced by their functions if these share an input with the rest, so that cases that
    cannot occur drop out. Returns a State, or None if good chains fight as well.
    """
    me = alias.find(dr.net)[0]
    order = sorted({*dr.inputs, *good.inputs} - {me}) + [me]
    known = {}
    for n, q in strong.items():
        r, inv = alias.find(n)
        if q.on1 and r != me and r not in known and r not in q.inputs:
            known[r] = (inv, q)
    while True:                                                # one at a time: an output shares inputs with what it replaced
        r = next((r for r in order if r in known and r != me and set(known[r][1].inputs) & (set(order) - {r})), None)
        if r is None:
            break
        more = [v for v in known[r][1].inputs if v not in order and (v, "used") not in known]
        if len(order) - 1 + len(more) > max_vars:
            return None
        inv, q = known.pop(r)
        order = [v for v in order if v != r]
        order = more + order
        known[r, "used"] = (inv, q)
    if len(order) > max_vars:
        return None
    full, val, busy = (1 << (1 << len(order))) - 1, {v: truth([frozenset([(v, 1)])], order) for v in order}, set()

    def table(cubes):
        out = 0
        for c in cubes:
            p = full
            for v, w in c:
                if v not in val:
                    if v in busy or (v, "used") not in known:
                        raise RecursionError
                    busy.add(v)
                    inv, q = known[v, "used"]
                    val[v] = table(q.on1) ^ (full if inv else 0)
                p &= val[v] if w else full ^ val[v]
            out |= p
        return out
    try:
        g1, g0, a1, a0 = (table(c) for c in (good.on1, good.on0, dr.on1, dr.on0))
    except RecursionError:
        return None
    on1, on0 = g1 | a1 & ~g0, g0 | a0 & ~g1                    # a weak chain only decides where no good one conducts
    if on1 & on0:
        return None
    fights = bin((a1 & g0 | a0 & g1) & full).count("1") / (1 << len(order))
    keep = [i for i, v in enumerate(order) if any(_depends(t, i, len(order)) for t in (on1, on0))]
    small = [order[i] for i in keep]
    return State(small, *(_project(t, keep, len(order)) for t in (on1, on0)), fights)


def _half(table, i, n):
    """Both cofactors of variable ``i``, as tables over all ``n`` variables."""
    step = 1 << (n - 1 - i)
    hi = sum(1 << k for k in range(1 << n) if k & step)
    a, b = table & ~hi, table & hi
    return a | a << step, b | b >> step


def _depends(table, i, n):
    a, b = _half(table, i, n)
    return a != b


def _project(table, keep, n):
    out = 0
    for k in range(1 << len(keep)):
        full = sum(1 << (n - 1 - i) for j, i in enumerate(keep) if k >> (len(keep) - 1 - j) & 1)
        out |= (table >> full & 1) << k
    return out


def literal_drive(dr: Drive, tr: dict, d: Design, strong) -> Drive:
    """The same driver in terms of the nets its gates are really wired to (no aliases)."""
    ts = [tr[i] for i in dr.transistors if i != dr.load]
    nets = {n for t in ts for n in (t.source, t.drain)} - {d.vdd, d.gnd}
    adj, rails = _adjacency(Component(sorted(nets), ts), Alias()), (d.vdd, d.gnd)
    own = dr.net in strong
    on = {1: set(), 0: set()}
    starts = [(d.vdd, 1, frozenset(), "pmos" if own else None), (d.gnd, 0, frozenset(), "nmos" if own else None)]
    stop = () if own else {n for n in nets if n in strong}
    starts += [(n, v, frozenset([(n, v)]), None) for n in stop for v in (1, 0)]
    for start, value, first, only in starts:
        on[value] |= _paths(adj, start, stop, first, rails, 10, 20000, only)[0].get(dr.net, set())
    if dr.load is not None:                                # the load decides wherever nothing else conducts
        value = int(d.vdd in (tr[dr.load].source, tr[dr.load].drain))
        on[value] = negate(_absorb(on[1 - value]))
    return Drive(dr.net, _absorb(on[1]), _absorb(on[0]), dr.transistors, dr.complete, dr.contention, dr.load)


def pass_inputs(c, d, loads):
    """Nets seen only at the far end of one transmission gate: a value that comes from elsewhere."""
    pg, touch = pass_gates(c, (d.vdd, d.gnd)), defaultdict(list)
    for t in c.transistors:
        touch[t.source].append(t)
        touch[t.drain].append(t)
    ends = lambda n: {t.source if t.drain == n else t.drain for t in touch[n]}            # noqa: E731
    return {n for n in c.nets if not loads[n] and all(t.id in pg for t in touch[n]) and len(ends(n)) == 1}


def truth(cubes, order):
    """Truth table of a sum of products as an int bit mask over ``order``."""
    out = 0
    pos = {v: i for i, v in enumerate(order)}
    for i, bits in enumerate(product((0, 1), repeat=len(order))):
        if any(all(bits[pos[v]] == want for v, want in c) for c in cubes):
            out |= 1 << i
    return out


def possible(order, net, strong, alias):
    """Which assignments of ``order`` can occur, given what drives its nets.

    A chain that passes a gate's output uses that output as a variable, although it
    depends on the inputs. Returns (extended order, bit mask of possible assignments).
    """
    order, rules = list(order), []
    for n, dr in strong.items():
        r, inv = alias.find(n)
        if n == net or not dr.on1 or r not in order or r in dr.inputs:
            continue
        extra = [v for v in dr.inputs if v not in order]
        if len(order) + len(extra) > MAX_VARS:
            continue
        order += extra
        rules.append((r, inv, dr.on1))
    size = 1 << len(order)
    mask, full = (1 << size) - 1, (1 << size) - 1
    for r, inv, on1 in rules:
        high, is1 = truth([frozenset([(r, 1 ^ inv)])], order), truth(on1, order)
        mask &= ~(high ^ is1) & full
    return order, mask


def kind(dr: Drive, near=None, alias=None):
    """static | tristate | conflict | pullup | pulldown | floating | unresolved

    ``near``: strong nets of the same component, used to rule out impossible conflicts.
    """
    if not dr.complete:
        return "unresolved"
    if not dr.on1 and not dr.on0:
        return "floating"
    if not dr.on0:
        return "pullup"
    if not dr.on1:
        return "pulldown"
    v = dr.inputs
    if len(v) > MAX_VARS:
        return "unresolved"
    a, b, full = truth(dr.on1, v), truth(dr.on0, v), (1 << (1 << len(v))) - 1
    if a & b and near:
        v, mask = possible(v, dr.net, near, alias)
        a, b, full = truth(dr.on1, v) & mask, truth(dr.on0, v) & mask, mask
    if a & b:
        return "conflict"
    return "static" if a | b == full else "tristate"
